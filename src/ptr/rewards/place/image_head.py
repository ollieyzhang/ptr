#!/usr/bin/env python3
"""Image-based success classifier: frozen encoder features (image_features.py) +
a small MLP head, trained per frame on PER-HOLE placement labels (one logit per
hole, e.g. hole A / hole B).

Point ``--clips`` at the RAW episodes (``raw/episode_*.npz``), NOT the
contact-trimmed clips: the per-hole labels live in ``holes_<episode>.npz``,
written next to the raw episode by label_episode_and_holes.py (or
label_holes_from_ft_success.py) -- see that file's docstring for why the raw
episode (which still has the "holes empty" approach frames the contact filter
trims out) is the right training signal for an image classifier, not the clip.

Subcommands (run from the repo root):

  extract     compute + cache encoder features for every episode/camera
  cv          grouped K-fold cross-validation; writes per-frame scores + metrics
  train-final fit on all episodes and save a deployable head

Example:
    python src/ptr/rewards/place/image_head.py extract \\
        --clips "data/place_middle_cam/episodes/*/raw/episode_*.npz" --encoder resnet18
    python src/ptr/rewards/place/image_head.py cv \\
        --clips "data/place_middle_cam/episodes/*/raw/episode_*.npz" --encoder resnet18 \\
        --roi rgb=512,320,1280,1024 rgb_left_wrist=272,134,464,326 rgb_right_wrist=420,220,640,512

Design notes
  * Input = a list of feature BLOCKS concatenated per frame: one block per camera
    (``--cameras rgb rgb_right_wrist``). The block list is the extension point for
    force/torque features later (see ``load_blocks_augmented``); until then, late fusion with
    the StatefulGRU works from the saved per-frame scores (``scores/<episode>.npz``).
  * Output = one logit per hole (``hole_names`` from the sidecar, e.g. ``["A", "B"]``);
    every episode must agree on the same hole names/order.
  * Splits are by EPISODE (never by frame -- neighboring frames are near-duplicates)
    and the fold assignment is saved to a JSON so every reward variant can reuse the
    exact same folds (``--folds-file``).
  * No test-set tuning: hyperparameters are fixed; there is no early stopping.
"""
from __future__ import annotations

import argparse
import json
import sys
from glob import glob
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (
    FeatureScaler, average_precision, f1_at, group_key, pose_in_eef_target_frame, roc_auc,
    timestamp,
)
from src.ptr.rewards.place.image_features import (
    DEFAULT_SIZE, ROI, FrozenImageEncoder, extract_clip_features,
    jittered_roi, stable_seed,
)

# Per-task EEF-target (jig) pose, for --use-pose -- same mapping/convention as
# insertion_gru.py's own _TASK_CONFIGS/_demonstrated_target (duplicated rather
# than imported: these are two independent CLI tools, see classifier_common.py
# for the shared pose_in_eef_target_frame logic itself).
_TASK_CONFIGS = {
    "place_small": "src.ptr.config.place_small_config",
    "place_middle": "src.ptr.config.place_middle_config",
    "place_middle_cam": "src.ptr.config.place_middle_cam_config",
    "place_large": "src.ptr.config.place_large_config",
    "place_large_cam": "src.ptr.config.place_large_cam_config",
    "place_small_cam": "src.ptr.config.place_small_cam_config",
}
POSE_DIM = 6


def _demonstrated_target(task: str):
    import importlib
    return importlib.import_module(_TASK_CONFIGS[task]).RESET_DEFAULT.demonstrated_chassis_t_eef_target


def load_pose_block(path: Path, demonstrated_chassis_t_eef_target) -> np.ndarray:
    """(T, 6) gripper-tip pose in the EEF-target (jig) frame for one RAW
    episode npz -- the same feature/frame convention insertion_gru.py's
    --use-pose uses (classifier_common.py::pose_in_eef_target_frame), giving
    the vision head geometric information a crop alone can't (see that
    function's docstring). Requires every frame to have a valid mobile-base
    calibration (except a constant-Δ leading prefix); raises otherwise."""
    data = np.load(path, allow_pickle=True)
    return np.nan_to_num(pose_in_eef_target_frame(data, demonstrated_chassis_t_eef_target))


# --- Metrics not in classifier_common ----------------------------------------

def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y_true, np.float64)) ** 2))


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Equal-width-bin ECE: sum_b (n_b / N) * |mean(y) - mean(p)| over bins."""
    y, p = np.asarray(y_true, np.float64), np.asarray(p, np.float64)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def all_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {"auroc": roc_auc(y, p), "ap": average_precision(y, p),
            "brier": brier_score(y, p), "ece": expected_calibration_error(y, p),
            "f1@0.5": f1_at(y, p, 0.5), "pos_rate": float(np.mean(y)), "n": int(len(y))}


# --- Model -------------------------------------------------------------------

class ImageHead(nn.Module):
    """MLP on frozen features -> one success logit per hole (``out_dim`` =
    number of holes). LayerNorm-free on purpose: inputs are z-scored by a
    FeatureScaler fitted on the training folds only."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_head(x: np.ndarray, y: np.ndarray, *, hidden: int = 256, dropout: float = 0.3,
               epochs: int = 100, lr: float = 1e-3, weight_decay: float = 1e-2,
               batch_size: int = 512, pos_weight: Optional[float] = None,
               block_dims: Optional[list[int]] = None, block_dropout: float = 0.0,
               seed: int = 0, device: str = "cpu") -> ImageHead:
    """Fixed-budget AdamW training. ``y``: (N, K) per-hole labels (K = number of
    holes) -- BCEWithLogitsLoss is applied elementwise over all K logits.
    ``block_dropout`` zeroes a whole feature block (e.g. one camera) with that
    probability per sample, so the head tolerates a missing/occluded view.
    ``pos_weight`` is off by default: it distorts the probabilities, and
    calibration is a goal here."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    model = ImageHead(x.shape[1], y.shape[1], hidden, dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=None if pos_weight is None else torch.tensor(pos_weight, device=dev))
    offsets = np.cumsum([0] + (block_dims or []))
    model.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(xt))).to(dev)
        for s in range(0, len(xt), batch_size):
            idx = perm[s:s + batch_size]
            xb = xt[idx]
            if block_dropout > 0 and block_dims and len(block_dims) > 1:
                xb = xb.clone()
                for b in range(len(block_dims)):
                    drop = torch.from_numpy(rng.random(len(xb)) < block_dropout).to(dev)
                    xb[drop, offsets[b]:offsets[b + 1]] = 0.0
            opt.zero_grad(set_to_none=True)
            loss_fn(model(xb), yt[idx]).backward()
            opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def predict_proba(model: ImageHead, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    return torch.sigmoid(model(torch.from_numpy(x).to(device))).cpu().numpy()


# --- Data --------------------------------------------------------------------

def episode_group(path: Path) -> str:
    """Date folder + demo id. ``group_key`` alone collides across collection dates
    (every date has an ``episode_000``); prefixing the date keeps groups distinct
    while still keeping all segments of one demo together."""
    return f"{Path(path).parent.parent.name}/{group_key(Path(path))}"


def discover(patterns: list[str]) -> list[Path]:
    paths = sorted({Path(p) for pat in patterns for p in glob(pat)})
    if not paths:
        raise SystemExit(f"no clips match {patterns}")
    return paths


def read_hole_labels(path: Path) -> tuple[np.ndarray, list[str]]:
    """Per-frame, per-hole placement labels ``(T, K)`` bool + hole names, from the
    ``holes_<episode>.npz`` sidecar written by label_episode_and_holes.py /
    label_holes_from_ft_success.py. The sidecar is co-located with the RAW episode
    (same stem) -- this only finds it if ``path`` IS the raw episode, not a
    ``_clean_contact`` clip (see module docstring)."""
    sidecar = Path(path).with_name(f"holes_{Path(path).stem}.npz")
    if not sidecar.exists():
        raise SystemExit(f"no per-hole labels at {sidecar} -- run "
                         f"label_episode_and_holes.py (or label_holes_from_ft_success.py) "
                         f"on {Path(path).name} first, or check --clips points at raw "
                         f"episodes, not *_clean_contact.npz clips")
    data = np.load(sidecar)
    return data["hole_filled"].astype(np.float32), [str(n) for n in data["hole_names"]]


def _check_hole_names(path: Path, names: list[str], expected: Optional[list[str]]) -> list[str]:
    if expected is not None and names != expected:
        raise SystemExit(f"{path.name}: hole_names {names} != {expected} from an earlier episode "
                         f"-- all episodes in one run must label the same holes in the same order")
    return names


def _camera_roi(path: Path, data, cam: str, base_roi: Optional[ROI], jitter_cameras: list[str],
                replica: int, jitter_px: tuple[int, int], seed: int) -> Optional[ROI]:
    """The ROI to use for `cam` at augmentation `replica` -- replica 0 is always
    the exact `base_roi` (so eval/deployment always sees the un-jittered crop);
    replicas 1..n_aug-1 jitter `cam` IFF it's in `jitter_cameras` (chassis-fixed
    cameras like the head/left-wrist, not the ego-centric right-wrist one)."""
    if replica == 0 or cam not in jitter_cameras or base_roi is None:
        return base_roi
    h, w = data[cam].shape[1:3]
    return jittered_roi(base_roi, (h, w), jitter_px[0], jitter_px[1],
                        stable_seed(str(path), cam, str(replica), str(seed)))


def load_blocks_augmented(path: Path, cameras: list[str], jitter_cameras: list[str],
                          encoder: FrozenImageEncoder, rois: dict[str, ROI], n_aug: int,
                          jitter_px: tuple[int, int], seed: int) -> list[list[np.ndarray]]:
    """``n_aug`` replicas of one clip's per-camera feature blocks, each a list of
    ``(T, D)`` arrays (one per camera), simulating ``n_aug`` different mobile-base
    docking offsets. Cameras not in ``jitter_cameras`` reuse the identical
    (cached) base-ROI features in every replica -- they just get duplicated, not
    recomputed, so this costs nothing extra for them."""
    data = np.load(path, allow_pickle=True)
    return [[extract_clip_features(
                 path, cam, encoder,
                 _camera_roi(path, data, cam, rois.get(cam), jitter_cameras, r, jitter_px, seed))
             for cam in cameras]
            for r in range(n_aug)]


def make_folds(groups: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Deterministic group -> fold map. ``n_folds <= 0`` or >= #groups = leave-one-
    episode-out."""
    uniq = sorted(set(groups))
    if n_folds <= 0 or n_folds >= len(uniq):
        return {g: i for i, g in enumerate(uniq)}
    order = np.random.default_rng(seed).permutation(len(uniq))
    return {uniq[j]: int(k % n_folds) for k, j in enumerate(order)}


def parse_rois(items: list[str]) -> dict[str, ROI]:
    out = {}
    for it in items or []:
        cam, box = it.split("=")
        x0, y0, x1, y1 = (int(v) for v in box.split(","))
        out[cam] = (x0, y0, x1, y1)
    return out


# --- Subcommands -------------------------------------------------------------

def cmd_extract(args) -> None:
    enc = FrozenImageEncoder(args.encoder, tuple(args.size), args.device)
    rois = parse_rois(args.roi)
    paths = discover(args.clips)
    jitter_px = tuple(args.jitter_px)
    for i, p in enumerate(paths):
        data = np.load(p, allow_pickle=True) if args.jitter_cameras else None
        for cam in args.cameras:
            for r in range(args.n_aug):
                roi = _camera_roi(p, data, cam, rois.get(cam), args.jitter_cameras, r, jitter_px, args.seed)
                f = extract_clip_features(p, cam, enc, roi, force=args.force)
                tag = f" r{r}" if args.n_aug > 1 else ""
                print(f"[{i + 1}/{len(paths)}] {p.parent.parent.name}/{p.name} {cam}{tag}: {f.shape}")


def cmd_cv(args) -> None:
    enc = FrozenImageEncoder(args.encoder, tuple(args.size), args.device)
    rois = parse_rois(args.roi)
    paths = discover(args.clips)
    jitter_px = tuple(args.jitter_px)
    target = _demonstrated_target(args.task) if args.use_pose else None
    clips, hole_names = [], None
    for p in paths:
        y, names = read_hole_labels(p)
        hole_names = _check_hole_names(p, names, hole_names)
        group = episode_group(p)
        pose_block = load_pose_block(p, target) if args.use_pose else None
        replicas = load_blocks_augmented(p, args.cameras, args.jitter_cameras, enc, rois,
                                         args.n_aug, jitter_px, args.seed)
        for r, blocks in enumerate(replicas):
            all_blocks = blocks + ([pose_block] if pose_block is not None else [])
            clips.append({"path": p, "group": group, "replica": r, "x": np.concatenate(all_blocks, 1),
                          "y": y, "block_dims": [b.shape[1] for b in all_blocks]})
    block_dims = clips[0]["block_dims"]

    folds_file = Path(args.folds_file) if args.folds_file else None
    if folds_file and folds_file.exists():
        fold_of = json.loads(folds_file.read_text())
        missing = {c["group"] for c in clips} - set(fold_of)
        if missing:
            raise SystemExit(f"{folds_file} lacks groups {sorted(missing)[:3]}...; delete it to regenerate")
    else:
        fold_of = make_folds([c["group"] for c in clips], args.n_folds, args.seed)
        if folds_file:
            folds_file.parent.mkdir(parents=True, exist_ok=True)
            folds_file.write_text(json.dumps(fold_of, indent=1))
            print(f"wrote fold assignment -> {folds_file}")

    out_dir = Path(args.output_dir or _REPO_ROOT / "data" / "image_head_runs"
                   / f"cv_{enc.tag}_{'+'.join(args.cameras)}_{timestamp()}")
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)
    train_kw = dict(hidden=args.hidden, dropout=args.dropout, epochs=args.epochs, lr=args.lr,
                    weight_decay=args.weight_decay, pos_weight=args.pos_weight,
                    block_dims=block_dims, block_dropout=args.camera_dropout, seed=args.seed)

    K = len(hole_names)
    all_y, all_p, fold_aurocs = [], [], []
    for k in sorted(set(fold_of[c["group"]] for c in clips)):
        tr = [c for c in clips if fold_of[c["group"]] != k]
        te = [c for c in clips if fold_of[c["group"]] == k]
        x_tr = np.concatenate([c["x"] for c in tr]); y_tr = np.concatenate([c["y"] for c in tr])
        scaler = FeatureScaler("zscore", 10.0, 1e-8).fit(x_tr)
        model = train_head(scaler.transform(x_tr).astype(np.float32), y_tr, **train_kw)
        y_k, p_k = [], []
        for c in te:
            p = predict_proba(model, scaler.transform(c["x"]).astype(np.float32))
            np.savez(out_dir / "scores" / f"{c['group'].replace('/', '__')}__{c['path'].stem}_r{c['replica']}.npz",
                     score=p, label=c["y"], hole_names=np.array(hole_names))
            y_k.append(c["y"]); p_k.append(p)
        y_k, p_k = np.concatenate(y_k), np.concatenate(p_k)
        all_y.append(y_k); all_p.append(p_k)
        per_hole_auroc = [roc_auc(y_k[:, j], p_k[:, j]) for j in range(K)]
        if all(0 < y_k[:, j].sum() < len(y_k) for j in range(K)):
            fold_aurocs.append(float(np.mean(per_hole_auroc)))
        auroc_str = " ".join(f"auroc[{n}]={a:.3f}" for n, a in zip(hole_names, per_hole_auroc))
        n_episodes = len({c["path"] for c in te})
        print(f"fold {k}: episodes={n_episodes} entries={len(te)} frames={len(y_k)} {auroc_str}")

    y, p = np.concatenate(all_y), np.concatenate(all_p)
    result = {"per_hole": {n: all_metrics(y[:, j], p[:, j]) for j, n in enumerate(hole_names)},
              "all_holes": all_metrics(y.all(axis=1).astype(np.float64), np.prod(p, axis=1)),
              "mean_fold_auroc": float(np.mean(fold_aurocs)) if fold_aurocs else float("nan"),
              "hole_names": hole_names,
              "n_entries": len(clips), "n_episodes": len(set(c["group"] for c in clips)),
              "config": {"encoder": enc.tag, "cameras": args.cameras, "rois": {k: list(v) for k, v in rois.items()},
                         "jitter_cameras": args.jitter_cameras, "n_aug": args.n_aug,
                         "jitter_px": list(jitter_px), "use_pose": args.use_pose, "task": args.task,
                         **{k: v for k, v in train_kw.items() if k != "block_dims"}}}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({"per_hole": result["per_hole"], "all_holes": result["all_holes"]}, indent=1))
    print(f"mean per-fold AUROC (avg over holes) {result['mean_fold_auroc']:.3f}   -> {out_dir}")


def cmd_train_final(args) -> None:
    enc = FrozenImageEncoder(args.encoder, tuple(args.size), args.device)
    rois = parse_rois(args.roi)
    paths = discover(args.clips)
    jitter_px = tuple(args.jitter_px)
    target = _demonstrated_target(args.task) if args.use_pose else None
    xs, ys, camera_block_dims, hole_names = [], [], None, None
    for p in paths:
        y, names = read_hole_labels(p)
        hole_names = _check_hole_names(p, names, hole_names)
        pose_block = load_pose_block(p, target) if args.use_pose else None
        for blocks in load_blocks_augmented(p, args.cameras, args.jitter_cameras, enc, rois,
                                            args.n_aug, jitter_px, args.seed):
            camera_block_dims = [b.shape[1] for b in blocks]
            all_blocks = blocks + ([pose_block] if pose_block is not None else [])
            xs.append(np.concatenate(all_blocks, 1)); ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    full_block_dims = camera_block_dims + ([POSE_DIM] if args.use_pose else [])
    scaler = FeatureScaler("zscore", 10.0, 1e-8).fit(x)
    model = train_head(scaler.transform(x).astype(np.float32), y, hidden=args.hidden,
                       dropout=args.dropout, epochs=args.epochs, lr=args.lr,
                       weight_decay=args.weight_decay, pos_weight=args.pos_weight,
                       block_dims=full_block_dims, block_dropout=args.camera_dropout, seed=args.seed)
    out_dir = Path(args.output_dir or _REPO_ROOT / "data" / "image_head_runs"
                   / f"final_{enc.tag}_{'+'.join(args.cameras)}_{timestamp()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "in_dim": x.shape[1], "out_dim": y.shape[1]},
               out_dir / "head_final.pt")
    scaler.save(out_dir / "scaler.pkl")
    config = {
        "encoder": args.encoder, "size": list(enc.size), "cameras": args.cameras,
        "rois": {k: list(v) for k, v in rois.items()}, "block_dims": camera_block_dims,
        "hole_names": hole_names, "hidden": args.hidden, "dropout": args.dropout,
        "n_episodes": len(paths), "n_frames": int(len(y))}
    if args.use_pose:
        config.update(use_pose=True, task=args.task, pose_dim=POSE_DIM,
                      demonstrated_chassis_t_eef_target=[float(v) for v in target])
    (out_dir / "config.json").write_text(json.dumps(config, indent=1))
    print(f"saved final head ({len(paths)} episodes x up to {args.n_aug} aug replica(s), "
          f"{len(y)} frames, holes={hole_names}{', with pose' if args.use_pose else ''}) -> {out_dir}")
    print("note: no held-out set here; trust only the `cv` numbers")


def cmd_score(args) -> None:
    """Score raw episodes with a trained run_dir: per-frame P(hole placed) for
    every hole, batch-encoded over the whole episode (NOT
    ImageSuccessPredictor.predict()'s one-frame-at-a-time path -- too slow for a
    multi-thousand-frame episode). Saves vision_scores_<episode>.npz (score
    (T, K) float32, hole_names, timestamp) next to the raw episode, for
    comparing against ground-truth hole labels once labeled."""
    if not args.run_dir:
        raise SystemExit("--run-dir is required for the `score` subcommand")
    predictor = ImageSuccessPredictor(args.run_dir, device=args.device)
    paths = discover(args.clips)
    out_dir = Path(args.output_dir) if args.output_dir else None
    for p in paths:
        data = np.load(p, allow_pickle=True)
        timestamp = data["timestamp"]
        T = timestamp.reshape(-1).shape[0]
        parts = []
        for cam, dim in zip(predictor.cameras, predictor.block_dims):
            if cam in data.files:
                parts.append(predictor.encoder(data[cam], roi=predictor.rois.get(cam),
                                               batch_size=args.batch_size))
            else:
                parts.append(np.zeros((T, dim), np.float32))
        if predictor.use_pose:
            parts.append(np.nan_to_num(
                pose_in_eef_target_frame(data, predictor.demonstrated_chassis_t_eef_target)))
        x = np.concatenate(parts, axis=1)
        z = predictor.scaler.transform(x).astype(np.float32)
        probs = predict_proba(predictor.head, z, predictor.device)
        dest = (out_dir or p.parent) / f"vision_scores_{p.stem}.npz"
        np.savez(dest, score=probs, hole_names=np.array(predictor.hole_names), timestamp=timestamp)
        mean_str = " ".join(f"{n}={m:.3f}" for n, m in zip(predictor.hole_names, probs.mean(axis=0)))
        print(f"{p.name}: scored {T} frames -> {dest}  mean P: {mean_str}")


class ImageSuccessPredictor:
    """Live/offline inference: ``predict({camera: uint8 HxWx3 frame}) ->
    {hole_name: P(hole placed)}``. Loads a `train-final` directory. A missing
    camera contributes a zero block (after z-scoring = the training mean), which
    is why `--camera-dropout` exists. Stateless: temporal logic (sustained
    window, grace period) belongs in the SuccessReward wrapper, as in
    PlaceSuccessClassifier."""

    def __init__(self, run_dir: str | Path, device: str = "cpu"):
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        self.cameras = cfg["cameras"]
        self.rois = {k: tuple(v) for k, v in cfg["rois"].items()}
        self.block_dims = cfg["block_dims"]   # camera blocks only -- see cmd_score/predict's pose handling
        self.hole_names = cfg["hole_names"]
        self.use_pose = cfg.get("use_pose", False)
        self.demonstrated_chassis_t_eef_target = cfg.get("demonstrated_chassis_t_eef_target")
        self.pose_dim = cfg.get("pose_dim", 0) if self.use_pose else 0
        self.device = device
        self.encoder = FrozenImageEncoder(cfg["encoder"], tuple(cfg["size"]), device)
        ckpt = torch.load(run_dir / "head_final.pt", map_location=device, weights_only=True)
        self.head = ImageHead(ckpt["in_dim"], ckpt["out_dim"], cfg["hidden"], cfg["dropout"]).to(device)
        self.head.load_state_dict(ckpt["model_state_dict"])
        self.head.eval()
        self.scaler = FeatureScaler.load(run_dir / "scaler.pkl")

    def predict(self, frames: dict[str, np.ndarray], pose: np.ndarray | None = None) -> dict[str, float]:
        """``pose``: the (6,) EEF-target-frame gripper pose (see
        classifier_common.py::pose_in_eef_target_frame), REQUIRED iff this
        checkpoint's config.json has ``use_pose: true`` (see self.use_pose) --
        same convention as InsertionGruPredictor.update's pose arg."""
        if self.use_pose and pose is None:
            raise ValueError("This checkpoint was trained with use_pose=True -- "
                              "a pose must be passed to predict().")
        if not self.use_pose and pose is not None:
            raise ValueError("This checkpoint was trained with use_pose=False -- "
                              "predict() was passed a pose it can't use.")
        parts, present = [], []
        for cam, dim in zip(self.cameras, self.block_dims):
            if frames.get(cam) is not None:
                parts.append(self.encoder(frames[cam], roi=self.rois.get(cam))[0]); present.append(True)
            else:
                parts.append(np.zeros(dim, np.float32)); present.append(False)
        camera_vec = np.concatenate(parts)
        if self.use_pose:
            camera_vec = np.concatenate([camera_vec, pose.astype(np.float32)])
        z = self.scaler.transform(camera_vec[None]).astype(np.float32)
        offs = np.cumsum([0] + self.block_dims)
        for b, ok in enumerate(present):
            if not ok:
                z[:, offs[b]:offs[b + 1]] = 0.0
        probs = predict_proba(self.head, z, self.device)[0]
        return {name: float(p) for name, p in zip(self.hole_names, probs)}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "cv", "train-final", "score"])
    ap.add_argument("--clips", nargs="+", required=True,
                    help="glob(s) of RAW episode npz files (raw/episode_*.npz) -- "
                         "must have a holes_<episode>.npz sidecar next to each one")
    ap.add_argument("--cameras", nargs="+", default=["rgb"], help="npz image keys (rgb, rgb_left_wrist, ...)")
    ap.add_argument("--encoder", default="resnet18", choices=["resnet18", "resnet50", "dinov2_small", "dinov2_base"])
    ap.add_argument("--size", nargs=2, type=int, default=list(DEFAULT_SIZE), metavar=("H", "W"))
    ap.add_argument("--roi", nargs="*", default=[], help="camera=x0,y0,x1,y1 in source pixels")
    ap.add_argument("--jitter-cameras", nargs="*", default=[],
                    help="subset of --cameras to augment with a per-episode jittered ROI, "
                         "simulating mobile-base docking error (chassis-fixed cameras, e.g. "
                         "rgb rgb_left_wrist -- leave out an ego-centric/self-correcting "
                         "wrist camera like rgb_right_wrist)")
    ap.add_argument("--n-aug", type=int, default=1,
                    help="ROI replicas per episode for --jitter-cameras (replica 0 is always "
                         "the exact --roi box); 1 = no augmentation")
    ap.add_argument("--jitter-px", type=int, nargs=2, default=(0, 0), metavar=("DX", "DY"),
                    help="max |dx|,|dy| in SOURCE pixels for the jittered ROI (same box for "
                         "every frame of one episode -- the chassis doesn't move mid-episode)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true", help="recompute cached features")
    ap.add_argument("--n-folds", type=int, default=10, help="grouped K-fold; <=0 = leave-one-episode-out")
    ap.add_argument("--folds-file", default=None, help="JSON group->fold; created if missing, reused otherwise")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--camera-dropout", type=float, default=0.0)
    ap.add_argument("--use-pose", action="store_true",
                    help="Also feed the gripper-tip pose relative to the EEF target (jig) "
                         "frame, as one more feature block appended after the camera blocks "
                         "(see classifier_common.py's pose_in_eef_target_frame docstring). "
                         "Needs --task and episodes recorded with a valid calibration on every "
                         "frame; others raise. cv/train-final/score only.")
    ap.add_argument("--task", choices=sorted(_TASK_CONFIGS),
                    help="Which task's demonstrated_chassis_t_eef_target to use for --use-pose "
                         "(required with --use-pose).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="`score` only: a train-final run dir to score with")
    ap.add_argument("--batch-size", type=int, default=32, help="`score` only: encoder batch size")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.use_pose and not args.task:
        raise SystemExit("--use-pose requires --task (place_small/place_middle/"
                         "place_middle_cam/place_large/place_large_cam/place_small_cam)")
    {"extract": cmd_extract, "cv": cmd_cv, "train-final": cmd_train_final,
     "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
