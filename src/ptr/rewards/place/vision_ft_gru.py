#!/usr/bin/env python3
"""Vision + pose + F/T fusion success classifier, StatefulGRU structure.

Unlike image_tcn.py (fixed-horizon TCN, no unbounded memory), this model
keeps insertion_gru.py's StatefulGRU exactly as-is for the twist+wrench+pose
side (full per-episode BPTT, unbounded hidden state -- the deployed F/T+pose
recipe, untouched/not reused as weights, just the same architecture pattern)
and adds vision as a SECOND, independent per-tick input block, fused into the
same GRU. Two selectable vision modes (``--vision-window``):

  1 (single-step): the CURRENT frame's frozen CNN camera embeddings, appended
    raw (no extra compression) after twist+wrench+pose -- the GRU's own
    recurrence is the only temporal mechanism for vision here.
  5 (or any N>1): the last N frames' CNN embeddings, compressed per-tick by a
    SECOND WrenchEncoder-style conv sub-module (VisionWindowEncoder -- same
    class, reused: a short window of vision-feature "samples" is exactly the
    same shape problem as a window of wrench samples) before being appended.
    This gives the model both a short, explicit local-window smoothing (for
    the frame-to-frame flicker image_head.py's MLP/image_tcn.py's TCN both
    show) AND the GRU's unbounded memory on top.

Per-hole ((T, K), e.g. A/B) labels throughout (classifier_common.py has no
hand in this -- read_hole_labels/load_ft_pose_block are reused directly from
image_head.py/image_tcn.py), matching the per-hole convention already
established for the F/T+pose GRU and image_tcn.py. train_final only (no LOEO
here -- see insertion_gru.py's own LOEO function if that check is wanted
later; this mirrors the "just run the final training" preference already
used for the per-hole F/T+pose GRU).

Subcommand (run from the repo root):
    python src/ptr/rewards/place/vision_ft_gru.py train-final \\
        --clips "data/place_middle_cam/episodes/training/raw/episode_*.npz" \\
        --encoder resnet18 --cameras rgb rgb_left_wrist rgb_right_wrist \\
        --roi rgb=512,320,1280,1024 rgb_left_wrist=272,134,464,326 \\
              rgb_right_wrist=420,220,640,512 \\
        --task place_middle_cam --vision-window 1 \\
        --output-dir data/place_middle_cam/runs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (
    CausalWrenchHighpass, FeatureScaler, WrenchEncoder, causal_highpass_wrench, fit_scaler,
    load_twist_wrench_episode, timestamp)
from src.ptr.rewards.place.image_features import DEFAULT_SIZE, FrozenImageEncoder, extract_clip_features
from src.ptr.rewards.place.image_head import (
    _TASK_CONFIGS, _check_hole_names, _demonstrated_target, discover, episode_group,
    load_blocks_augmented, load_pose_block, parse_rois, read_hole_labels,
)
from src.ptr.rewards.place.image_tcn import (
    FT_POSE_DIM, N_WRENCH_AXES, POSE_DIM, TWIST_DIM, WRENCH_EMBED_DIM, WRENCH_HIDDEN_CHANNELS,
    WRENCH_KERNEL_SIZE, WRENCH_POOL, WRENCH_SAMPLES_PER_STEP, load_ft_pose_block,
)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _bce_loss, _pos_weight

# --- Converged GRU hyperparameters (insertion_gru.py's own recipe, reused
#     verbatim -- this is the same architecture pattern, not the same
#     weights/checkpoint) -------------------------------------------------------
GRU_HIDDEN_SIZE = 256
GRU_NUM_LAYERS = 1
GRU_DROPOUT = 0.2
DEFAULT_EPOCHS = 80
DEFAULT_LR = 2.0e-3
DEFAULT_WEIGHT_DECAY = 4.0e-4
DEFAULT_GRAD_CLIP = 2.0
DEFAULT_LABEL_SMOOTHING = 0.01
DEFAULT_PATIENCE = 30
DEFAULT_SEED = 42
SCALER_CLIP_VALUE = 10.0
EXPERIMENT_NAME = "vision_ft_gru"

# --- Vision-window sub-encoder (only when --vision-window > 1) ---------------
VISION_WINDOW_EMBED_DIM = 64
VISION_WINDOW_HIDDEN_CHANNELS = [128]
VISION_WINDOW_KERNEL_SIZE = 5
VISION_WINDOW_POOL = "last"


# --- Model ---------------------------------------------------------------------

class FusionStatefulGRU(nn.Module):
    """StatefulGRU (insertion_gru.py's architecture, ported not imported --
    that deployed checkpoint's class stays untouched) + a second, independent
    per-tick vision input block. Feature layout (fixed, by construction --
    see load_episodes): [twist(TWIST_DIM), wrench_raw(wrench_raw_dim),
    pose(POSE_DIM), vision_window_flat(vision_window_len * vision_dim)].
    ``vision_encoder=None`` (single-step): the vision block passes through
    unencoded. Otherwise (window>1): a WrenchEncoder-style conv compresses it
    first -- see module docstring."""

    def __init__(self, input_dim: int, output_dim: int, hidden_size: int, num_layers: int,
                 dropout: float, vision_dim: int, vision_window_len: int,
                 wrench_encoder: Optional[WrenchEncoder] = None,
                 wrench_start_idx: Optional[int] = None, wrench_raw_dim: Optional[int] = None,
                 n_wrench_axes: Optional[int] = None, wrench_samples_per_step: Optional[int] = None,
                 vision_encoder: Optional[WrenchEncoder] = None, use_pose: bool = True):
        super().__init__()
        self.wrench_encoder = wrench_encoder
        self.wrench_start_idx = wrench_start_idx
        self.wrench_raw_dim = wrench_raw_dim
        self.n_wrench_axes = n_wrench_axes
        self.wrench_samples_per_step = wrench_samples_per_step
        self.vision_encoder = vision_encoder
        self.vision_dim = vision_dim
        self.vision_window_len = vision_window_len
        # Vision block sits right after [pose] (and, if present, [twist,
        # wrench_raw] before that) -- a FIXED offset once wrench is
        # compressed, independent of the raw wrench_raw_dim. wrench_encoder
        # is None for the pose+vision-only (no F/T) recipe.
        ft_prefix_after_encoding = (wrench_start_idx + wrench_encoder.output_dim
                                    if wrench_encoder is not None else 0)
        self.vision_start_idx = ft_prefix_after_encoding + (POSE_DIM if use_pose else 0)

        effective_dim = input_dim
        if wrench_encoder is not None:
            effective_dim = effective_dim - wrench_raw_dim + wrench_encoder.output_dim
        if vision_encoder is not None:
            effective_dim = effective_dim - vision_dim * vision_window_len + vision_encoder.output_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.input_proj = nn.Linear(effective_dim, hidden_size)
        self.gru = nn.GRU(
            input_size=hidden_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0, bidirectional=False)
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim))

    def _encode_wrench(self, x: torch.Tensor) -> torch.Tensor:
        if self.wrench_encoder is None:
            return x
        ws, wd = self.wrench_start_idx, self.wrench_raw_dim
        pre, wflat, post = x[..., :ws], x[..., ws:ws + wd], x[..., ws + wd:]
        w3d = wflat.reshape(*wflat.shape[:-1], self.wrench_samples_per_step, self.n_wrench_axes)
        wenc = self.wrench_encoder(w3d)
        return torch.cat([pre, wenc, post], dim=-1)

    def _encode_vision(self, x: torch.Tensor) -> torch.Tensor:
        if self.vision_encoder is None:
            return x
        vs, vlen, vd = self.vision_start_idx, self.vision_window_len, self.vision_dim
        pre, vflat, post = x[..., :vs], x[..., vs:vs + vlen * vd], x[..., vs + vlen * vd:]
        v3d = vflat.reshape(*vflat.shape[:-1], vlen, vd)
        venc = self.vision_encoder(v3d)
        return torch.cat([pre, venc, post], dim=-1)

    def forward(self, x: torch.Tensor, h0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, input_dim) -> per-timestep logits (B, T, output_dim)."""
        x = self._encode_wrench(x)
        x = self._encode_vision(x)
        x = self.input_proj(x)
        gru_out, _ = self.gru(x, h0)
        return self.output_fc(gru_out)

    def step(self, x_t: torch.Tensor, hidden: Optional[torch.Tensor] = None
             ) -> tuple[torch.Tensor, torch.Tensor]:
        x_t = self._encode_wrench(x_t)
        x_t = self._encode_vision(x_t)
        x_t = self.input_proj(x_t)
        gru_out, hidden = self.gru(x_t, hidden)
        logits = self.output_fc(gru_out)
        return logits.squeeze(-1), hidden

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)


def _build_wrench_encoder() -> WrenchEncoder:
    return WrenchEncoder(
        samples_per_step=WRENCH_SAMPLES_PER_STEP, n_axes=N_WRENCH_AXES,
        embed_dim=WRENCH_EMBED_DIM, hidden_channels=WRENCH_HIDDEN_CHANNELS,
        kernel_size=WRENCH_KERNEL_SIZE, pool=WRENCH_POOL)


def _build_vision_encoder(vision_dim: int, vision_window_len: int) -> Optional[WrenchEncoder]:
    if vision_window_len <= 1:
        return None
    return WrenchEncoder(
        samples_per_step=vision_window_len, n_axes=vision_dim,
        embed_dim=VISION_WINDOW_EMBED_DIM, hidden_channels=VISION_WINDOW_HIDDEN_CHANNELS,
        kernel_size=min(VISION_WINDOW_KERNEL_SIZE, vision_window_len), pool=VISION_WINDOW_POOL)


def _build_model(input_dim: int, output_dim: int, vision_dim: int,
                 vision_window_len: int, use_ft: bool = True,
                 use_pose: bool = True) -> FusionStatefulGRU:
    """``use_ft=False`` builds the pose+vision-only recipe (no twist/wrench,
    no WrenchEncoder at all) -- feature layout [pose, vision(-window)]
    instead of [twist, wrench_raw, pose, vision(-window)]. ``use_pose=False``
    drops the relative-pose block (twist + wrench + vision stay); both False = vision only."""
    wrench_kwargs = {}
    if use_ft:
        wrench_kwargs = dict(
            wrench_encoder=_build_wrench_encoder(), wrench_start_idx=TWIST_DIM,
            wrench_raw_dim=WRENCH_SAMPLES_PER_STEP * N_WRENCH_AXES, n_wrench_axes=N_WRENCH_AXES,
            wrench_samples_per_step=WRENCH_SAMPLES_PER_STEP)
    return FusionStatefulGRU(
        input_dim=input_dim, output_dim=output_dim, hidden_size=GRU_HIDDEN_SIZE,
        num_layers=GRU_NUM_LAYERS, dropout=GRU_DROPOUT,
        vision_dim=vision_dim, vision_window_len=vision_window_len,
        vision_encoder=_build_vision_encoder(vision_dim, vision_window_len), use_pose=use_pose,
        **wrench_kwargs)


# --- Data: per-episode fused [twist, wrench, pose, vision(-window)] sequence --

def _prefix_block(path: Path, target, use_ft: bool, use_pose: bool) -> np.ndarray:
    """The non-vision columns of one raw episode: [twist, wrench, pose] (use_ft and use_pose),
    [twist, wrench] (use_ft only: the pose columns, the LAST POSE_DIM of load_ft_pose_block,
    are cut), or [pose] (use_pose only)."""
    if not use_ft and not use_pose:   # vision-only: an empty (T, 0) prefix, no pose needed (works without a calibration)
        return np.zeros((np.load(path, allow_pickle=True)["timestamp"].reshape(-1).shape[0], 0), np.float32)
    if not use_ft:
        return load_pose_block(path, target)
    if not use_pose:   # no pose columns: also needs no mobile-base calibration
        return load_twist_wrench_episode(
            path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
            twist_source=TWIST_SOURCE, use_pose=False)["features"]
    block = load_ft_pose_block(path, target)
    assert block.shape[1] == FT_POSE_DIM, block.shape
    return block


def _windowed_vision(vision_feats: np.ndarray, window: int) -> np.ndarray:
    """(T, D) -> (T, window*D): row t = flattened vision[t-window+1 .. t],
    left-padded by repeating frame 0 (same convention as contact_state_tcn.py/
    image_tcn.py's own windowing)."""
    if window <= 1:
        return vision_feats
    T = vision_feats.shape[0]
    padded = np.concatenate([np.repeat(vision_feats[:1], window - 1, axis=0), vision_feats], axis=0)
    return np.stack([padded[t:t + window].reshape(-1) for t in range(T)])


def rois_for_path(path: Path, default_rois: dict, rois_by_match: dict | None) -> dict:
    """Crop boxes for one clip. ``rois_by_match`` ({substring: {camera: box}}) lets one model be trained on
    several objects whose cameras need different crops: the first substring found in the clip's path wins,
    otherwise ``default_rois`` (the single-object behaviour)."""
    for key, boxes in (rois_by_match or {}).items():
        if key in str(path):
            return {cam: tuple(box) for cam, box in boxes.items()}
    return default_rois


def load_episodes(paths: list[Path], cameras: list[str], jitter_cameras: list[str],
                  encoder: FrozenImageEncoder, rois: dict, n_aug: int,
                  jitter_px: tuple[int, int], seed: int, target,
                  vision_window_len: int, use_ft: bool = True, use_pose: bool = True,
                  single_output: bool = False,
                  rois_by_match: dict | None = None) -> tuple[list[dict], list[str], int]:
    """Per-episode (+ augmentation replica) fused sequences: features
    (T, (FT_POSE_DIM or POSE_DIM) + vision_window_len*vision_dim), labels
    (T, K). ``use_ft=False`` drops twist+wrench entirely -- pose+vision only
    (see load_pose_block vs load_ft_pose_block). Returns (episodes,
    hole_names, vision_dim). ``single_output=True``: ONE label per step, 1 only while every hole is
    placed (min over holes) -- the task-success target of the single-output F/T model."""
    episodes: list[dict] = []
    hole_names = None
    vision_dim = None
    for p in paths:
        y, names = read_hole_labels(p)
        if single_output:
            y, names = y.min(axis=1, keepdims=True), ["all_holes"]
        hole_names = _check_hole_names(p, names, hole_names)
        pose_prefix = _prefix_block(p, target, use_ft, use_pose)
        group = episode_group(p)
        replicas = load_blocks_augmented(p, cameras, jitter_cameras, encoder,
                                         rois_for_path(p, rois, rois_by_match), n_aug, jitter_px, seed)
        for r, blocks in enumerate(replicas):
            vision = np.concatenate(blocks, axis=1).astype(np.float32)
            if vision_dim is None:
                vision_dim = vision.shape[1]
            vision_windowed = _windowed_vision(vision, vision_window_len)
            x = np.concatenate([pose_prefix, vision_windowed], axis=1).astype(np.float32)
            assert x.shape[0] == y.shape[0], (
                f"{p.name} replica {r}: features T={x.shape[0]} != labels T={y.shape[0]}")
            episodes.append({"path": p, "group": group, "replica": r, "features": x, "labels": y})
    return episodes, hole_names, vision_dim


# --- Training (full-episode BPTT, batch size 1 -- insertion_gru.py's recipe) -

def train_fusion_gru(
    train_episodes: list[tuple[torch.Tensor, torch.Tensor]], vision_dim: int,
    vision_window_len: int, output_dim: int, use_ft: bool = True, use_pose: bool = True,
    pose_noise: Optional[tuple[int, np.ndarray]] = None,
    epochs: int = DEFAULT_EPOCHS, lr: float = DEFAULT_LR, weight_decay: float = DEFAULT_WEIGHT_DECAY,
    grad_clip: float = DEFAULT_GRAD_CLIP, label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    patience: Optional[int] = DEFAULT_PATIENCE, seed: Optional[int] = DEFAULT_SEED,
    device: torch.device = torch.device("cpu"),
) -> tuple[FusionStatefulGRU, dict]:
    """No hold-out here (train_final's "monitor on the training set itself"
    convention, same as insertion_gru.py/image_tcn.py) -- val_episodes ==
    train_episodes, matching insertion_gru.py's train_final call pattern.

    ``pose_noise=(start, amp)``: each epoch, every training episode gets ONE random constant offset
    ``uniform(-1, 1) * amp`` (``amp``: (POSE_DIM,), in scaled units) added to its pose columns
    ``start:start+POSE_DIM`` -- a docking/grasp error is constant over an episode. The "val" pass
    that picks the best epoch stays clean."""
    if seed is not None:
        torch.manual_seed(seed)
    input_dim = train_episodes[0][0].shape[-1]
    model = _build_model(input_dim, output_dim, vision_dim, vision_window_len, use_ft,
                         use_pose).to(device)
    pos_weight = _pos_weight(train_episodes, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)

    best_state, best_val_loss, epochs_since_best = None, float("inf"), 0
    for _epoch in range(epochs):
        model.train()
        for idx in rng.permutation(len(train_episodes)):
            features, labels = train_episodes[idx]
            if pose_noise is not None:
                start, amp = pose_noise
                features = features.clone()
                features[:, start:start + POSE_DIM] += torch.from_numpy(
                    (rng.uniform(-1.0, 1.0, POSE_DIM) * amp).astype(np.float32))
            features, labels = features.unsqueeze(0).to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(features).squeeze(0)
            loss = _bce_loss(logits, labels, pos_weight, label_smoothing)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, labels in train_episodes:
                features, labels = features.unsqueeze(0).to(device), labels.to(device)
                logits = model(features).squeeze(0)
                val_loss += _bce_loss(logits, labels, pos_weight, label_smoothing).item()
        val_loss /= max(len(train_episodes), 1)

        previous_best = best_val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if val_loss < previous_best - 1e-4:
            epochs_since_best = 0
        elif patience is not None:
            epochs_since_best += 1
        if patience is not None and epochs_since_best >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"val_loss": best_val_loss}


def train_final(paths: list[Path], cameras: list[str], jitter_cameras: list[str],
                encoder: FrozenImageEncoder, rois: dict, n_aug: int, jitter_px: tuple[int, int],
                seed: int, task: str, target, vision_window_len: int,
                output_dir: str | Path, use_ft: bool = True, use_pose: bool = True,
                pose_noise_pos: float = 0.0, pose_noise_yaw_deg: float = 0.0,
                single_output: bool = False, rois_by_match: dict | None = None, **train_kwargs) -> Path:
    """``pose_noise_pos`` (m, x/y/z) / ``pose_noise_yaw_deg``: max |offset| of the random constant
    per-episode offset added to the relative pose while training (0 = no noise; needs use_pose)."""
    episodes, hole_names, vision_dim = load_episodes(
        paths, cameras, jitter_cameras, encoder, rois, n_aug, jitter_px, seed, target,
        vision_window_len, use_ft, use_pose, single_output, rois_by_match)
    K = len(hole_names)
    print(f"Training FINAL FusionStatefulGRU on {len(episodes)} episode entries "
          f"({len({ep['path'] for ep in episodes})} raw episodes), "
          f"vision_window={vision_window_len}, holes={hole_names}"
          f"{'' if use_ft else ' (pose+vision only, no F/T)'}{'' if use_pose else ' (no relative pose)'}"
          f"{f' (pose noise +-{pose_noise_pos * 100:g} cm, +-{pose_noise_yaw_deg:g} deg yaw)' if pose_noise_pos or pose_noise_yaw_deg else ''}")

    scaler = fit_scaler([ep["features"] for ep in episodes], clip_value=SCALER_CLIP_VALUE)
    sequences = [(torch.from_numpy(scaler.transform(ep["features"]).astype(np.float32)),
                 torch.from_numpy(ep["labels"])) for ep in episodes]

    pose_noise = None
    if pose_noise_pos or pose_noise_yaw_deg:
        assert use_pose, "pose noise needs the pose block"
        start = (TWIST_DIM + WRENCH_SAMPLES_PER_STEP * N_WRENCH_AXES) if use_ft else 0
        amp = np.array([pose_noise_pos] * 3 + [0.0, 0.0, np.radians(pose_noise_yaw_deg)])  # x y z roll pitch yaw
        pose_noise = (start, amp / scaler.std_[start:start + POSE_DIM])   # raw units -> scaled units
    model, _ = train_fusion_gru(sequences, vision_dim, vision_window_len, K, use_ft, use_pose,
                                pose_noise, seed=seed, **train_kwargs)

    tag = (f"w{vision_window_len}" + ("" if use_ft else "_noft") + ("" if use_pose else "_nopose")
           + ("_posenoise" if pose_noise is not None else "") + ("_single" if single_output else ""))
    run_dir = Path(output_dir) / f"{EXPERIMENT_NAME}_{tag}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "input_dim": sequences[0][0].shape[-1],
               "output_dim": K, "hole_names": hole_names, "vision_dim": vision_dim,
               "vision_window_len": vision_window_len}, run_dir / "model_final.pt")
    scaler.save(run_dir / "scaler.pkl")
    config = {
        "cameras": cameras, "rois": {k: list(v) for k, v in rois.items()},
        "rois_by_match": {m: {k: list(v) for k, v in b.items()} for m, b in (rois_by_match or {}).items()} or None,
        "jitter_cameras": list(jitter_cameras), "n_aug": n_aug, "jitter_px": list(jitter_px),
        "encoder": encoder.name, "size": list(encoder.size), "hole_names": hole_names,
        "vision_window_len": vision_window_len, "vision_dim": vision_dim, "use_ft": use_ft,
        "use_pose": use_pose, "pose_noise_pos_m": pose_noise_pos,
        "pose_noise_yaw_deg": pose_noise_yaw_deg, "task": task, "demonstrated_chassis_t_eef_target": [float(v) for v in target],
        "ft_pose_dim": (FT_POSE_DIM if use_pose else FT_POSE_DIM - POSE_DIM) if use_ft else (POSE_DIM if use_pose else 0),
        "provenance": {
            "num_episodes": len({ep["path"] for ep in episodes}),
            "episodes": sorted({str(ep["path"].name) for ep in episodes}),
            "n_entries": len(episodes),
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved deployment artifacts in {run_dir}: model_final.pt, scaler.pkl, config.json")
    return run_dir


class VisionFtGruPredictor:
    """Loads a train-final run_dir and batch-scores raw episodes (mirrors
    image_tcn.py's VisionTCNPredictor)."""

    def __init__(self, run_dir: str | Path, device: str = "cpu"):
        run_dir = Path(run_dir)
        self.config = json.loads((run_dir / "config.json").read_text())
        self.device = torch.device(device)
        self.encoder = FrozenImageEncoder(self.config["encoder"], tuple(self.config["size"]), device)
        self.rois = {k: tuple(v) for k, v in self.config["rois"].items()}
        self.rois_by_match = self.config.get("rois_by_match")   # multi-object model: crop boxes per object
        self.cameras = self.config["cameras"]
        self.hole_names = self.config["hole_names"]
        self.vision_window_len = self.config["vision_window_len"]
        self.vision_dim = self.config["vision_dim"]
        self.use_ft = self.config.get("use_ft", True)
        self.use_pose = self.config.get("use_pose", True)
        self.demonstrated_chassis_t_eef_target = self.config["demonstrated_chassis_t_eef_target"]

        checkpoint = torch.load(run_dir / "model_final.pt", map_location=self.device,
                                weights_only=False)
        self.model = _build_model(checkpoint["input_dim"], checkpoint["output_dim"],
                                  self.vision_dim, self.vision_window_len, self.use_ft, self.use_pose)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()
        self.scaler = FeatureScaler.load(run_dir / "scaler.pkl")
        # Streaming state (reset() / encode_frames() / update()), used by the online reward.
        self.wrench_highpass = CausalWrenchHighpass(WRENCH_HIGHPASS_ALPHA)
        self._hidden = None
        self._last_vision: dict[str, np.ndarray] = {}
        self.reset()

    def use_object(self, key: str) -> None:
        """Multi-object model: switch the live crop boxes (encode_frames) to the ones trained for ``key``
        (a key of config['rois_by_match'], e.g. the task name)."""
        self.rois = {cam: tuple(box) for cam, box in self.rois_by_match[key].items()}

    def reset(self) -> None:
        """Clear the per-episode streaming state: GRU hidden state, wrench high-pass baseline
        and the held per-camera features. Call once per episode before the first update()."""
        self._hidden = self.model.init_hidden(batch_size=1, device=self.device)
        self.wrench_highpass.reset()
        self._last_vision = {}

    @torch.no_grad()
    def encode_frames(self, frames: dict[str, np.ndarray]) -> np.ndarray | None:
        """One tick's ``(len(cameras) * encoder.output_dim,)`` vision feature, the cameras in the
        training order -- cropped with the run's own boxes, exactly as score_episode does. A camera
        missing this tick keeps its last feature; None until every camera has been seen once."""
        for cam in self.cameras:
            frame = frames.get(cam)
            if frame is not None and getattr(frame, "size", 0) > 0:
                self._last_vision[cam] = self.encoder(np.asarray(frame), self.rois.get(cam))[0]
        if any(cam not in self._last_vision for cam in self.cameras):
            return None
        return np.concatenate([self._last_vision[cam] for cam in self.cameras]).astype(np.float32)

    @torch.no_grad()
    def update(self, twist: np.ndarray, wrench: np.ndarray, pose: np.ndarray,
               vision: np.ndarray) -> np.ndarray:
        """One streaming step -> ``(K,)`` per-hole P(placed) (the same number score_episode gives
        for this tick). ``twist`` (6,), ``wrench`` (WRENCH_SAMPLES_PER_STEP, 6) raw gripper-tip window
        (the causal high-pass is applied here) and ``pose`` (6,) in the EEF-target frame -- the
        blocks the run was trained with (use_ft / use_pose); the unused ones are ignored.
        ``vision`` is encode_frames()'s output."""
        assert self.vision_window_len == 1, "streaming supports vision_window=1 only"
        blocks = []
        if self.use_ft:
            wrench_f = self.wrench_highpass.step(np.asarray(wrench, np.float32))
            blocks += [np.asarray(twist, np.float32).reshape(-1), wrench_f.reshape(-1)]
        if self.use_pose:
            blocks.append(np.asarray(pose, np.float32).reshape(-1))
        x = np.concatenate(blocks + [np.asarray(vision, np.float32)]).reshape(1, -1)
        z = self.scaler.transform(x).astype(np.float32)
        x_t = torch.from_numpy(z).unsqueeze(0).to(self.device)   # (1, 1, D)
        logits, self._hidden = self.model.step(x_t, self._hidden)
        return torch.sigmoid(logits).reshape(-1).cpu().numpy()

    @torch.no_grad()
    def score_episode(self, path: Path) -> np.ndarray:
        """(T, K) per-hole P(placed) for one RAW episode, full-sequence
        forward (no hidden-state streaming needed for offline scoring)."""
        pose_prefix = _prefix_block(path, self.demonstrated_chassis_t_eef_target,
                                    self.use_ft, self.use_pose)
        rois = rois_for_path(path, self.rois, self.rois_by_match)   # offline: crops picked from the clip's path
        blocks = [extract_clip_features(path, cam, self.encoder, rois.get(cam))
                 for cam in self.cameras]
        vision = np.concatenate(blocks, axis=1).astype(np.float32)
        vision_windowed = _windowed_vision(vision, self.vision_window_len)
        x = np.concatenate([pose_prefix, vision_windowed], axis=1).astype(np.float32)
        z = self.scaler.transform(x).astype(np.float32)
        logits = self.model(torch.from_numpy(z).unsqueeze(0).to(self.device)).squeeze(0)
        return torch.sigmoid(logits).cpu().numpy()


def cmd_score(args) -> None:
    predictor = VisionFtGruPredictor(args.run_dir, device=args.device)
    run_tag = Path(args.run_dir).name   # disambiguates scores across runs/configs -- never drop this
    paths = discover(args.clips)
    out_dir = Path(args.output_dir) if args.output_dir else None
    for p in paths:
        timestamp_arr = np.load(p, allow_pickle=True)["timestamp"]
        probs = predictor.score_episode(p)
        dest = (out_dir or p.parent) / f"vision_ft_gru_{run_tag}_scores_{p.stem}.npz"
        np.savez(dest, score=probs, hole_names=np.array(predictor.hole_names), timestamp=timestamp_arr)
        mean_str = " ".join(f"{n}={m:.3f}" for n, m in zip(predictor.hole_names, probs.mean(axis=0)))
        print(f"{p.name}: scored {len(probs)} frames -> {dest}  mean P: {mean_str}")


# --- CLI -------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train-final", "score"])
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--cameras", nargs="+", default=["rgb"])
    ap.add_argument("--encoder", default="resnet18", choices=["resnet18", "resnet50", "dinov2_small", "dinov2_base"])
    ap.add_argument("--size", nargs=2, type=int, default=list(DEFAULT_SIZE), metavar=("H", "W"))
    ap.add_argument("--roi", nargs="*", default=[])
    ap.add_argument("--roi-json", default=None,
                    help="JSON {path-substring: {camera: [x0, y0, x1, y1]}}: per-object crop boxes for a model trained on "
                         "several objects (the first substring found in a clip's path wins; --roi is the fallback)")
    ap.add_argument("--jitter-cameras", nargs="*", default=[])
    ap.add_argument("--n-aug", type=int, default=1)
    ap.add_argument("--jitter-px", type=int, nargs=2, default=(0, 0), metavar=("DX", "DY"))
    ap.add_argument("--task", choices=sorted(_TASK_CONFIGS),
                    help="Which task's demonstrated_chassis_t_eef_target for the pose block. "
                         "Required for train-final; unused for score (the run_dir's own "
                         "config.json has it).")
    ap.add_argument("--use-ft", action=argparse.BooleanOptionalAction, default=True,
                    help="Also include twist+wrench alongside pose (--no-use-ft: pose+vision "
                         "only, no F/T at all -- see load_pose_block vs load_ft_pose_block).")
    ap.add_argument("--use-pose", action=argparse.BooleanOptionalAction, default=True,
                    help="Include the relative pose (--no-use-pose: twist + wrench + vision only).")
    ap.add_argument("--pose-noise-pos", type=float, default=0.0, metavar="M",
                    help="Training only: random constant per-episode offset on the relative pose x/y/z, "
                         "uniform +-M metres, fresh every epoch (e.g. 0.01 = 1 cm).")
    ap.add_argument("--pose-noise-yaw-deg", type=float, default=0.0, metavar="DEG",
                    help="Same, for yaw: uniform +-DEG degrees (e.g. 5).")
    ap.add_argument("--single-output", action="store_true",
                    help="Train ONE success output (all holes placed) instead of one output per hole.")
    ap.add_argument("--vision-window", type=int, default=1,
                    help="1 = single current-frame vision (no extra compression). >1 = that many "
                         "trailing frames, compressed by a WrenchEncoder-style conv sub-module "
                         "before fusing with F/T+pose (see module docstring).")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--run-dir", default=None, help="`score` only")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.cmd == "score":
        if not args.run_dir:
            raise SystemExit("--run-dir is required for the `score` subcommand")
        cmd_score(args)
        return

    if not args.task:
        raise SystemExit("--task is required for train-final")
    enc = FrozenImageEncoder(args.encoder, tuple(args.size), args.device)
    rois = parse_rois(args.roi)
    rois_by_match = json.loads(Path(args.roi_json).read_text()) if args.roi_json else None
    if rois_by_match and not rois:
        rois = {cam: tuple(box) for cam, box in next(iter(rois_by_match.values())).items()}   # default = first object
    paths = discover(args.clips)
    jitter_px = tuple(args.jitter_px)
    target = _demonstrated_target(args.task)
    train_final(paths, args.cameras, args.jitter_cameras, enc, rois, args.n_aug, jitter_px,
               args.seed, args.task, target, args.vision_window, args.output_dir, args.use_ft,
               args.use_pose, args.pose_noise_pos, args.pose_noise_yaw_deg,
               single_output=args.single_output, rois_by_match=rois_by_match,
               epochs=args.epochs, lr=args.lr, device=torch.device(args.device))


if __name__ == "__main__":
    main()
