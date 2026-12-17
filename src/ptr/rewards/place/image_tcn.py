#!/usr/bin/env python3
"""Fixed-horizon TCN temporal head for the pure-vision success classifier.

Unlike image_head.py's ImageHead (a stateless per-frame MLP -- every frame of
every episode trained/scored as an independent, shuffled example), this model
sees a FIXED window of OBS_WINDOW_LEN consecutive per-frame feature vectors
(the same frozen CNN camera blocks image_head.py extracts/caches, optionally +
--use-pose's feature block) and outputs one per-hole success logit for the
window's LAST (current) tick, via a causal dilated TCN.

``--use-pose`` here means the EXACT twist+wrench+pose feature recipe
insertion_gru.py's F/T+pose StatefulGRU was trained with (twist, a causal
high-pass wrench window, and the EEF-target-frame pose -- see
load_ft_pose_block/classifier_common.py::load_twist_wrench_episode), not pose
alone -- so the fusion model sees IDENTICAL F/T features to the
already-validated F/T+pose model, just added alongside vision instead of
replacing it. The raw wrench sub-window is compressed by its own
WrenchEncoder (same as StatefulGRU/ContactStateTCN) before reaching the TCN,
via VisionTCN._encode_wrench -- ported verbatim from those two.

Architecture directly REUSES contact_state_tcn.py's TemporalBlock/
CausalConv1d (imported, not duplicated -- they have no wrench-specific
coupling, just generic causal 1-D conv blocks) and its windowing/
fixed-horizon training recipe. contact_state_tcn.py's own docstring explains
why fixed-horizon windowing (every tick of every episode -> one i.i.d.
training example) beats a full per-episode GRU when demo counts are small:
that applies even more here, since vision training has the same 8-episode
LOEO-fold ceiling as the F/T data, no matter how many raw frames each episode
contributes.

Subcommands (run from the repo root), same --clips/--cameras/--roi/
--jitter-cameras/--n-aug/--jitter-px/--use-pose/--task convention as
image_head.py (point --clips at RAW episodes, not *_clean_contact.npz clips):

  cv           grouped K-fold cross-validation; prints per-hole AUROC/F1
  train-final  fit on all episodes and save a deployable model
  score        batch-score raw episodes with a trained run_dir

Example:
    python src/ptr/rewards/place/image_tcn.py train-final \\
        --clips "data/place_middle_cam/episodes/training/raw/episode_*.npz" \\
        --encoder resnet18 --cameras rgb rgb_left_wrist rgb_right_wrist \\
        --roi rgb=512,320,1280,1024 rgb_left_wrist=272,134,464,326 \\
              rgb_right_wrist=420,220,640,512 \\
        --use-pose --task place_middle_cam --window 5 \\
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
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (
    FeatureScaler, WrenchEncoder, average_precision, best_f1, causal_highpass_wrench, f1_at,
    fit_scaler, load_twist_wrench_episode, roc_auc, timestamp,
)
from src.ptr.rewards.place.contact_state_tcn import TemporalBlock, _tcn_config_for_window
from src.ptr.rewards.place.image_features import DEFAULT_SIZE, FrozenImageEncoder
from src.ptr.rewards.place.image_head import (
    _TASK_CONFIGS, _check_hole_names, _demonstrated_target, discover, episode_group,
    load_blocks_augmented, load_pose_block, make_folds, parse_rois, read_hole_labels,
)

# --- Converged-recipe-style hyperparameters (mirrors contact_state_tcn.py's
#     own module-level constants) ----------------------------------------------
OBS_WINDOW_LEN = 5   # the fixed horizon -- 5 consecutive ticks of context
TCN_KERNEL_SIZE = 3
TCN_DILATION_BASE = 2
TCN_CHANNELS = 32
TCN_DROPOUT = 0.2
EMBED_DIM = 64

# --use-pose's F/T+pose block -- IDENTICAL constants to insertion_gru.py's
# converged recipe, so load_ft_pose_block produces the same features that
# model was trained on (see module docstring).
WRENCH_SAMPLES_PER_STEP = 40
N_WRENCH_AXES = 6
TWIST_DIM = 6
WRENCH_EMBED_DIM = 30
WRENCH_HIDDEN_CHANNELS = [16, 32, 16]
WRENCH_KERNEL_SIZE = 5
WRENCH_POOL = "last"
WRENCH_HIGHPASS_ALPHA = 0.1
POSE_DIM = 6
FT_POSE_DIM = TWIST_DIM + WRENCH_SAMPLES_PER_STEP * N_WRENCH_AXES + POSE_DIM
TWIST_SOURCE = "pose_diff"


def load_ft_pose_block(path: Path, demonstrated_chassis_t_eef_target) -> np.ndarray:
    """(T, TWIST_DIM + wrench_raw_dim + POSE_DIM) twist + RAW (not yet
    WrenchEncoder-compressed) causal-high-passed wrench window + EEF-target
    pose, for one RAW episode npz -- the EXACT feature recipe
    insertion_gru.py's F/T+pose StatefulGRU uses
    (classifier_common.py::load_twist_wrench_episode with
    wrench_transform=causal_highpass_wrench, twist_source='pose_diff',
    use_pose=True), so this fusion model sees identical F/T+pose features to
    that already-validated model. VisionTCN compresses the wrench sub-window
    with its own WrenchEncoder (see _encode_wrench) before the TCN sees it."""
    return load_twist_wrench_episode(
        path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=True,
        demonstrated_chassis_t_eef_target=demonstrated_chassis_t_eef_target)["features"]

DEFAULT_EPOCHS = 80
DEFAULT_LR = 2.0e-3
DEFAULT_WEIGHT_DECAY = 4.0e-4
DEFAULT_GRAD_CLIP = 2.0
DEFAULT_LABEL_SMOOTHING = 0.01
DEFAULT_PATIENCE = 15
DEFAULT_BATCH_SIZE = 512
DEFAULT_SEED = 0
SCALER_CLIP_VALUE = 10.0
EXPERIMENT_NAME = "image_tcn"


# --- Model ---------------------------------------------------------------------

class VisionTCN(nn.Module):
    """Fixed window of per-frame vision(+F/T+pose) feature vectors -> one
    success logit per hole, for the window's LAST (current) tick.
    TemporalBlock is imported directly from contact_state_tcn.py.

    ``wrench_encoder`` (optional): when --use-pose is on, the per-tick vector
    also carries a RAW wrench sub-window (see load_ft_pose_block) that needs
    compressing before the TCN sees it -- _encode_wrench is ported verbatim
    from StatefulGRU/ContactStateTCN's own method of the same name."""

    def __init__(self, input_dim: int, out_dim: int, num_channels: list[int],
                 kernel_size: int, dilation_base: int, dropout: float, embed_dim: int,
                 wrench_encoder: Optional[WrenchEncoder] = None,
                 wrench_start_idx: Optional[int] = None, wrench_raw_dim: Optional[int] = None,
                 n_wrench_axes: Optional[int] = None, wrench_samples_per_step: Optional[int] = None):
        super().__init__()
        self.wrench_encoder = wrench_encoder
        self.wrench_start_idx = wrench_start_idx
        self.wrench_raw_dim = wrench_raw_dim
        self.n_wrench_axes = n_wrench_axes
        self.wrench_samples_per_step = wrench_samples_per_step

        effective_dim = input_dim
        if wrench_encoder is not None:
            effective_dim = input_dim - wrench_raw_dim + wrench_encoder.output_dim
        self.input_proj = weight_norm(nn.Conv1d(effective_dim, num_channels[0], 1))
        self.blocks = nn.ModuleList()
        for i, out_channels in enumerate(num_channels):
            in_channels = num_channels[i - 1] if i > 0 else num_channels[0]
            self.blocks.append(TemporalBlock(
                in_channels, out_channels, kernel_size, dilation_base ** i, dropout))
        self.embed_proj = nn.Linear(num_channels[-1], embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, out_dim))

    def _encode_wrench(self, x: torch.Tensor) -> torch.Tensor:
        if self.wrench_encoder is None:
            return x
        ws, wd = self.wrench_start_idx, self.wrench_raw_dim
        pre = x[..., :ws]
        wflat = x[..., ws:ws + wd]
        post = x[..., ws + wd:]
        w3d = wflat.reshape(*wflat.shape[:-1], self.wrench_samples_per_step, self.n_wrench_axes)
        wenc = self.wrench_encoder(w3d)
        return torch.cat([pre, wenc, post], dim=-1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, window, input_dim) -> (B, embed_dim) at the window's last tick."""
        x = self._encode_wrench(x)
        x = x.transpose(1, 2)              # (B, effective_dim, window)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = x[:, :, -1]                    # causal: last tick only
        return self.embed_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, out_dim) per-hole logits."""
        return self.head(self.embed(x))


def _build_wrench_encoder() -> WrenchEncoder:
    return WrenchEncoder(
        samples_per_step=WRENCH_SAMPLES_PER_STEP, n_axes=N_WRENCH_AXES,
        embed_dim=WRENCH_EMBED_DIM, hidden_channels=WRENCH_HIDDEN_CHANNELS,
        kernel_size=WRENCH_KERNEL_SIZE, pool=WRENCH_POOL)


def _build_model(input_dim: int, out_dim: int, window: int = OBS_WINDOW_LEN,
                 wrench_start_idx: Optional[int] = None) -> VisionTCN:
    """``wrench_start_idx``: pass this (vision_dim + TWIST_DIM) to enable the
    F/T+pose wrench sub-encoder -- see load_ft_pose_block/module docstring.
    None (default) builds a vision(+pose)-only model with no wrench encoder."""
    tcn_cfg = _tcn_config_for_window(window, channels=TCN_CHANNELS)
    wrench_kwargs = {}
    if wrench_start_idx is not None:
        wrench_kwargs = dict(
            wrench_encoder=_build_wrench_encoder(), wrench_start_idx=wrench_start_idx,
            wrench_raw_dim=WRENCH_SAMPLES_PER_STEP * N_WRENCH_AXES, n_wrench_axes=N_WRENCH_AXES,
            wrench_samples_per_step=WRENCH_SAMPLES_PER_STEP)
    return VisionTCN(
        input_dim=input_dim, out_dim=out_dim, num_channels=tcn_cfg["num_channels"],
        kernel_size=tcn_cfg["kernel_size"], dilation_base=tcn_cfg["dilation_base"],
        dropout=TCN_DROPOUT, embed_dim=EMBED_DIM, **wrench_kwargs)


# --- Data: episodes -> sliding windows -----------------------------------------

def load_episodes(paths: list[Path], cameras: list[str], jitter_cameras: list[str],
                  encoder: FrozenImageEncoder, rois: dict, n_aug: int,
                  jitter_px: tuple[int, int], seed: int, use_pose: bool,
                  target, use_ft: bool = True) -> tuple[list[dict], list[str], Optional[int]]:
    """Per-episode (+ augmentation replica) feature sequences, aligned 1:1 with
    their RAW episode's per-hole labels (no timestamp-matching needed -- unlike
    the F/T clips, both the CNN features and holes_<episode>.npz are already
    indexed by the raw episode's own frame order). ``use_pose`` appends a pose
    block; ``use_ft`` (only matters when use_pose) selects load_ft_pose_block's
    twist+wrench+pose (True, default) vs load_pose_block's pose alone (False,
    no F/T at all -- see module docstring). Returns (episodes, hole_names,
    wrench_start_idx) -- the last is the vision-blocks total width +
    TWIST_DIM (where the raw wrench sub-window starts), or None if use_pose is
    False or use_ft is False (no wrench encoder needed either way); pass it
    straight to _build_model. Each episode dict has features (T, D), labels
    (T, K), group (date/episode, for LOEO)."""
    episodes: list[dict] = []
    hole_names = None
    vision_dim = None
    for p in paths:
        y, names = read_hole_labels(p)
        hole_names = _check_hole_names(p, names, hole_names)
        if use_pose:
            pose_block = load_ft_pose_block(p, target) if use_ft else load_pose_block(p, target)
        else:
            pose_block = None
        group = episode_group(p)
        replicas = load_blocks_augmented(p, cameras, jitter_cameras, encoder, rois,
                                         n_aug, jitter_px, seed)
        for r, blocks in enumerate(replicas):
            if vision_dim is None:
                vision_dim = sum(b.shape[1] for b in blocks)
            all_blocks = blocks + ([pose_block] if pose_block is not None else [])
            x = np.concatenate(all_blocks, axis=1).astype(np.float32)
            assert x.shape[0] == y.shape[0], (
                f"{p.name} replica {r}: features T={x.shape[0]} != labels T={y.shape[0]}")
            episodes.append({"path": p, "group": group, "replica": r, "features": x, "labels": y})
    wrench_start_idx = (vision_dim + TWIST_DIM) if (use_pose and use_ft) else None
    return episodes, hole_names, wrench_start_idx


def _windowed_examples(episodes: list[dict], window: int
                        ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Every tick of every episode -> one (window, feature_dim) example, its
    (K,) per-hole label taken at the window's last tick. Left-pads the start
    of each episode by repeating its first tick (same convention as
    contact_state_tcn.py's own _windowed_examples). Returns
    (windows (N, window, D), labels (N, K), group per example)."""
    all_windows, all_labels, all_groups = [], [], []
    for ep in episodes:
        feats, labels, group = ep["features"], ep["labels"], ep["group"]
        T = feats.shape[0]
        padded = np.concatenate([np.repeat(feats[:1], window - 1, axis=0), feats], axis=0)
        for t in range(T):
            all_windows.append(padded[t:t + window])
            all_labels.append(labels[t])
            all_groups.append(group)
    return (np.stack(all_windows).astype(np.float32), np.stack(all_labels).astype(np.float32),
            all_groups)


class _WindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        self.windows = torch.from_numpy(windows)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.windows[idx], self.labels[idx]


# --- Training loop ---------------------------------------------------------------

def _bce_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor,
              label_smoothing: float) -> torch.Tensor:
    if label_smoothing > 0:
        labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def _pos_weight(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """n_neg/n_pos per hole (shape (K,), broadcasting against (B, K) logits)."""
    n_pos = labels.sum(axis=0)
    n_neg = labels.shape[0] - n_pos
    return torch.tensor(np.where(n_pos > 0, n_neg / n_pos, 1.0),
                        dtype=torch.float32, device=device)


def train_vision_tcn(
    train_windows: np.ndarray, train_labels: np.ndarray,
    val_windows: np.ndarray, val_labels: np.ndarray,
    input_dim: int, out_dim: int,
    window: int = OBS_WINDOW_LEN,
    wrench_start_idx: Optional[int] = None,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    batch_size: int = DEFAULT_BATCH_SIZE,
    patience: Optional[int] = DEFAULT_PATIENCE,
    seed: Optional[int] = DEFAULT_SEED,
    device: torch.device = torch.device("cpu"),
) -> tuple[VisionTCN, dict]:
    """Ordinary minibatch training over i.i.d. windows -- see module docstring
    for why (small demo count). ``wrench_start_idx``: see _build_model."""
    if seed is not None:
        torch.manual_seed(seed)
    model = _build_model(input_dim, out_dim, window, wrench_start_idx=wrench_start_idx).to(device)

    train_loader = DataLoader(_WindowDataset(train_windows, train_labels),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_WindowDataset(val_windows, val_labels),
                            batch_size=batch_size, shuffle=False)
    pos_weight = _pos_weight(train_labels, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_state, best_val_loss, epochs_since_best = None, float("inf"), 0
    for _epoch in range(epochs):
        model.train()
        for windows, labels in train_loader:
            windows, labels = windows.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(windows)
            loss = _bce_loss(logits, labels, pos_weight, label_smoothing)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss, n_val = 0.0, 0
        with torch.no_grad():
            for windows, labels in val_loader:
                windows, labels = windows.to(device), labels.to(device)
                logits = model(windows)
                val_loss += _bce_loss(logits, labels, pos_weight, label_smoothing).item() * len(labels)
                n_val += len(labels)
        val_loss /= max(n_val, 1)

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


@torch.no_grad()
def predict_probs(model: VisionTCN, windows: np.ndarray, device: torch.device,
                  batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[i:i + batch_size]).to(device)
        probs.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(probs)


# --- Orchestration: grouped-LOEO check + final deployment model -------------

def run_grouped_loeo(paths: list[Path], cameras: list[str], jitter_cameras: list[str],
                     encoder: FrozenImageEncoder, rois: dict, n_aug: int,
                     jitter_px: tuple[int, int], seed: int, use_pose: bool, target,
                     output_dir: str | Path, n_folds: int, window: int = OBS_WINDOW_LEN,
                     **train_kwargs) -> dict:
    episodes, hole_names, wrench_start_idx = load_episodes(
        paths, cameras, jitter_cameras, encoder, rois, n_aug, jitter_px, seed, use_pose, target)
    K = len(hole_names)
    groups = sorted({ep["group"] for ep in episodes})
    if len(groups) < 2:
        raise ValueError("grouped LOEO requires at least two distinct demonstration groups")
    fold_of = make_folds(groups, n_folds, seed)
    print(f"Grouped CV: {len(episodes)} episode entries -> {len(groups)} demo group(s), "
          f"{max(fold_of.values()) + 1} fold(s), window={window}, holes={hole_names}")

    torch.manual_seed(seed)

    fold_metrics = []
    for k in sorted(set(fold_of.values())):
        train_eps = [ep for ep in episodes if fold_of[ep["group"]] != k]
        val_eps = [ep for ep in episodes if fold_of[ep["group"]] == k]

        scaler = fit_scaler([ep["features"] for ep in train_eps], clip_value=SCALER_CLIP_VALUE)
        train_scaled = [{**ep, "features": scaler.transform(ep["features"])} for ep in train_eps]
        val_scaled = [{**ep, "features": scaler.transform(ep["features"])} for ep in val_eps]

        train_windows, train_labels, _ = _windowed_examples(train_scaled, window=window)
        val_windows, val_labels, _ = _windowed_examples(val_scaled, window=window)
        input_dim = train_windows.shape[-1]

        model, _ = train_vision_tcn(train_windows, train_labels, val_windows, val_labels,
                                    input_dim=input_dim, out_dim=K, window=window,
                                    wrench_start_idx=wrench_start_idx,
                                    seed=None, **train_kwargs)
        probs = predict_probs(model, val_windows, device=torch.device("cpu"))

        per_hole_auroc = [roc_auc(val_labels[:, j], probs[:, j]) for j in range(K)]
        per_hole_f1 = [best_f1(val_labels[:, j], probs[:, j])[0] for j in range(K)]
        m = {"fold": k, "n_episodes": len({ep["path"] for ep in val_eps}),
            "n_entries": len(val_eps), "n_ticks": len(val_labels),
            "auroc": dict(zip(hole_names, per_hole_auroc)), "f1": dict(zip(hole_names, per_hole_f1))}
        auroc_str = " ".join(f"auroc[{n}]={a:.3f}" for n, a in zip(hole_names, per_hole_auroc))
        print(f"  fold {k}: episodes={m['n_episodes']} ticks={m['n_ticks']} {auroc_str}")
        fold_metrics.append(m)

    aggregated = {
        "mean_auroc": {n: float(np.mean([m["auroc"][n] for m in fold_metrics])) for n in hole_names},
        "hole_names": hole_names, "folds": fold_metrics,
    }
    run_dir = Path(output_dir) / f"{EXPERIMENT_NAME}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(aggregated, indent=2))
    print(f"mean AUROC per hole: {aggregated['mean_auroc']}\nLOEO results written to "
          f"{run_dir / 'metrics.json'}")
    return aggregated


def train_final(paths: list[Path], cameras: list[str], jitter_cameras: list[str],
                encoder: FrozenImageEncoder, rois: dict, n_aug: int,
                jitter_px: tuple[int, int], seed: int, use_pose: bool, task: str | None,
                target, output_dir: str | Path, window: int = OBS_WINDOW_LEN,
                use_ft: bool = True, **train_kwargs) -> Path:
    """Train ONE VisionTCN on ALL episodes (no hold-out) for deployment. Writes
    model_final.pt + scaler.pkl + config.json -- the schema a `score`-style
    loader needs. Run `cv` separately for the honest generalization number.
    ``use_ft`` (only matters when use_pose): False drops twist+wrench --
    pose-only, no F/T at all (see load_episodes)."""
    episodes, hole_names, wrench_start_idx = load_episodes(
        paths, cameras, jitter_cameras, encoder, rois, n_aug, jitter_px, seed, use_pose, target,
        use_ft)
    K = len(hole_names)
    pose_suffix = "+F/T" if use_ft else " only (no F/T)"
    pose_note = f", with pose{pose_suffix}" if use_pose else ""
    print(f"Training FINAL VisionTCN on {len(episodes)} episode entries "
          f"({len({ep['path'] for ep in episodes})} raw episodes), window={window}, "
          f"holes={hole_names}{pose_note}")

    scaler = fit_scaler([ep["features"] for ep in episodes], clip_value=SCALER_CLIP_VALUE)
    scaled = [{**ep, "features": scaler.transform(ep["features"])} for ep in episodes]
    windows, labels, _ = _windowed_examples(scaled, window=window)
    input_dim = windows.shape[-1]

    model, _ = train_vision_tcn(windows, labels, windows, labels, input_dim=input_dim,
                                out_dim=K, window=window, wrench_start_idx=wrench_start_idx,
                                seed=seed, **train_kwargs)

    run_dir = Path(output_dir) / f"{EXPERIMENT_NAME}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "input_dim": input_dim,
               "output_dim": K, "hole_names": hole_names, "window": window,
               "wrench_start_idx": wrench_start_idx},
              run_dir / "model_final.pt")
    scaler.save(run_dir / "scaler.pkl")
    config = {
        "cameras": cameras, "rois": {k: list(v) for k, v in rois.items()},
        "jitter_cameras": list(jitter_cameras), "n_aug": n_aug, "jitter_px": list(jitter_px),
        "encoder": encoder.name, "size": list(encoder.size), "hole_names": hole_names,
        "window": window, "use_pose": use_pose, "use_ft": use_ft,
    }
    if use_pose:
        config.update(task=task, ft_pose_dim=(FT_POSE_DIM if use_ft else POSE_DIM),
                      wrench_start_idx=wrench_start_idx,
                      demonstrated_chassis_t_eef_target=[float(v) for v in target])
    config["provenance"] = {
        "num_episodes": len({ep["path"] for ep in episodes}),
        "episodes": sorted({str(ep["path"].name) for ep in episodes}),
        "n_entries": len(episodes), "n_ticks": int(len(labels)),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved deployment artifacts in {run_dir}: model_final.pt, scaler.pkl, config.json")
    return run_dir


class VisionTCNPredictor:
    """Loads a train-final run_dir and batch-scores raw episodes -- mirrors
    image_head.py's ImageSuccessPredictor/cmd_score, batch-encoded over the
    whole episode (not a one-frame-at-a-time path)."""

    def __init__(self, run_dir: str | Path, device: str = "cpu"):
        run_dir = Path(run_dir)
        self.config = json.loads((run_dir / "config.json").read_text())
        self.device = torch.device(device)
        self.encoder = FrozenImageEncoder(self.config["encoder"], tuple(self.config["size"]), device)
        self.rois = {k: tuple(v) for k, v in self.config["rois"].items()}
        self.cameras = self.config["cameras"]
        self.hole_names = self.config["hole_names"]
        self.window = self.config["window"]
        self.use_pose = self.config.get("use_pose", False)
        self.use_ft = self.config.get("use_ft", True)
        self.demonstrated_chassis_t_eef_target = self.config.get("demonstrated_chassis_t_eef_target")
        self.wrench_start_idx = self.config.get("wrench_start_idx")

        checkpoint = torch.load(run_dir / "model_final.pt", map_location=self.device,
                                weights_only=False)
        self.model = _build_model(checkpoint["input_dim"], checkpoint["output_dim"], self.window,
                                  wrench_start_idx=self.wrench_start_idx)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()
        self.scaler = FeatureScaler.load(run_dir / "scaler.pkl")

    def score_episode(self, path: Path) -> np.ndarray:
        """(T, K) per-hole P(placed) for one RAW episode, batch-encoded."""
        from src.ptr.rewards.place.image_features import extract_clip_features

        blocks = [extract_clip_features(path, cam, self.encoder, self.rois.get(cam))
                 for cam in self.cameras]
        if self.use_pose:
            pose_fn = load_ft_pose_block if self.use_ft else load_pose_block
            blocks.append(pose_fn(path, self.demonstrated_chassis_t_eef_target))
        x = np.concatenate(blocks, axis=1).astype(np.float32)
        z = self.scaler.transform(x).astype(np.float32)
        ep = [{"features": z, "labels": np.zeros((z.shape[0], len(self.hole_names)), np.float32),
              "group": "score"}]
        windows, _, _ = _windowed_examples(ep, window=self.window)
        return predict_probs(self.model, windows, self.device)


def cmd_score(args) -> None:
    predictor = VisionTCNPredictor(args.run_dir, device=args.device)
    run_tag = Path(args.run_dir).name   # disambiguates scores across runs/configs -- never drop this
    paths = discover(args.clips)
    out_dir = Path(args.output_dir) if args.output_dir else None
    for p in paths:
        timestamp_arr = np.load(p, allow_pickle=True)["timestamp"]
        probs = predictor.score_episode(p)
        dest = (out_dir or p.parent) / f"vision_tcn_{run_tag}_scores_{p.stem}.npz"
        np.savez(dest, score=probs, hole_names=np.array(predictor.hole_names), timestamp=timestamp_arr)
        mean_str = " ".join(f"{n}={m:.3f}" for n, m in zip(predictor.hole_names, probs.mean(axis=0)))
        print(f"{p.name}: scored {len(probs)} frames -> {dest}  mean P: {mean_str}")


# --- CLI -------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cv", "train-final", "score"])
    ap.add_argument("--clips", nargs="+", required=True,
                    help="glob(s) of RAW episode npz files -- must have a holes_<episode>.npz "
                         "sidecar next to each one (see image_head.py's module docstring)")
    ap.add_argument("--cameras", nargs="+", default=["rgb"])
    ap.add_argument("--encoder", default="resnet18", choices=["resnet18", "resnet50", "dinov2_small", "dinov2_base"])
    ap.add_argument("--size", nargs=2, type=int, default=list(DEFAULT_SIZE), metavar=("H", "W"))
    ap.add_argument("--roi", nargs="*", default=[], help="camera=x0,y0,x1,y1 in source pixels")
    ap.add_argument("--jitter-cameras", nargs="*", default=[])
    ap.add_argument("--n-aug", type=int, default=1)
    ap.add_argument("--jitter-px", type=int, nargs=2, default=(0, 0), metavar=("DX", "DY"))
    ap.add_argument("--use-pose", action="store_true",
                    help="Also feed a pose block appended after the camera blocks. Needs --task.")
    ap.add_argument("--use-ft", action=argparse.BooleanOptionalAction, default=True,
                    help="Only with --use-pose: twist+wrench+pose (True, default, "
                         "load_ft_pose_block) vs --no-use-ft for pose alone (load_pose_block, "
                         "no F/T at all).")
    ap.add_argument("--task", choices=sorted(_TASK_CONFIGS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-folds", type=int, default=10, help="grouped K-fold; <=0 = leave-one-episode-out")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--window", type=int, default=OBS_WINDOW_LEN,
                    help="Fixed horizon: number of consecutive ticks the TCN sees.")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--run-dir", default=None, help="`score` only: a train-final run dir")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    if args.use_pose and not args.task:
        raise SystemExit("--use-pose requires --task")
    if args.cmd == "score":
        if not args.run_dir:
            raise SystemExit("--run-dir is required for the `score` subcommand")
        cmd_score(args)
        return

    enc = FrozenImageEncoder(args.encoder, tuple(args.size), args.device)
    rois = parse_rois(args.roi)
    paths = discover(args.clips)
    jitter_px = tuple(args.jitter_px)
    target = _demonstrated_target(args.task) if args.use_pose else None
    train_kwargs = dict(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                        device=torch.device(args.device))

    if args.cmd == "train-final":
        train_final(paths, args.cameras, args.jitter_cameras, enc, rois, args.n_aug, jitter_px,
                   args.seed, args.use_pose, args.task, target, args.output_dir,
                   window=args.window, use_ft=args.use_ft, **train_kwargs)
    else:
        run_grouped_loeo(paths, args.cameras, args.jitter_cameras, enc, rois, args.n_aug, jitter_px,
                        args.seed, args.use_pose, target, args.output_dir, args.n_folds,
                        window=args.window, **train_kwargs)


if __name__ == "__main__":
    main()
