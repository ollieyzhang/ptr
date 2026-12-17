#!/usr/bin/env python3
"""Fixed-horizon TCN contact-state encoder for the place task.

Unlike insertion_gru.py's StatefulGRU (unbounded episode memory, used as the
deployed success/reward classifier -- keep using that for reward), this model
has a FIXED receptive field over OBS_WINDOW_LEN consecutive ticks of [measured
TCP twist, RAW wrench window] and outputs a single low-dimensional "contact
state" embedding for the CURRENT tick. That fixed-horizon shape is what makes
it reusable as an RL policy/critic input (see envs/mmt_online_rl_place_small_env.py
and training/mmt_online_rl.py's encoder_cls plumbing): no per-episode hidden
state to carry through the online-RL replay buffer, same sliding-window
convention (left-pad by repeating the first tick) already used by
PlaceSmallEnv.assemble_state.

Architecture, ported/downsized from libs/insertion_detection/models/tcn.py
(Bai et al. 2018 causal dilated TCN) + models/wrench_encoder.py:
    per tick:  (40, 6) wrench --[WrenchEncoder]--> wrench_embed
               concat [twist(6), wrench_embed] --> per-tick vector
    across OBS_WINDOW_LEN ticks: --[causal TemporalBlock stack]--> pooled
               --[Linear]--> embed_dim contact-state embedding
    (pretraining only) --[small MLP head]--> success logit

Deliberately RAW wrench (no causal high-pass): unlike the success classifier,
which wants to be invariant to the steady contact-force level, a
control-oriented state feature plausibly needs the absolute force level
itself (e.g. "already pressing at 25N, ease off" vs "at 3N, safe to push").
See causal_highpass_wrench's docstring in classifier_common.py.

Sliding-window (not full-episode BPTT) training: every tick of every episode
becomes one training example, its window built the same way
PlaceSmallEnv.assemble_state pads the start of an episode -- this gives far more
i.i.d. training examples than the GRU's one-sequence-per-episode scheme,
which matters given the limited number of labeled demo episodes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.data import DataLoader, Dataset

from src.ptr.rewards.place.classifier_common import (
    ChannelLayerNorm, WrenchEncoder, average_precision, best_f1, f1_at,
    fit_scaler, load_all_episodes, roc_auc, timestamp,
)

# --- Converged-recipe-style hyperparameters (mirrors insertion_gru.py's own
#     module-level constants; this is the analogous "one supported recipe"
#     for the TCN, not a sweep harness) --------------------------------------
WRENCH_SAMPLES_PER_STEP = 40
N_WRENCH_AXES = 6
TWIST_DIM = 6

# Inner per-tick wrench sub-embedding -- same conv shape family as the GRU's
# converged WrenchEncoder (insertion_gru.py's WRENCH_HIDDEN_CHANNELS/
# WRENCH_KERNEL_SIZE/WRENCH_POOL), but a smaller output: this feeds a further
# temporal-mixing stage (the outer TCN below), unlike the GRU where it's the
# GRU's entire per-step input.
WRENCH_HIDDEN_CHANNELS = [16, 32, 16]
WRENCH_KERNEL_SIZE = 5
WRENCH_POOL = "last"
WRENCH_EMBED_DIM = 16

# Outer causal TCN across OBS_WINDOW_LEN ticks. The block/dilation config is
# picked per window length by _tcn_config_for_window (below) so the
# receptive field always covers the whole window -- every training/inference
# window is already hard-cut to a fixed length, so a receptive field bigger
# than that just sees left-padding it never needs; the sizing only has to
# reach "covers the window", not hit it exactly. OBS_WINDOW_LEN is the
# module's own default (used by the CLI and by callers that don't sweep it).
OBS_WINDOW_LEN = 5
# Twist the encoder trains on: finite difference of consecutive chassis_T_tcp poses --
# what the live env feeds it (MmtOnlineRlEnv._finite_diff_twist), unlike the logged
# arm_action_without_compliance_tcp field, which leads the real motion by 1-2 ticks.
TWIST_SOURCE = "pose_diff"
TCN_KERNEL_SIZE = 3
TCN_DILATION_BASE = 2
TCN_DROPOUT = 0.2


def _tcn_receptive_field(num_blocks: int, kernel_size: int = TCN_KERNEL_SIZE,
                          dilation_base: int = TCN_DILATION_BASE) -> int:
    """1 + sum over blocks of 2*(kernel_size-1)*dilation_base**i -- each
    TemporalBlock has 2 causal conv layers. Matches
    libs/insertion_detection/models/tcn.py::TCN._compute_receptive_field."""
    return 1 + sum(2 * (kernel_size - 1) * dilation_base ** i for i in range(num_blocks))


def _tcn_config_for_window(window: int, channels: int = 32) -> dict:
    """Minimal-depth TemporalBlock stack whose receptive field covers
    ``window`` ticks, at TCN_KERNEL_SIZE/TCN_DILATION_BASE. Adding blocks
    doubles the per-block dilation (1, 2, 4, ...), so receptive field grows
    fast -- typically 1-3 blocks covers the horizons worth comparing here."""
    num_blocks = 1
    while _tcn_receptive_field(num_blocks) < window:
        num_blocks += 1
    return {
        "num_channels": [channels] * num_blocks,
        "kernel_size": TCN_KERNEL_SIZE,
        "dilation_base": TCN_DILATION_BASE,
        "receptive_field": _tcn_receptive_field(num_blocks),
    }

# Final contact-state embedding -- this is what gets reused as the RL state
# feature (see this module's docstring); deliberately kept small.
CONTACT_EMBED_DIM = 30

DEFAULT_EPOCHS = 80
DEFAULT_LR = 2.0e-3
DEFAULT_WEIGHT_DECAY = 4.0e-4
DEFAULT_GRAD_CLIP = 2.0
DEFAULT_LABEL_SMOOTHING = 0.01
DEFAULT_PATIENCE = 15
DEFAULT_BATCH_SIZE = 128
DEFAULT_SEED = 42
SCALER_CLIP_VALUE = 10.0
EXPERIMENT_NAME = "contact_state_tcn"


# --- Model --------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """Left-padded (causal) dilated 1-D conv: output at time t depends only on
    inputs at times <= t. Ported from libs/insertion_detection/models/tcn.py."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int = 1, use_weight_norm: bool = True):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=0,
                               dilation=dilation)
        if use_weight_norm:
            self.conv = weight_norm(self.conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, channels, time) -> (batch, channels, time)."""
        return self.conv(F.pad(x, (self.padding, 0)))


class TemporalBlock(nn.Module):
    """Two causal convs + residual connection. Ported from
    libs/insertion_detection/models/tcn.py, with the reference's BatchNorm1d
    swapped for ChannelLayerNorm -- see that class's docstring for why
    anything headed into RL fine-tuning should avoid BatchNorm."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, dropout: float = 0.2, use_weight_norm: bool = True):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation, use_weight_norm)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation, use_weight_norm)
        self.norm1 = ChannelLayerNorm(out_channels)
        self.norm2 = ChannelLayerNorm(out_channels)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        if in_channels != out_channels:
            residual = nn.Conv1d(in_channels, out_channels, 1)
            self.residual = weight_norm(residual) if use_weight_norm else residual
        else:
            self.residual = nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout1(self.relu(self.norm1(self.conv1(x))))
        out = self.dropout2(self.relu(self.norm2(self.conv2(out))))
        return self.relu(out + self.residual(x))


class ContactStateTCN(nn.Module):
    """Fixed-horizon [twist, wrench] -> low-dim contact-state embedding, with
    a small classification head on top of the embedding for pretraining (see
    module docstring). The classification head sits ON the embedding (not on
    wider pre-embedding features) so the success signal actually shapes what
    gets reused as the RL state feature, not just some larger internal layer.
    """

    def __init__(
        self,
        input_dim: int,
        wrench_encoder: WrenchEncoder,
        wrench_start_idx: int,
        wrench_raw_dim: int,
        n_wrench_axes: int,
        wrench_samples_per_step: int,
        num_channels: list[int],
        kernel_size: int,
        dilation_base: int,
        dropout: float,
        embed_dim: int,
    ):
        super().__init__()
        self.wrench_encoder = wrench_encoder
        self.wrench_start_idx = wrench_start_idx
        self.wrench_raw_dim = wrench_raw_dim
        self.n_wrench_axes = n_wrench_axes
        self.wrench_samples_per_step = wrench_samples_per_step

        effective_dim = input_dim - wrench_raw_dim + wrench_encoder.output_dim
        self.input_proj = weight_norm(nn.Conv1d(effective_dim, num_channels[0], 1))
        self.blocks = nn.ModuleList()
        for i, out_channels in enumerate(num_channels):
            in_channels = num_channels[i - 1] if i > 0 else num_channels[0]
            self.blocks.append(TemporalBlock(
                in_channels, out_channels, kernel_size, dilation_base ** i, dropout))

        self.embed_proj = nn.Linear(num_channels[-1], embed_dim)
        self.classifier_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, 1))

    def _encode_wrench(self, x: torch.Tensor) -> torch.Tensor:
        ws, wd = self.wrench_start_idx, self.wrench_raw_dim
        pre = x[..., :ws]
        wflat = x[..., ws:ws + wd]
        post = x[..., ws + wd:]
        w3d = wflat.reshape(*wflat.shape[:-1], self.wrench_samples_per_step, self.n_wrench_axes)
        wenc = self.wrench_encoder(w3d)
        return torch.cat([pre, wenc, post], dim=-1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, OBS_WINDOW_LEN, input_dim) -> (B, embed_dim) contact-state
        embedding at the window's LAST (current) tick."""
        x = self._encode_wrench(x)
        x = x.transpose(1, 2)          # (B, effective_dim, T)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = x[:, :, -1]                # causal: last tick only
        return self.embed_proj(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B,) success logits -- pretraining objective only."""
        return self.classifier_head(self.embed(x)).squeeze(-1)


def _build_model(input_dim: int, window: int = OBS_WINDOW_LEN,
                 embed_dim: int = CONTACT_EMBED_DIM) -> ContactStateTCN:
    wrench_encoder = WrenchEncoder(
        samples_per_step=WRENCH_SAMPLES_PER_STEP, n_axes=N_WRENCH_AXES,
        embed_dim=WRENCH_EMBED_DIM, hidden_channels=WRENCH_HIDDEN_CHANNELS,
        kernel_size=WRENCH_KERNEL_SIZE, pool=WRENCH_POOL, norm="layer")
    tcn_cfg = _tcn_config_for_window(window)
    return ContactStateTCN(
        input_dim=input_dim, wrench_encoder=wrench_encoder,
        wrench_start_idx=TWIST_DIM, wrench_raw_dim=WRENCH_SAMPLES_PER_STEP * N_WRENCH_AXES,
        n_wrench_axes=N_WRENCH_AXES, wrench_samples_per_step=WRENCH_SAMPLES_PER_STEP,
        num_channels=tcn_cfg["num_channels"], kernel_size=tcn_cfg["kernel_size"],
        dilation_base=tcn_cfg["dilation_base"], dropout=TCN_DROPOUT, embed_dim=embed_dim)


def _converged_config(window: int = OBS_WINDOW_LEN, embed_dim: int = CONTACT_EMBED_DIM) -> dict:
    tcn_cfg = _tcn_config_for_window(window)
    return {
        "data": {
            "features": {"use_wrench": True, "wrench_highpass": False},
            "velocity_frame": "tcp",
            "wrench_samples_per_step": WRENCH_SAMPLES_PER_STEP,
            "obs_window_len": window,
        },
        "model": {
            "type": "contact_state_tcn",
            "tcn": {
                "num_channels": tcn_cfg["num_channels"], "kernel_size": tcn_cfg["kernel_size"],
                "dilation_base": tcn_cfg["dilation_base"], "dropout": TCN_DROPOUT,
                "receptive_field": tcn_cfg["receptive_field"], "embed_dim": embed_dim,
            },
            "wrench_encoder": {
                "embed_dim": WRENCH_EMBED_DIM, "hidden_channels": WRENCH_HIDDEN_CHANNELS,
                "kernel_size": WRENCH_KERNEL_SIZE, "pool": WRENCH_POOL,
            },
        },
        "experiment": {"name": EXPERIMENT_NAME, "seed": DEFAULT_SEED},
    }


# --- Sliding-window dataset ----------------------------------------------------

def _windowed_examples(episodes: list[dict], window: int = OBS_WINDOW_LEN
                        ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Every tick of every episode -> one (window, feature_dim) example, its
    label taken at the window's last tick. Left-pads the start of each episode
    by repeating its first tick -- the SAME convention
    PlaceSmallEnv.assemble_state uses for the live sliding window, so a model
    trained this way sees the same tick-0 behavior it will see online.
    Returns (windows (N, window, D), labels (N,), group per example)."""
    all_windows, all_labels, all_groups = [], [], []
    for ep in episodes:
        feats, labels, group = ep["features"], ep["labels"], ep["group"]
        T = feats.shape[0]
        padded = np.concatenate([np.repeat(feats[:1], window - 1, axis=0), feats], axis=0)
        for t in range(T):
            all_windows.append(padded[t:t + window])
            all_labels.append(labels[t])
            all_groups.append(group)
    return np.stack(all_windows).astype(np.float32), np.array(all_labels, np.float32), all_groups


class _WindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        self.windows = torch.from_numpy(windows)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.windows[idx], self.labels[idx]


# --- Training loop --------------------------------------------------------------

def _bce_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor,
              label_smoothing: float) -> torch.Tensor:
    if label_smoothing > 0:
        labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def train_contact_state_tcn(
    train_windows: np.ndarray, train_labels: np.ndarray,
    val_windows: np.ndarray, val_labels: np.ndarray,
    input_dim: int,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    batch_size: int = DEFAULT_BATCH_SIZE,
    patience: Optional[int] = DEFAULT_PATIENCE,
    seed: Optional[int] = DEFAULT_SEED,
    device: torch.device = torch.device("cpu"),
    embed_dim: int = CONTACT_EMBED_DIM,
) -> tuple[ContactStateTCN, dict]:
    """Ordinary minibatch training over i.i.d. windows (not per-episode BPTT --
    see module docstring for why the fixed horizon makes this possible). The
    TCN's receptive field is sized from train_windows' own window length
    (axis 1), so it always covers whatever horizon the caller windowed to."""
    if seed is not None:
        torch.manual_seed(seed)
    model = _build_model(input_dim, window=train_windows.shape[1], embed_dim=embed_dim).to(device)

    train_loader = DataLoader(_WindowDataset(train_windows, train_labels),
                               batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_WindowDataset(val_windows, val_labels),
                             batch_size=batch_size, shuffle=False)

    n_pos = float(train_labels.sum())
    n_neg = float(len(train_labels) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos if n_pos > 0 else 1.0], device=device)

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
def _predict_probs(model: ContactStateTCN, windows: np.ndarray, device: torch.device,
                    batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[i:i + batch_size]).to(device)
        probs.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(probs)


def _gru_pseudo_labels(gru_checkpoint_path: str | Path, twist: np.ndarray,
                        wrench_flat: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Binary pseudo-labels for an UNLABELED clip, from the already-deployed
    StatefulGRU success classifier's own smoothed probability -- NOT ground
    truth, just a stand-in for folders (like 2026-08-21-RewardTest) that were
    never hand-labeled. Only use this on data whose GRU predictions have been
    manually spot-checked as trustworthy first.

    twist: (T, 6) raw TCP twist. wrench_flat: (T, 240) RAW (un-highpassed)
    per-tick wrench window -- InsertionGruPredictor.update applies its own
    causal high-pass internally, so this must be the same raw wrench
    load_all_episodes' default (identity transform) already returns."""
    from src.ptr.rewards.place.insertion_gru import InsertionGruPredictor

    predictor = InsertionGruPredictor(gru_checkpoint_path)
    predictor.reset()
    T = twist.shape[0]
    probs = np.empty(T, np.float32)
    for t in range(T):
        wrench_t = wrench_flat[t].reshape(WRENCH_SAMPLES_PER_STEP, N_WRENCH_AXES)
        probs[t] = predictor.update(twist[t], wrench_t)
    return (probs >= threshold).astype(np.float32)


def evaluate_holdout(model: ContactStateTCN, scaler: "FeatureScaler", data_dir: str | Path,
                      seg_glob: str = "*_clean_contact.npz",
                      gru_pseudo_label_checkpoint: str | Path | None = None,
                      window: int = OBS_WINDOW_LEN) -> dict:
    """Evaluate a trained model against a held-out folder. ``window`` MUST
    match the window length ``model`` was trained with. If
    ``gru_pseudo_label_checkpoint`` is given, the folder's own (untrustworthy/
    absent) ``success`` field is IGNORED and replaced with pseudo-labels from
    the deployed GRU classifier (see :func:`_gru_pseudo_labels`) -- in that
    case the returned metrics measure agreement with the GRU's predictions,
    not ground-truth accuracy; the caller is responsible for making that
    distinction clear when reporting the numbers."""
    episodes = load_all_episodes(Path(data_dir), seg_glob, twist_source=TWIST_SOURCE)   # raw wrench (identity transform)
    if gru_pseudo_label_checkpoint is not None:
        for ep in episodes:
            twist = ep["features"][:, :TWIST_DIM]
            wrench_flat = ep["features"][:, TWIST_DIM:]
            ep["labels"] = _gru_pseudo_labels(gru_pseudo_label_checkpoint, twist, wrench_flat)
    for ep in episodes:
        ep["features"] = scaler.transform(ep["features"])
    windows, labels, _ = _windowed_examples(episodes, window=window)
    probs = _predict_probs(model, windows, device=torch.device("cpu"))
    best_f1_score, best_threshold = best_f1(labels, probs)
    return {
        "roc_auc": roc_auc(labels, probs), "pr_auc": average_precision(labels, probs),
        "f1": best_f1_score, "threshold": best_threshold, "fixed_f1": f1_at(labels, probs),
        "n_clips": len(episodes), "n_pos": int(labels.sum()), "n_ticks": len(labels),
        "label_source": "gru_pseudo_label" if gru_pseudo_label_checkpoint is not None else "npz_success_field",
    }


# --- Orchestration: grouped-LOEO check + final deployment model -------------

def run_grouped_loeo(data_dir: str | Path, output_dir: str | Path,
                      seg_glob: str = "*_clean_contact.npz",
                      window: int = OBS_WINDOW_LEN, **train_kwargs) -> dict:
    """Grouped Leave-One-Episode-Out CV, mirroring insertion_gru.py's own --
    the only honest generalization estimate at this data volume. Windows are
    always grouped by their SOURCE episode when splitting folds (no leakage
    of a window into both train and val), even though within a fold they're
    trained as i.i.d. examples."""
    episodes = load_all_episodes(Path(data_dir), seg_glob, twist_source=TWIST_SOURCE)   # raw wrench (identity transform)
    groups = sorted({ep["group"] for ep in episodes})
    if len(groups) < 2:
        raise ValueError("grouped LOEO requires at least two distinct demonstration groups")
    tcn_cfg = _tcn_config_for_window(window)
    print(f"Grouped LOEO: {len(episodes)} clip(s) -> {len(groups)} demo group(s), "
          f"window={window} (receptive_field={tcn_cfg['receptive_field']}, "
          f"num_channels={tcn_cfg['num_channels']})")

    run_seed = train_kwargs.pop("seed", DEFAULT_SEED)
    torch.manual_seed(run_seed)

    fold_metrics = []
    for held_out in groups:
        train_eps = [ep for ep in episodes if ep["group"] != held_out]
        val_eps = [ep for ep in episodes if ep["group"] == held_out]

        # Build NEW dicts with scaled features rather than mutating ep["features"]
        # in place -- train_eps/val_eps are views into the SAME episode dicts
        # reused every fold, so an in-place overwrite here would let fold N's
        # scaler contaminate fold N+1's "raw" training data.
        scaler = fit_scaler([ep["features"] for ep in train_eps], clip_value=SCALER_CLIP_VALUE)
        train_scaled = [{**ep, "features": scaler.transform(ep["features"])} for ep in train_eps]
        val_scaled = [{**ep, "features": scaler.transform(ep["features"])} for ep in val_eps]

        train_windows, train_labels, _ = _windowed_examples(train_scaled, window=window)
        val_windows, val_labels, _ = _windowed_examples(val_scaled, window=window)
        input_dim = train_windows.shape[-1]

        model, _ = train_contact_state_tcn(
            train_windows, train_labels, val_windows, val_labels,
            input_dim=input_dim, seed=None, **train_kwargs)

        probs = _predict_probs(model, val_windows, device=torch.device("cpu"))
        best_f1_score, best_threshold = best_f1(val_labels, probs)
        m = {
            "held_out": held_out,
            "roc_auc": roc_auc(val_labels, probs),
            "pr_auc": average_precision(val_labels, probs),
            "f1": best_f1_score,
            "threshold": best_threshold,
            "fixed_f1": f1_at(val_labels, probs),
        }
        print(f"  [{held_out}] ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  F1={m['f1']:.4f}")
        fold_metrics.append(m)

    aggregated = {
        "test": {
            f"{key}_{stat}": float(fn([m[key] for m in fold_metrics]))
            for key in ("roc_auc", "pr_auc", "f1", "fixed_f1")
            for stat, fn in (("mean", np.mean), ("std", np.std))
        },
        "folds": fold_metrics,
    }
    run_dir = Path(output_dir) / f"{EXPERIMENT_NAME}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(aggregated, indent=2))
    print(f"\nLOEO results written to {run_dir / 'metrics.json'}")
    return aggregated


def train_final(data_dir: str | Path, output_dir: str | Path,
                 seg_glob: str = "*_clean_contact.npz",
                 holdout_data_dir: str | Path | None = None,
                 holdout_seg_glob: str = "*_clean_contact.npz",
                 holdout_gru_pseudo_label_checkpoint: str | Path | None = None,
                 window: int = OBS_WINDOW_LEN,
                 embed_dim: int = CONTACT_EMBED_DIM,
                 **train_kwargs) -> Path:
    """Train ONE ContactStateTCN on ALL episodes in data_dir (no hold-out) for
    deployment/RL-warm-start use. If holdout_data_dir is given, also reports
    its metrics as a genuinely-unseen generalization check -- separate from,
    and stronger than, grouped-LOEO-within-the-training-set. Pass
    ``holdout_gru_pseudo_label_checkpoint`` when that folder has no real
    ``success`` annotations (e.g. 2026-08-21-RewardTest/dataset) -- the
    reported numbers then measure agreement with the deployed GRU
    classifier's predictions, not ground-truth accuracy; see
    :func:`evaluate_holdout`."""
    episodes = load_all_episodes(Path(data_dir), seg_glob, twist_source=TWIST_SOURCE)
    print(f"Training FINAL model on all {len(episodes)} episode(s) (no hold-out)")

    scaler = fit_scaler([ep["features"] for ep in episodes], clip_value=SCALER_CLIP_VALUE)
    for ep in episodes:
        ep["features"] = scaler.transform(ep["features"])
    windows, labels, _ = _windowed_examples(episodes, window=window)
    input_dim = windows.shape[-1]

    # No hold-out from data_dir itself: monitor on the training set, same as
    # insertion_gru.py's train_final. holdout_data_dir (if given) is the
    # honest check.
    model, _ = train_contact_state_tcn(
        windows, labels, windows, labels, input_dim=input_dim, embed_dim=embed_dim, **train_kwargs)

    run_dir = Path(output_dir) / f"{EXPERIMENT_NAME}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "input_dim": input_dim},
               run_dir / "model_final.pt")
    scaler.save(run_dir / "scaler.pkl")
    config = _converged_config(window=window, embed_dim=embed_dim)
    for arg_name, config_name in (
        ("epochs", "epochs"), ("lr", "learning_rate"),
        ("weight_decay", "weight_decay"), ("grad_clip", "grad_clip"),
        ("label_smoothing", "label_smoothing"), ("batch_size", "batch_size"),
    ):
        if arg_name in train_kwargs:
            config.setdefault("training", {})[config_name] = train_kwargs[arg_name]
    if "seed" in train_kwargs:
        config["experiment"]["seed"] = train_kwargs["seed"]
    config.setdefault("data", {})["twist_source"] = TWIST_SOURCE
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved deployment artifacts in {run_dir}: model_final.pt, scaler.pkl, config.json")

    if holdout_data_dir is not None:
        m = evaluate_holdout(
            model, scaler, holdout_data_dir, seg_glob=holdout_seg_glob,
            gru_pseudo_label_checkpoint=holdout_gru_pseudo_label_checkpoint, window=window)
        label_note = (" -- vs. GRU PSEUDO-LABELS, not ground truth"
                       if m["label_source"] == "gru_pseudo_label" else "")
        print(
            f"\nHeld-out ({holdout_data_dir}, {m['n_clips']} clip(s), "
            f"{m['n_pos']}/{m['n_ticks']} positive ticks){label_note}: "
            f"ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
            f"F1={m['f1']:.4f} (threshold={m['threshold']:.3f})  "
            f"fixed_f1@0.5={m['fixed_f1']:.4f}")

    return run_dir


# --- CLI ------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the place-task fixed-horizon ContactStateTCN -- an "
                     "RL-state-oriented sibling of insertion_gru.py's StatefulGRU "
                     "success classifier (which stays the deployed reward model).")
    parser.add_argument("--data_dir", "-d", required=True,
                         help="Directory of *_clean_contact.npz clips.")
    parser.add_argument("--output_dir", "-o", required=True)
    parser.add_argument("--train-final", action="store_true",
                         help="Train ONE deployment/RL-warm-start model on ALL episodes. "
                              "Default: grouped-LOEO check.")
    parser.add_argument("--holdout_data_dir",
                         help="Only with --train-final: a separate, never-trained-on "
                              "directory to report generalization metrics against.")
    parser.add_argument("--holdout_gru_pseudo_label_checkpoint",
                         help="Only with --holdout_data_dir: path to a deployed GRU "
                              "model_final.pt to generate pseudo-labels from, for a holdout "
                              "folder with no real success annotations (e.g. "
                              "2026-08-21-RewardTest/dataset) -- reported metrics then measure "
                              "agreement with the GRU, not ground-truth accuracy.")
    parser.add_argument("--seg-glob", default="*_clean_contact.npz")
    parser.add_argument("--holdout-seg-glob", default="*_clean_contact.npz")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--embed-dim", type=int, default=CONTACT_EMBED_DIM,
                         help="Size of the contact-state embedding (the RL policy's contact input). "
                              "The Flax encoder in the place env must be built with the same value.")
    parser.add_argument("--window", type=int, default=OBS_WINDOW_LEN,
                         help="Horizon: number of consecutive ticks the TCN sees "
                              "(its receptive field is sized to cover it).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_kwargs = dict(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                        seed=args.seed, window=args.window, embed_dim=args.embed_dim)
    if args.train_final:
        train_final(args.data_dir, args.output_dir, seg_glob=args.seg_glob,
                     holdout_data_dir=args.holdout_data_dir,
                     holdout_seg_glob=args.holdout_seg_glob,
                     holdout_gru_pseudo_label_checkpoint=args.holdout_gru_pseudo_label_checkpoint,
                     **train_kwargs)
    else:
        run_grouped_loeo(args.data_dir, args.output_dir, seg_glob=args.seg_glob, **train_kwargs)


if __name__ == "__main__":
    main()
