#!/usr/bin/env python3
"""Shared data-loading, scaling, and evaluation utilities for the place-task
contact-state models -- StatefulGRU (insertion_gru.py), the fixed-horizon TCN
(contact_state_tcn.py), and any future architecture -- so a new model type
doesn't need to re-implement episode discovery/grouping, feature scaling, or
metrics. Model-specific pieces (network modules, training loops, checkpoint
schemas) stay in each model's own file.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the CHANNEL dim of a conv feature map ``(N, C, L)`` --
    unlike ``nn.LayerNorm``, which normalizes over the trailing dim(s) it's
    given, so it needs the channels-last layout. Equivalent to transposing to
    ``(N, L, C)``, applying ``nn.LayerNorm(C)``, and transposing back.

    Used in place of BatchNorm1d wherever a model is headed for RL fine-tuning
    (see contact_state_tcn.py and this module's WrenchEncoder ``norm`` arg):
    BatchNorm's running statistics create two RL-specific problems ordinary
    supervised train-once-then-freeze deployment never hits -- (1) SAC's
    target network Polyak-averages ``params``, not BatchNorm's separately
    tracked running mean/var, so the target's statistics can silently go
    stale; (2) acting and learner training happen concurrently and
    indefinitely (no train-then-freeze boundary), so the running statistics
    are perpetually shifting under acting's feet. LayerNorm has no running
    statistics at all, so neither failure mode exists."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, C, L) -> (N, C, L), normalized over C per (n, l) position."""
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class WrenchEncoder(nn.Module):
    """Cross-axis 1-D conv encoder for one policy step's (samples_per_step, 6)
    high-rate wrench window -> a compact embedding. See
    libs/insertion_detection/models/wrench_encoder.py for the full derivation.
    Shared by StatefulGRU (insertion_gru.py) and the fixed-horizon TCN
    (contact_state_tcn.py) -- each instantiates its own (differently
    hyperparametrized, separately trained) copy; moving the class here only
    avoids duplicating the module definition, not weights. Module names
    (``conv``, ``proj``) must stay as-is when ``norm="batch"`` -- they match
    the trained GRU checkpoint's state_dict keys regardless of which file
    defines the class.

    ``norm``: "batch" (default, preserves the GRU classifier's exact existing
    behavior/checkpoint compatibility -- never change this default) or
    "layer" (:class:`ChannelLayerNorm` -- see its docstring for why anything
    headed into RL fine-tuning should use this instead)."""

    def __init__(
        self,
        samples_per_step: int,
        n_axes: int,
        embed_dim: int,
        hidden_channels: list[int],
        kernel_size: int,
        pool: str,
        norm: str = "batch",
    ):
        super().__init__()
        self.samples_per_step = samples_per_step
        self.n_axes = n_axes
        self.output_dim = embed_dim

        if norm not in ("batch", "layer"):
            raise ValueError(f"Unknown norm: {norm!r}")

        layers: list[nn.Module] = []
        in_ch = n_axes
        for out_ch in hidden_channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            layers.append(nn.BatchNorm1d(out_ch) if norm == "batch" else ChannelLayerNorm(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        if pool not in ("adaptive_avg", "last"):
            raise ValueError(f"Unknown pool mode: {pool!r}")
        self.pool_mode = pool
        self.pool = nn.AdaptiveAvgPool1d(1) if pool == "adaptive_avg" else None

        self.proj = nn.Linear(hidden_channels[-1], embed_dim)

    def forward(self, wrench: torch.Tensor) -> torch.Tensor:
        """wrench: (B, T, samples_per_step, n_axes) or (B, samples_per_step,
        n_axes) -- returns (B, T, embed_dim) or (B, embed_dim) to match."""
        squeeze_t = False
        if wrench.ndim == 3:
            wrench = wrench.unsqueeze(1)
            squeeze_t = True

        B, T, N, A = wrench.shape
        x = wrench.reshape(B * T, N, A).permute(0, 2, 1)  # (B*T, A, N)
        x = self.conv(x)
        x = x[:, :, -1:] if self.pool_mode == "last" else self.pool(x)
        x = x.squeeze(-1)
        x = self.proj(x)
        x = x.reshape(B, T, -1)
        return x.squeeze(1) if squeeze_t else x


class FeatureScaler:
    """Fitted zscore/minmax scaler used by both training and inference.

    Its pickle schema remains compatible with the historical scaler in
    ``libs/insertion_detection/preprocess/scalers.py``.
    """

    def __init__(self, method: str, clip_value: float | None, eps: float):
        self.method = method
        self.clip_value = clip_value
        self.eps = eps
        self.center = True
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None
        self.is_fitted_ = False

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        """Fit mean_/std_ (or min_/max_) on TRAINING data only -- see
        libs/insertion_detection/preprocess/scalers.py; ported verbatim
        (zscore/minmax only, no PerFeatureGroupScaler). X: (N, D) or (N, T, D)."""
        if self.method == "none":
            self.is_fitted_ = True
            return self
        if X.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got shape {X.shape}")
        X_flat = X.reshape(-1, X.shape[-1]) if X.ndim == 3 else X
        if self.method == "zscore":
            self.mean_ = np.mean(X_flat, axis=0)
            self.std_ = np.std(X_flat, axis=0)
            self.std_[self.std_ < self.eps] = 1.0
        elif self.method == "minmax":
            self.min_ = np.min(X_flat, axis=0)
            self.max_ = np.max(X_flat, axis=0)
            rng = self.max_ - self.min_
            rng[rng < self.eps] = 1.0
            self.max_ = self.min_ + rng
        else:
            raise ValueError(f"Unknown scaling method: {self.method!r}")
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Scaler must be fitted before transform")
        if self.method == "none":
            return X
        X_norm = X.copy().astype(np.float32)
        if self.method == "zscore":
            X_norm = (X_norm - self.mean_) / self.std_
        elif self.method == "minmax":
            X_norm = (X_norm - self.min_) / (self.max_ - self.min_)
        if self.clip_value is not None:
            X_norm = np.clip(X_norm, -self.clip_value, self.clip_value)
        return X_norm

    def save(self, filepath: Path) -> None:
        """Save in the exact schema :meth:`load` (and the original
        insertion_detection scaler) reads back."""
        import pickle

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({
                "method": self.method, "clip_value": self.clip_value, "eps": self.eps,
                "center": self.center,
                "mean_": self.mean_, "std_": self.std_, "min_": self.min_, "max_": self.max_,
                "is_fitted_": self.is_fitted_,
            }, f)

    @classmethod
    def load(cls, filepath: Path) -> "FeatureScaler":
        import pickle

        with open(filepath, "rb") as f:
            data = pickle.load(f)
        scaler = cls(method=data["method"], clip_value=data["clip_value"], eps=data["eps"])
        scaler.mean_ = data["mean_"]
        scaler.std_ = data["std_"]
        scaler.min_ = data["min_"]
        scaler.max_ = data["max_"]
        scaler.center = data.get("center", True)
        scaler.is_fitted_ = data.get("is_fitted_", True)
        return scaler


class CausalWrenchHighpass:
    """Streaming causal EMA high-pass: subtracts a slowly-varying per-axis
    baseline from the wrench so a model keys on the fast transient rather than
    the absolute, part-specific force level.

        baseline_t = alpha * x_t + (1 - alpha) * baseline_{t-1}
        highpass_t = x_t - baseline_t

    strictly causal, so this matches the offline (full-episode) transform
    (:func:`causal_highpass_wrench`) used at training time exactly. Use this
    when the downstream model should be invariant to the steady contact-force
    level (e.g. a success/outcome classifier); skip it (pass the identity
    transform to :func:`load_twist_wrench_episode`) when the model needs the
    absolute force level itself (e.g. a control-oriented state encoder).
    """

    def __init__(self, alpha: float):
        self.alpha = alpha
        self._baseline: np.ndarray | None = None

    def reset(self) -> None:
        self._baseline = None

    def step(self, wrench_step: np.ndarray) -> np.ndarray:
        """wrench_step: (N, 6) high-rate sub-window. Returns the same shape."""
        w = wrench_step.astype(np.float32)
        rep = w.mean(axis=0)  # (6,)
        if self._baseline is None:
            self._baseline = rep.copy()
        self._baseline = self.alpha * rep + (1.0 - self.alpha) * self._baseline
        return w - self._baseline


def causal_highpass_wrench(wrench: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Offline/batch counterpart of :class:`CausalWrenchHighpass`.step -- same
    causal per-step EMA, vectorized over a whole episode so training sees
    IDENTICAL features to streaming inference. wrench: (T, N, 6) or (T, 6)."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    w = wrench.astype(np.float32)
    if w.ndim not in (2, 3) or w.shape[0] == 0:
        raise ValueError(f"Expected non-empty (T,6) or (T,N,6), got {w.shape}")
    step_rep = w.mean(axis=1) if w.ndim == 3 else w   # (T, 6)
    baseline = np.empty_like(step_rep)
    b = step_rep[0].copy()
    for t in range(step_rep.shape[0]):
        b = alpha * step_rep[t] + (1.0 - alpha) * b
        baseline[t] = b
    return w - (baseline[:, None, :] if w.ndim == 3 else baseline)


# --- Episode discovery/grouping & loading ------------------------------------

_CLIP_TAG_RE = re.compile(r"_seg\d+")


def group_key(path: Path) -> str:
    """Base demo id for grouped-LOEO: a demo's segments/dates must never split
    across train/val. 'episode_003_seg01_clean_contact.npz' -> 'episode_003';
    date-prefixed clips (from staging multiple collection dates together, e.g.
    '2026-07-06_episode_003_seg01_clean_contact.npz') group per-date-per-episode.
    Mirrors libs/insertion_detection/data/dataset.py::_base_demo_id."""
    stem = _CLIP_TAG_RE.sub("", path.stem)
    return stem.replace("_clean", "").replace("_contact", "")


def discover_clips(data_dir: Path, seg_glob: str) -> list[Path]:
    paths = sorted(Path(data_dir).glob(seg_glob))
    if not paths:
        raise SystemExit(f"no '{seg_glob}' clips found in {data_dir}")
    return paths


def load_twist_wrench_episode(
    path: Path,
    *,
    wrench_transform: Callable[[np.ndarray], np.ndarray] = lambda w: w,
) -> dict:
    """Load one ``*_clean_contact.npz`` clip's measured TCP-frame twist +
    wrench window + per-timestep ``success`` label. ``wrench_transform`` is
    applied to the raw ``(T, samples_per_step, 6)`` wrench before flattening
    -- pass :func:`causal_highpass_wrench` for the GRU classifier's recipe
    (invariant to the steady contact-force level), or leave it as the
    identity (default) to keep the raw/absolute force level for a
    control-oriented encoder."""
    data = np.load(path, allow_pickle=True)
    twist = np.nan_to_num(data["arm_action_without_compliance_tcp"].astype(np.float32))
    wrench = np.nan_to_num(data["wrench_at_TCP"].astype(np.float32))
    labels = data["success"].astype(np.float32)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels.squeeze(axis=1)
    T = twist.shape[0]
    assert wrench.shape[0] == T and labels.shape[0] == T, (
        f"{path.name}: length mismatch twist={twist.shape} wrench={wrench.shape} "
        f"labels={labels.shape}")
    features = np.concatenate([twist, wrench_transform(wrench).reshape(T, -1)],
                               axis=1).astype(np.float32)
    return {"path": path, "group": group_key(path), "features": features, "labels": labels}


def load_all_episodes(data_dir: Path, seg_glob: str, **load_kwargs) -> list[dict]:
    return [load_twist_wrench_episode(p, **load_kwargs)
            for p in discover_clips(data_dir, seg_glob)]


def fit_scaler(feature_seqs: list[np.ndarray], method: str = "zscore",
                clip_value: float | None = 10.0, eps: float = 1e-8) -> "FeatureScaler":
    scaler = FeatureScaler(method=method, clip_value=clip_value, eps=eps)
    scaler.fit(np.concatenate(feature_seqs, axis=0))
    return scaler


def to_tensor_episodes(episodes: list[dict], scaler: "FeatureScaler"
                        ) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(torch.from_numpy(scaler.transform(ep["features"])), torch.from_numpy(ep["labels"]))
            for ep in episodes]


# --- Metrics (no sklearn -- scipy.stats.rankdata is the only extra dep) ------

def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney-U form of ROC-AUC (tie-aware via rankdata)."""
    y_true = np.asarray(y_true).astype(bool)
    n_pos, n_neg = int(y_true.sum()), int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_score)
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """PR-AUC (average precision), sklearn's step-function definition."""
    y_true = np.asarray(y_true).astype(np.float64)
    y_score = np.asarray(y_score)
    n_pos = y_true.sum()
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="stable")
    y_sorted = y_true[order]
    score_sorted = y_score[order]
    tp = np.cumsum(y_sorted)
    # Evaluate only after the final item at each distinct score. This makes
    # tied scores one threshold, matching sklearn and avoiding order-dependent
    # AP within a tie group.
    threshold_idxs = np.r_[np.where(np.diff(score_sorted))[0], len(score_sorted) - 1]
    precision = tp[threshold_idxs] / (threshold_idxs + 1)
    recall = tp[threshold_idxs] / n_pos
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def f1_at(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = y_score >= threshold
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    if tp == 0:
        return 0.0
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def best_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Best frame-level F1 and its threshold, matching the historical headline
    metric. This is test-set optimized (and therefore optimistic); ``fixed_f1``
    (``f1_at(..., 0.5)``) is also worth recording for the deployment threshold."""
    y_true = np.asarray(y_true).astype(bool)
    y_score = np.asarray(y_score)
    thresholds = np.unique(y_score)
    if thresholds.size == 0:
        return 0.0, 0.5
    scores = np.array([f1_at(y_true, y_score, threshold) for threshold in thresholds])
    best_idx = int(np.argmax(scores))
    return float(scores[best_idx]), float(thresholds[best_idx])


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
