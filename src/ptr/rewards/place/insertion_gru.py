#!/usr/bin/env python3
"""Self-contained StatefulGRU insertion-detection inference -- no dependency on
libs/insertion_detection/ (see deploy_to_mmt_robot.sh's exclude list, which
otherwise has to ship that entire draft training codebase to the robot just to
run this one inference model).

Trimmed and ported from libs/insertion_detection/{infer.py, models/gru.py,
models/wrench_encoder.py, preprocess/scalers.py,
preprocess/wrench_transforms.py} -- keeping only the single code path that
PlaceSuccessClassifier actually exercises: a StatefulGRU with a WrenchEncoder
front-end, fed [measured TCP twist, wrench window] every step, with a causal
EMA high-pass on the wrench and EMA-smoothed output probability. Training-only
machinery (full-sequence forward, fit/save on the scaler, the MLP/TCN/windowed-
GRU model types, derived features, wrench filtering/subsampling, sklearn-based
data loading) is intentionally not ported -- retrain in insertion_detection,
then load the resulting checkpoint here.

InsertionGruPredictor.__init__ asserts the checkpoint's config.json only uses
the features this module implements, so a differently-configured future
checkpoint fails loudly instead of silently computing the wrong numbers.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class WrenchEncoder(nn.Module):
    """Cross-axis 1-D conv encoder for one policy step's (samples_per_step, 6)
    high-rate wrench window -> a compact embedding. See
    libs/insertion_detection/models/wrench_encoder.py for the full derivation;
    ported verbatim (module names must match the trained checkpoint's
    state_dict keys)."""

    def __init__(
        self,
        samples_per_step: int,
        n_axes: int,
        embed_dim: int,
        hidden_channels: list[int],
        kernel_size: int,
        pool: str,
    ):
        super().__init__()
        self.samples_per_step = samples_per_step
        self.n_axes = n_axes
        self.output_dim = embed_dim

        layers: list[nn.Module] = []
        in_ch = n_axes
        for out_ch in hidden_channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            layers.append(nn.BatchNorm1d(out_ch))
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


class StatefulGRU(nn.Module):
    """Episode-level GRU that carries hidden state across an episode, O(1) per
    step via .step(). See libs/insertion_detection/models/gru.py; ported
    verbatim minus the full-sequence forward() (training-only)."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        wrench_encoder: WrenchEncoder,
        wrench_start_idx: int,
        wrench_raw_dim: int,
        n_wrench_axes: int,
        wrench_samples_per_step: int,
    ):
        super().__init__()
        self.wrench_encoder = wrench_encoder
        self.wrench_start_idx = wrench_start_idx
        self.wrench_raw_dim = wrench_raw_dim
        self.n_wrench_axes = n_wrench_axes
        self.wrench_samples_per_step = wrench_samples_per_step

        effective_dim = input_dim - wrench_raw_dim + wrench_encoder.output_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.input_proj = nn.Linear(effective_dim, hidden_size)
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,
        )
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def _encode_wrench(self, x: torch.Tensor) -> torch.Tensor:
        ws, wd = self.wrench_start_idx, self.wrench_raw_dim
        pre = x[..., :ws]
        wflat = x[..., ws:ws + wd]
        post = x[..., ws + wd:]
        w3d = wflat.reshape(*wflat.shape[:-1], self.wrench_samples_per_step, self.n_wrench_axes)
        wenc = self.wrench_encoder(w3d)
        return torch.cat([pre, wenc, post], dim=-1)

    def step(
        self, x_t: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x_t: (1, 1, input_dim). Returns (logits (1, 1), hidden (num_layers, 1, hidden_size))."""
        x_t = self._encode_wrench(x_t)
        x_t = self.input_proj(x_t)
        gru_out, hidden = self.gru(x_t, hidden)
        logits = self.output_fc(gru_out)
        return logits.squeeze(-1), hidden

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)


class FeatureScaler:
    """Fitted zscore/minmax feature scaler, load + transform only (fitting
    happens in insertion_detection's training pipeline, not here). See
    libs/insertion_detection/preprocess/scalers.py -- ported verbatim minus
    fit/save/inverse_transform."""

    def __init__(self, method: str, clip_value: float | None, eps: float):
        self.method = method
        self.clip_value = clip_value
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def transform(self, X: np.ndarray) -> np.ndarray:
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

    @classmethod
    def load(cls, filepath: Path) -> "FeatureScaler":
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        scaler = cls(method=data["method"], clip_value=data["clip_value"], eps=data["eps"])
        scaler.mean_ = data["mean_"]
        scaler.std_ = data["std_"]
        scaler.min_ = data["min_"]
        scaler.max_ = data["max_"]
        return scaler


class CausalWrenchHighpass:
    """Streaming causal EMA high-pass: subtracts a slowly-varying per-axis
    baseline from the wrench so the model keys on the fast transient (the
    insertion event) rather than the absolute, part-specific force level. See
    libs/insertion_detection/preprocess/wrench_transforms.py; ported verbatim.

        baseline_t = alpha * x_t + (1 - alpha) * baseline_{t-1}
        highpass_t = x_t - baseline_t

    strictly causal, so this matches the offline (full-episode) transform
    used at training time exactly.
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


class InsertionGruPredictor:
    """Loads a trained StatefulGRU+WrenchEncoder checkpoint (model_*.pt +
    config.json + scaler.pkl, as written by insertion_detection's trainer) and
    predicts P(insertion) one step at a time.

    Only supports the feature set PlaceSuccessClassifier's checkpoint was
    trained with: measured TCP-frame twist + a wrench window through a
    WrenchEncoder, causal wrench high-pass enabled, no derived features, no
    wrench filtering/subsampling. __init__ asserts this against config.json so
    a differently-configured checkpoint fails loudly instead of silently
    computing wrong numbers.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        smoothing_alpha: float = 0.3,
    ):
        checkpoint_path = Path(checkpoint_path)
        exp_dir = checkpoint_path.parent
        config = json.loads((exp_dir / "config.json").read_text())

        feat_cfg = config["data"]["features"]
        assert not feat_cfg.get("use_arm_action", True), "use_arm_action not supported"
        assert feat_cfg.get("use_arm_action_wo_compliance", True), \
            "use_arm_action_wo_compliance=False not supported"
        assert not feat_cfg.get("use_pose", True), "use_pose not supported"
        assert feat_cfg.get("use_wrench", True), "use_wrench=False not supported"
        assert config["data"].get("velocity_frame") == "tcp", \
            "only velocity_frame='tcp' is supported"
        assert config["data"].get("wrench_subsample") is None, \
            "wrench_subsample not supported"
        we_cfg = config["model"]["wrench_encoder"]
        assert we_cfg.get("enabled", False), "only wrench_encoder models are supported"
        assert not config["preprocess"].get("derived_features", {}).get("enabled", False), \
            "derived_features not supported"
        assert not config["preprocess"].get("filtering", {}).get("enabled", False), \
            "wrench filtering not supported"
        assert not config["preprocess"].get("wrench_normalize", {}).get("enabled", False), \
            "wrench_normalize not supported"

        self.device = torch.device(device)
        samples_per_step = config["data"].get("wrench_samples_per_step", 40)
        n_axes = 6
        wrench_start_idx = 6  # asserted above: [use_arm_action_wo_compliance(6), wrench]
        wrench_raw_dim = samples_per_step * n_axes

        encoder = WrenchEncoder(
            samples_per_step=samples_per_step,
            n_axes=n_axes,
            embed_dim=we_cfg.get("embed_dim", 48),
            hidden_channels=we_cfg.get("hidden_channels", [32, 64]),
            kernel_size=we_cfg.get("kernel_size", 5),
            pool=we_cfg.get("pool", "adaptive_avg"),
        )
        gru_cfg = config["model"]["stateful_gru"]
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = StatefulGRU(
            input_dim=checkpoint["input_dim"],
            hidden_size=gru_cfg.get("hidden_size", 64),
            num_layers=gru_cfg.get("num_layers", 2),
            dropout=gru_cfg.get("dropout", 0.2),
            wrench_encoder=encoder,
            wrench_start_idx=wrench_start_idx,
            wrench_raw_dim=wrench_raw_dim,
            n_wrench_axes=n_axes,
            wrench_samples_per_step=samples_per_step,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()

        scaler_path = exp_dir / "scaler.pkl"
        if not scaler_path.exists():
            scaler_path = list(exp_dir.glob("scaler*.pkl"))[0]
        self.scaler = FeatureScaler.load(scaler_path)

        hp_cfg = config["preprocess"]["wrench_highpass"]
        self.wrench_highpass = CausalWrenchHighpass(hp_cfg.get("ema_alpha", 0.1))
        self.smoothing_alpha = smoothing_alpha

        self._hidden: torch.Tensor | None = None
        self._smoothed_prob = 0.0
        self.reset()

    def reset(self) -> None:
        """Clear per-episode state: GRU hidden state, wrench high-pass EMA
        baseline, and the smoothed-probability accumulator. Call once per
        episode, before the first update()."""
        self._hidden = self.model.init_hidden(batch_size=1, device=self.device)
        self.wrench_highpass.reset()
        self._smoothed_prob = 0.0

    def update(self, twist: np.ndarray, wrench: np.ndarray) -> float:
        """One step: twist is the (6,) measured TCP-frame twist, wrench is the
        (samples_per_step, 6) high-rate wrench window for this step (both in
        the SAME frame the checkpoint was trained on -- see
        PlaceSuccessClassifier.gripper_tip_twist/gripper_tip_wrench_buffer).
        Returns the EMA-smoothed P(insertion), and advances the GRU hidden
        state + high-pass baseline + smoothing accumulator by one step."""
        wrench_f = self.wrench_highpass.step(wrench.astype(np.float32))

        features = np.concatenate(
            [twist.astype(np.float32).reshape(1, -1), wrench_f.reshape(1, -1)], axis=1
        )
        features = self.scaler.transform(features)  # (1, D)

        with torch.no_grad():
            x_t = torch.from_numpy(features).unsqueeze(0).to(self.device)  # (1, 1, D)
            logits, self._hidden = self.model.step(x_t, self._hidden)
            prob = torch.sigmoid(logits).squeeze().cpu().item()

        self._smoothed_prob = (
            self.smoothing_alpha * prob + (1 - self.smoothing_alpha) * self._smoothed_prob
        )
        return self._smoothed_prob
