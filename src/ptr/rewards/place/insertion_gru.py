#!/usr/bin/env python3
"""Self-contained StatefulGRU insertion-detection training and inference.

This module owns the place-task classifier's complete supported path, with no
runtime dependency on ``libs/insertion_detection``: grouped-LOEO evaluation,
final-model training, checkpoint/scaler serialization, and streaming inference.
Keeping it here means robot deployment does not need to ship the larger research
harness merely to run one converged model.

Trimmed and ported from libs/insertion_detection/{infer.py, models/gru.py,
models/wrench_encoder.py, preprocess/scalers.py,
preprocess/wrench_transforms.py} -- keeping only the single code path that
PlaceSuccessClassifier actually exercises: a StatefulGRU with a WrenchEncoder
front-end, fed [measured TCP twist, wrench window] every step, with a causal
EMA high-pass on the wrench and EMA-smoothed output probability. Training keeps
only that converged recipe; the MLP/TCN/windowed-GRU model types, derived
features, wrench filtering/subsampling, augmentation, and experiment-sweep
machinery are intentionally not ported.

InsertionGruPredictor.__init__ asserts the checkpoint's config.json only uses
the features this module implements, so a differently-configured future
checkpoint fails loudly instead of silently computing the wrong numbers.
"""
from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Make ``src.ptr...`` importable when run as a script (mirrors every other
# rewards/place/*.py file's bootstrap).
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (
    CausalWrenchHighpass, FeatureScaler, WrenchEncoder, average_precision,
    best_f1, causal_highpass_wrench, f1_at, fit_scaler, load_all_episodes,
    roc_auc, timestamp, to_tensor_episodes,
)


class StatefulGRU(nn.Module):
    """Episode-level GRU that carries hidden state across an episode, O(1) per
    step via :meth:`step` for inference and full-sequence BPTT via
    :meth:`forward` for training. Ported from
    ``libs/insertion_detection/models/gru.py``."""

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
        output_dim: int = 1,
    ):
        super().__init__()
        self.wrench_encoder = wrench_encoder
        self.wrench_start_idx = wrench_start_idx
        self.wrench_raw_dim = wrench_raw_dim
        self.n_wrench_axes = n_wrench_axes
        self.wrench_samples_per_step = wrench_samples_per_step
        self.output_dim = output_dim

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
            nn.Linear(hidden_size, output_dim),
        )

    def _encode_wrench(self, x: torch.Tensor) -> torch.Tensor:
        ws, wd = self.wrench_start_idx, self.wrench_raw_dim
        pre = x[..., :ws]
        wflat = x[..., ws:ws + wd]
        post = x[..., ws + wd:]
        w3d = wflat.reshape(*wflat.shape[:-1], self.wrench_samples_per_step, self.n_wrench_axes)
        wenc = self.wrench_encoder(w3d)
        return torch.cat([pre, wenc, post], dim=-1)

    def forward(
        self, x: torch.Tensor, h0: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Full-sequence forward (training, BPTT). x: (B, T, input_dim), optional
        initial hidden h0: (num_layers, B, hidden_size). Returns per-timestep
        logits (B, T, output_dim). See libs/insertion_detection/models/gru.py;
        ported verbatim -- the training-time counterpart of :meth:`step`."""
        x = self._encode_wrench(x)
        x = self.input_proj(x)
        gru_out, _ = self.gru(x, h0)
        return self.output_fc(gru_out)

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
        assert feat_cfg.get("use_wrench", True), "use_wrench=False not supported"
        # Pose (chassis-frame EEF pose, target-relative -- see
        # classifier_common.py::load_twist_wrench_episode's use_pose
        # docstring) is OPTIONAL per checkpoint, unlike the other asserted-
        # fixed fields above: whether it's on is read from the checkpoint's
        # own config.json, not assumed. update() then requires/forbids the
        # `pose` arg to match, so a caller can't silently feed the wrong
        # feature set to a checkpoint trained on the other one.
        self.use_pose = bool(feat_cfg.get("use_pose", False))
        self.twist_source = config["data"].get("twist_source", "logged")
        self.demonstrated_chassis_t_eef_target = config["data"].get(
            "demonstrated_chassis_t_eef_target")   # set iff use_pose (EEF-target-frame pose)
        self.pose_dim = int(config["data"].get("pose_dim", 6)) if self.use_pose else 0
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

        if config["data"].get("twist_source", "logged") != "pose_diff":
            print(f"WARNING: {checkpoint_path} was trained on the logged twist field, but "
                  "the live classifier feeds finite-difference pose twist (pose_diff) -- "
                  "expect a train/serve mismatch; retrain with TWIST_SOURCE='pose_diff'.")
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

    def update(self, twist: np.ndarray, wrench: np.ndarray,
               pose: np.ndarray | None = None) -> float:
        """One step: twist is the (6,) measured TCP-frame twist, wrench is the
        (samples_per_step, 6) high-rate wrench window for this step (both in
        the SAME frame the checkpoint was trained on -- see
        PlaceSuccessClassifier.gripper_tip_twist/gripper_tip_wrench_buffer).
        ``pose`` is the (6,) chassis-frame EEF pose, REQUIRED iff this
        checkpoint's config.json has ``use_pose: true`` (see self.use_pose) --
        must already be in the same target-relative frame training used (see
        classifier_common.py::load_twist_wrench_episode's use_pose
        docstring; PlaceSuccessClassifier passes the Δ-corrected
        eef-target-frame pose, not raw chassis_T_tcp). Returns the
        EMA-smoothed P(insertion), and advances the GRU hidden state +
        high-pass baseline + smoothing accumulator by one step."""
        if self.use_pose and pose is None:
            raise ValueError("This checkpoint was trained with use_pose=True -- "
                              "a pose must be passed to update().")
        if not self.use_pose and pose is not None:
            raise ValueError("This checkpoint was trained with use_pose=False -- "
                              "update() was passed a pose it can't use.")
        wrench_f = self.wrench_highpass.step(wrench.astype(np.float32))

        feature_blocks = [twist.astype(np.float32).reshape(1, -1), wrench_f.reshape(1, -1)]
        if self.use_pose:
            feature_blocks.append(pose.astype(np.float32).reshape(1, -1))
        features = np.concatenate(feature_blocks, axis=1)
        features = self.scaler.transform(features)  # (1, D)

        with torch.no_grad():
            x_t = torch.from_numpy(features).unsqueeze(0).to(self.device)  # (1, 1, D)
            logits, self._hidden = self.model.step(x_t, self._hidden)
            prob = torch.sigmoid(logits).squeeze().cpu().item()

        self._smoothed_prob = (
            self.smoothing_alpha * prob + (1 - self.smoothing_alpha) * self._smoothed_prob
        )
        return self._smoothed_prob


# =============================================================================
# Training -- reproduces configs/stateful_gru_wrench_encoder.yaml (the ONE
# converged recipe: pose-free measured-twist + wrench-encoder, causal
# high-pass wrench, grouped-LOEO, AdamW+cosine, no augmentation/derived
# features/wrench-filtering) without depending on libs/insertion_detection at
# all. Only this recipe is supported -- no MLP/TCN/windowed-GRU, no sweeps, no
# augmentation. See docs/reward_classifier_state_based.md for the full
# rationale. The checkpoint this writes (model_final.pt + scaler.pkl +
# config.json) is read back by InsertionGruPredictor above unchanged.
# =============================================================================

# --- Converged hyperparameters (configs/stateful_gru_wrench_encoder.yaml) ---
WRENCH_SAMPLES_PER_STEP = 40
N_WRENCH_AXES = 6
TWIST_DIM = 6
WRENCH_EMBED_DIM = 30
WRENCH_HIDDEN_CHANNELS = [16, 32, 16]
WRENCH_KERNEL_SIZE = 5
WRENCH_POOL = "last"
GRU_HIDDEN_SIZE = 256
GRU_NUM_LAYERS = 1
GRU_DROPOUT = 0.2
WRENCH_HIGHPASS_ALPHA = 0.1
SCALER_CLIP_VALUE = 10.0
POSE_DIM = 6   # (x, y, z, roll, pitch, yaw) -- see use_pose below

DEFAULT_EPOCHS = 80
DEFAULT_LR = 2.0e-3
DEFAULT_WEIGHT_DECAY = 4.0e-4
DEFAULT_GRAD_CLIP = 2.0
DEFAULT_LABEL_SMOOTHING = 0.01
DEFAULT_PATIENCE = 30
DEFAULT_SEED = 42
EXPERIMENT_NAME = "stateful_gru_wrench_enc"
# Twist the GRU trains on: finite difference of consecutive chassis_T_tcp poses, the
# SAME computation PlaceSuccessClassifier.gripper_tip_twist does live. ("logged" =
# the ripper's arm_action_without_compliance_tcp field, which does NOT match it.)
TWIST_SOURCE = "pose_diff"


def _build_model(input_dim: int, output_dim: int = 1) -> StatefulGRU:
    encoder = WrenchEncoder(
        samples_per_step=WRENCH_SAMPLES_PER_STEP,
        n_axes=N_WRENCH_AXES,
        embed_dim=WRENCH_EMBED_DIM,
        hidden_channels=WRENCH_HIDDEN_CHANNELS,
        kernel_size=WRENCH_KERNEL_SIZE,
        pool=WRENCH_POOL,
    )
    return StatefulGRU(
        input_dim=input_dim,
        hidden_size=GRU_HIDDEN_SIZE,
        num_layers=GRU_NUM_LAYERS,
        dropout=GRU_DROPOUT,
        wrench_encoder=encoder,
        wrench_start_idx=TWIST_DIM,
        wrench_raw_dim=WRENCH_SAMPLES_PER_STEP * N_WRENCH_AXES,
        n_wrench_axes=N_WRENCH_AXES,
        wrench_samples_per_step=WRENCH_SAMPLES_PER_STEP,
        output_dim=output_dim,
    )


def _converged_config(use_pose: bool = False) -> dict:
    """The config.json schema InsertionGruPredictor.__init__ asserts against --
    hardcoding configs/stateful_gru_wrench_encoder.yaml's converged recipe.
    ``use_pose``: whether this checkpoint also takes the chassis-frame EEF
    pose as input (see classifier_common.py's use_pose docstring and
    InsertionGruPredictor.update's pose arg) -- per-task opt-in, not part of
    the converged recipe itself."""
    return {
        "data": {
            "features": {
                "use_arm_action": False,
                "use_arm_action_wo_compliance": True,
                "use_pose": use_pose,
                "use_wrench": True,
            },
            "velocity_frame": "tcp",
            "wrench_subsample": None,
            "wrench_samples_per_step": WRENCH_SAMPLES_PER_STEP,
            **({"pose_dim": POSE_DIM} if use_pose else {}),
        },
        "model": {
            "type": "stateful_gru",
            "stateful_gru": {
                "hidden_size": GRU_HIDDEN_SIZE,
                "num_layers": GRU_NUM_LAYERS,
                "dropout": GRU_DROPOUT,
            },
            "wrench_encoder": {
                "enabled": True,
                "embed_dim": WRENCH_EMBED_DIM,
                "hidden_channels": WRENCH_HIDDEN_CHANNELS,
                "kernel_size": WRENCH_KERNEL_SIZE,
                "pool": WRENCH_POOL,
            },
        },
        "preprocess": {
            "derived_features": {"enabled": False},
            "filtering": {"enabled": False},
            "wrench_normalize": {"enabled": False},
            "wrench_highpass": {"enabled": True, "ema_alpha": WRENCH_HIGHPASS_ALPHA},
            "normalization": {"method": "zscore", "clip_value": SCALER_CLIP_VALUE},
        },
        "training": {
            "epochs": DEFAULT_EPOCHS,
            "learning_rate": DEFAULT_LR,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "grad_clip": DEFAULT_GRAD_CLIP,
            "label_smoothing": DEFAULT_LABEL_SMOOTHING,
        },
        "experiment": {"name": EXPERIMENT_NAME, "seed": DEFAULT_SEED},
    }


def _bce_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor,
              label_smoothing: float) -> torch.Tensor:
    if label_smoothing > 0:
        labels = labels * (1 - label_smoothing) + 0.5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def _pos_weight(episodes: list[tuple[torch.Tensor, torch.Tensor]],
                 device: torch.device) -> torch.Tensor:
    """n_neg/n_pos, elementwise over the LAST label dim -- a scalar (shape
    (1,)) for the single-output recipe, one weight per hole (shape (K,),
    correctly broadcasting against (T, K) logits) for the per-hole recipe."""
    labels_cat = torch.cat([labels for _, labels in episodes], dim=0)
    n_pos, n_neg = labels_cat.sum(dim=0), (1 - labels_cat).sum(dim=0)
    pos_weight = torch.where(n_pos > 0, n_neg / n_pos, torch.ones_like(n_pos))
    return pos_weight.reshape(-1).to(device)


# --- Training loop ------------------------------------------------------------

def train_stateful_gru(
    train_episodes: list[tuple[torch.Tensor, torch.Tensor]],
    val_episodes: list[tuple[torch.Tensor, torch.Tensor]],
    input_dim: int,
    output_dim: int = 1,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    label_smoothing: float = DEFAULT_LABEL_SMOOTHING,
    patience: Optional[int] = DEFAULT_PATIENCE,
    seed: Optional[int] = DEFAULT_SEED,
    rng: Optional[np.random.RandomState] = None,
    device: torch.device = torch.device("cpu"),
) -> tuple[StatefulGRU, dict]:
    """BPTT training for the converged StatefulGRU+WrenchEncoder recipe (AdamW,
    cosine schedule, grad-clip, pos-weight BCE with light label smoothing). One
    epoch = one shuffled pass over train_episodes, batch size 1 (full-episode
    BPTT, matching the original codebase's episode-level trainer). Set
    ``patience=None`` disables early stopping. Final-model training monitors the
    training set itself with the recipe's normal patience, matching the original
    pipeline; the honest generalization number comes from a separate
    :func:`run_grouped_loeo` call.

    Note: the original config also names a ``warmup_epochs`` for the cosine
    schedule, but the codebase that produced the deployed checkpoint never
    actually implemented that warmup (dead config key) -- plain
    ``CosineAnnealingLR`` is what really ran, so that's what's reproduced here.
    """
    if not train_episodes:
        raise ValueError("train_episodes must not be empty")
    if not val_episodes:
        raise ValueError("val_episodes must not be empty")

    if seed is not None:
        torch.manual_seed(seed)
    model = _build_model(input_dim, output_dim).to(device)

    pos_weight = _pos_weight(train_episodes, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    if rng is None:
        rng = np.random.RandomState(seed)
    best_state, best_val_loss, epochs_since_best = None, float("inf"), 0

    for _epoch in range(epochs):
        model.train()
        for idx in rng.permutation(len(train_episodes)):
            features, labels = train_episodes[idx]
            features, labels = features.unsqueeze(0).to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(features).squeeze(0).squeeze(-1)
            loss = _bce_loss(logits, labels, pos_weight, label_smoothing)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for features, labels in val_episodes:
                features, labels = features.unsqueeze(0).to(device), labels.to(device)
                logits = model(features).squeeze(0).squeeze(-1)
                val_loss += _bce_loss(logits, labels, pos_weight, label_smoothing).item()
        val_loss /= max(len(val_episodes), 1)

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


# --- Orchestration: grouped-LOEO check + final deployment model -------------

def run_grouped_loeo(data_dir: str | Path, output_dir: str | Path,
                      seg_glob: str = "*_clean_contact.npz", use_pose: bool = False,
                      demonstrated_chassis_t_eef_target=None, task: str | None = None,
                      **train_kwargs) -> dict:
    """Grouped Leave-One-Episode-Out CV: for each raw demo, train on every other
    demo and test on the held-out one (its segments/clips never split across
    train/val). The only honest generalization estimate at 15-20 demos -- see
    docs/reward_classifier_state_based.md. Writes metrics.json under a fresh
    ``output_dir/<exp>_<timestamp>/`` (same convention as the original
    train.py), and returns the aggregated dict. ``use_pose``: see
    classifier_common.py's use_pose docstring -- the clips' own
    ``chassis_T_tcp`` is converted to the EEF-target (jig) frame with each clip's own
    mobile-base calibration Δ (needs ``demonstrated_chassis_t_eef_target``; clips
    without a valid Δ raise)."""
    episodes = load_all_episodes(
        Path(data_dir), seg_glob,
        wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=use_pose,
        demonstrated_chassis_t_eef_target=demonstrated_chassis_t_eef_target)
    groups = sorted({ep["group"] for ep in episodes})
    if len(groups) < 2:
        raise ValueError("grouped LOEO requires at least two distinct demonstration groups")
    print(f"Grouped LOEO: {len(episodes)} clip(s) -> {len(groups)} demo group(s)")

    # Match the historical pipeline: seed once per complete CV run, then let
    # model initialisation, dropout, and episode shuffling advance naturally
    # across folds. Re-seeding every fold can make one unlucky initialisation
    # repeat for all held-out groups and materially changes the regression.
    run_seed = train_kwargs.pop("seed", DEFAULT_SEED)
    torch.manual_seed(run_seed)
    rng = np.random.RandomState(run_seed)

    fold_metrics = []
    for held_out in groups:
        train_eps = [ep for ep in episodes if ep["group"] != held_out]
        val_eps = [ep for ep in episodes if ep["group"] == held_out]

        scaler = fit_scaler([ep["features"] for ep in train_eps], clip_value=SCALER_CLIP_VALUE)
        train_seqs = to_tensor_episodes(train_eps, scaler)
        val_seqs = to_tensor_episodes(val_eps, scaler)
        input_dim = train_seqs[0][0].shape[-1]

        model, _ = train_stateful_gru(
            train_seqs,
            val_seqs,
            input_dim=input_dim,
            seed=None,
            rng=rng,
            **train_kwargs,
        )

        model.eval()
        all_probs, all_labels = [], []
        model_device = next(model.parameters()).device
        with torch.no_grad():
            for features, labels in val_seqs:
                logits = model(features.unsqueeze(0).to(model_device)).squeeze(0).squeeze(-1)
                all_probs.extend(torch.sigmoid(logits).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        all_probs, all_labels = np.array(all_probs), np.array(all_labels)

        best_f1_score, best_threshold = best_f1(all_labels, all_probs)
        m = {
            "held_out": held_out,
            "roc_auc": roc_auc(all_labels, all_probs),
            "pr_auc": average_precision(all_labels, all_probs),
            "f1": best_f1_score,
            "threshold": best_threshold,
            "fixed_f1": f1_at(all_labels, all_probs),
        }
        print(
            f"  [{held_out}] ROC-AUC={m['roc_auc']:.4f}  "
            f"PR-AUC={m['pr_auc']:.4f}  F1={m['f1']:.4f}"
        )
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
                 seg_glob: str = "*_clean_contact.npz", use_pose: bool = False,
                 demonstrated_chassis_t_eef_target=None, task: str | None = None,
                 per_hole_labels: bool = False, **train_kwargs) -> Path:
    """Train ONE StatefulGRU on ALL episodes (no hold-out) for deployment.
    Writes model_final.pt + scaler.pkl + config.json into a fresh
    ``output_dir/<exp>_<timestamp>/`` -- the exact schema InsertionGruPredictor
    reads. Run a separate :func:`run_grouped_loeo` for the honest generalization
    number; this run has no held-out set by construction. ``use_pose``: see
    classifier_common.py's use_pose docstring -- the clips' own
    ``chassis_T_tcp`` is converted to the EEF-target (jig) frame with each clip's own
    mobile-base calibration Δ (needs ``demonstrated_chassis_t_eef_target``; clips
    without a valid Δ raise).

    ``per_hole_labels``: train on each hole's own ground truth (see
    classifier_common.py::load_per_hole_labels) instead of the clip's combined
    ``success`` column, giving a model with one output per hole (StatefulGRU
    ``output_dim = len(hole_names)``) rather than one combined output. This is
    an alternate, independently selectable recipe -- ``per_hole_labels=False``
    (the default) reproduces the original single-output combined-label model
    exactly; InsertionGruPredictor (the deployed-inference path) only supports
    that single-output checkpoint today, so a per-hole checkpoint is for
    offline evaluation/comparison, not (yet) deployment."""
    episodes = load_all_episodes(
        Path(data_dir), seg_glob,
        wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=use_pose,
        demonstrated_chassis_t_eef_target=demonstrated_chassis_t_eef_target,
        per_hole_labels=per_hole_labels)
    hole_names = episodes[0]["hole_names"] if per_hole_labels else None
    if per_hole_labels:
        for ep in episodes:
            assert ep["hole_names"] == hole_names, (
                f"{ep['path'].name}: hole_names {ep['hole_names']} != {hole_names} "
                f"(other clips) -- all clips must share the same holes")
    output_dim = len(hole_names) if hole_names else 1
    print(f"Training FINAL model on all {len(episodes)} episode(s) (no hold-out)"
          f"{' with pose' if use_pose else ''}"
          f"{f', per-hole ({hole_names})' if per_hole_labels else ''}")

    scaler = fit_scaler([ep["features"] for ep in episodes], clip_value=SCALER_CLIP_VALUE)
    sequences = to_tensor_episodes(episodes, scaler)
    input_dim = sequences[0][0].shape[-1]

    # No hold-out: monitor on the training set itself, including the original
    # recipe's early-stopping behavior. LOEO remains the honest evaluation.
    model, _ = train_stateful_gru(sequences, sequences, input_dim=input_dim,
                                   output_dim=output_dim, **train_kwargs)

    run_dir = Path(output_dir) / f"{EXPERIMENT_NAME}_{timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model_state_dict": model.state_dict(), "input_dim": input_dim,
                  "output_dim": output_dim}
    if hole_names:
        checkpoint["hole_names"] = hole_names
    torch.save(checkpoint, run_dir / "model_final.pt")
    scaler.save(run_dir / "scaler.pkl")
    config = _converged_config(use_pose=use_pose)
    for arg_name, config_name in (
        ("epochs", "epochs"),
        ("lr", "learning_rate"),
        ("weight_decay", "weight_decay"),
        ("grad_clip", "grad_clip"),
        ("label_smoothing", "label_smoothing"),
    ):
        if arg_name in train_kwargs:
            config["training"][config_name] = train_kwargs[arg_name]
    if "seed" in train_kwargs:
        config["experiment"]["seed"] = train_kwargs["seed"]
    config["data"]["twist_source"] = TWIST_SOURCE
    if use_pose:
        config["data"]["pose_frame"] = "eef_target"
        config["data"]["task"] = task
        config["data"]["demonstrated_chassis_t_eef_target"] = [
            float(v) for v in demonstrated_chassis_t_eef_target]
    if per_hole_labels:
        config["data"]["per_hole_labels"] = True
        config["data"]["hole_names"] = hole_names
    config["provenance"] = {
        "data_dir": str(Path(data_dir).resolve()),
        "seg_glob": seg_glob,
        "num_clips": len(episodes),
        "clips": sorted(str(ep["path"].name) for ep in episodes),
        "groups": sorted({ep["group"] for ep in episodes}),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved deployment artifacts in {run_dir}: model_final.pt, scaler.pkl, config.json")
    return run_dir


# --- CLI (mirrors the original train.py --data_dir/--output_dir/--train-final) -

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the place-task StatefulGRU success classifier -- the "
                     "converged recipe (configs/stateful_gru_wrench_encoder.yaml), "
                     "with no libs/insertion_detection dependency.")
    parser.add_argument("--data_dir", "-d", required=True,
                         help="Directory of *_clean_contact.npz clips (one collection "
                              "date's dataset/ folder, or a staged multi-date symlink dir).")
    parser.add_argument("--output_dir", "-o", required=True,
                         help="Where run dirs (<exp>_<timestamp>/) are written.")
    parser.add_argument("--train-final", action="store_true",
                         help="Train ONE deployment model on ALL episodes. Default: "
                              "grouped-LOEO check (prints ROC-AUC/PR-AUC/F1).")
    parser.add_argument("--seg-glob", default="*_clean_contact.npz")
    parser.add_argument("--use-pose", action="store_true",
                         help="Also feed the gripper-tip pose relative to the EEF target "
                              "(jig) frame, built from each clip's chassis_T_tcp and its "
                              "mobile-base calibration Δ (see classifier_common.py's "
                              "use_pose docstring). Needs --task and clips recorded with a "
                              "valid calibration; other clips raise.")
    parser.add_argument("--task", choices=sorted(_TASK_CONFIGS),
                         help="Which task's demonstrated_chassis_t_eef_target to use for "
                              "--use-pose (required with --use-pose).")
    parser.add_argument("--per-hole", action="store_true",
                         help="Train on each hole's own ground truth (classifier_common.py's "
                              "load_per_hole_labels) instead of the clip's combined 'success' "
                              "column, giving one output per hole instead of one combined "
                              "output. An alternate recipe alongside the default combined-label "
                              "one -- requires --train-final (LOEO metrics aren't generalized "
                              "for multi-output yet) and clips with a holes_<episode>.npz "
                              "sidecar (see label_holes.py / label_holes_from_ft_success.py).")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="cpu", help="torch device for training, e.g. cuda (default cpu)")
    return parser.parse_args()


_TASK_CONFIGS = {
    "place_small": "src.ptr.config.place_small_config",
    "place_middle": "src.ptr.config.place_middle_config",
    "place_middle_cam": "src.ptr.config.place_middle_cam_config",
    "place_large": "src.ptr.config.place_large_config",
    "place_large_cam": "src.ptr.config.place_large_cam_config",
    "place_small_cam": "src.ptr.config.place_small_cam_config",
}


def _demonstrated_target(task: str):
    import importlib
    return importlib.import_module(_TASK_CONFIGS[task]).RESET_DEFAULT.demonstrated_chassis_t_eef_target


def main() -> None:
    args = _parse_args()
    train_kwargs = dict(epochs=args.epochs, lr=args.lr, seed=args.seed, device=torch.device(args.device))
    if args.use_pose:
        if not args.task:
            raise SystemExit("--use-pose requires --task (place_small/place_middle/place_large)")
        train_kwargs.update(task=args.task,
                            demonstrated_chassis_t_eef_target=_demonstrated_target(args.task))
    if args.per_hole and not args.train_final:
        raise SystemExit("--per-hole requires --train-final (LOEO metrics aren't generalized "
                          "for multi-output checkpoints yet)")
    if args.train_final:
        train_final(args.data_dir, args.output_dir, seg_glob=args.seg_glob,
                    use_pose=args.use_pose, per_hole_labels=args.per_hole, **train_kwargs)
    else:
        run_grouped_loeo(args.data_dir, args.output_dir, seg_glob=args.seg_glob,
                          use_pose=args.use_pose, **train_kwargs)


if __name__ == "__main__":
    main()
