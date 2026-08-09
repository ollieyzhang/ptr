#!/usr/bin/env python3
"""Tunable PlaceSuccessClassifier parameters -- single source of truth.

Scope: REWARD tuning only, mirrors pick_config.py's role/rationale -- see that
file's module docstring.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlaceRewardConfig:
    checkpoint_path: str | None = None   # None -> PlaceSuccessClassifier's own DEFAULT_CHECKPOINT
    device: str = "cpu"                  # torch device; reward is tiny, GPU stays JAX's
    success_prob_threshold: float = 0.8  # sustained-success P(success) cutoff
    success_window: int = 5              # consecutive steps required (5 = 1s @ 5Hz)
    # Visualization only (tests/live_success_reward.py's force/torque bars) --
    # matches PlaceEnv's own MAX_FORCE_N/MAX_TORQUE_NM safety-latch thresholds, so
    # "bar full" reads as "at the edge of the safety limit".
    force_max: float = 30.0              # |F| (N) that fills the force bar
    torque_max: float = 15.0             # |T| (N*m) that fills the torque bar


DEFAULT = PlaceRewardConfig()
