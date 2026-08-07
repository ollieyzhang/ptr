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


DEFAULT = PlaceRewardConfig()
