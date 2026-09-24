#!/usr/bin/env python3
"""Tunable PickSuccessClassifier parameters -- single source of truth.

Scope: REWARD tuning only (not the full env config -- that's PickEnv's own
MmtEnvConfig, per the "self-contained env" refactor; this file does NOT bring
back the old deleted config/pick_config.py's role). Exists so PickEnv (real
training) and tests/1test_success_reward.py (manual reward-only testing) read
the SAME numbers instead of two hand-maintained copies that can drift apart --
e.g. force_threshold/force_scale used to be duplicated between the two with a
comment reminding whoever edited one to also edit the other.

As more tasks show up, each gets its own <task>_config.py like this one rather
than growing tests/1test_success_reward.py's CLI flag count per task.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PickRewardConfig:
    frame: str = "gripper_tip_in_chassis"   # gravity-aligned; matches PickEnv's ft_frame
    force_threshold: float = 1.0            # |fz| (N) at logistic midpoint, p=0.5
    force_scale: float = 0.33               # logistic width (N); kept proportional to
                                             # force_threshold so the curve stays sharp
    success_prob_threshold: float = 0.6     # sustained-success P(success) cutoff
    success_window: int = 5                 # consecutive steps required (5 = 1s @ 5Hz)
    gripper: str = "magnetic"               # "magnetic" | "robotiq" | "none" (force-only)
    gripper_closed_below: float = 0.2       # magnetic: closed when position <= this (rad)
    gripper_closed_lo: float = 0.01         # robotiq: closed band low
    gripper_closed_hi: float = 0.05         # robotiq: closed band high
    # Visualization only (tests/live_success_reward.py's force/torque bars) --
    # matches PickEnv's own MAX_FORCE_N/MAX_TORQUE_NM safety-latch thresholds, so
    # "bar full" reads as "at the edge of the safety limit".
    force_max: float = 30.0                 # |F| (N) that fills the force bar
    torque_max: float = 15.0                # |T| (N*m) that fills the torque bar


DEFAULT = PickRewardConfig()


def build_gripper_detector(cfg: PickRewardConfig = DEFAULT):
    """GripperCloseDetector matching cfg.gripper -- see rewards/gripper.py.
    Returns None for "none" (force-only, no gripper gate)."""
    from src.ptr.rewards.gripper import GripperPositionDetector

    if cfg.gripper == "magnetic":
        return GripperPositionDetector.magnetic(closed_below=cfg.gripper_closed_below)
    if cfg.gripper == "robotiq":
        return GripperPositionDetector.robotiq((cfg.gripper_closed_lo, cfg.gripper_closed_hi))
    if cfg.gripper == "none":
        return None
    raise ValueError(f"cfg.gripper must be magnetic|robotiq|none, got {cfg.gripper!r}")
