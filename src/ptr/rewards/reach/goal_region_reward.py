"""Goal-region success reward: reach a fixed 3D point within a radius.

State-based (proprioceptive) estimator of ``P(reach success)`` — the grasp arm's
gripper-tip position (chassis frame) within ``goal_radius`` of a fixed
``goal_position``. Unlike :class:`PickSuccessClassifier` (force/gripper based, ~0 in
the kinematic loopback sim — no contact physics), distance-to-a-point is exactly
as meaningful in loopback as on real hardware, so this reward is what validates the
full online-RL stack (env <-> hil-serl <-> ZZK) end to end before ever touching the
real pick task's force-based reward. See ``envs/mmt_online_rl_reach_env.py``.

Input: the RAW ``receive_status()`` dict — same contract as every :class:`SuccessReward`
(``rewards/base.py``). The gripper-tip position is read from the ``(11, 6)`` pose
``state`` matrix (see ``mmt_online_rl_env.STATE_POSE_ROWS``), not from the env's
``pose_feature`` helper (a :class:`SuccessReward` only ever sees the raw status, never
the env instance) — mirrors how ``PickSuccessClassifier`` re-parses wrench directly
from the raw dict instead of going through an env helper.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when this file is run/loaded outside the trainer.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.envs.mmt_online_rl_env import STATE_POSE_ROWS, ZZK_STATE_COLS, ZZK_STATE_ROWS
from src.ptr.rewards.base import SuccessReward


class GoalRegionReward(SuccessReward):
    """Reach-success probability from the grasp arm's gripper-tip position.

    The goal is a FIXED absolute point in the chassis frame. This is only meaningful
    in the world if the base returns to the same home configuration every episode
    (``MmtOnlineRlEnv.reset_base_arm``, undiluted by ``cfg.random_base_reset`` jitter)
    -- otherwise the chassis frame itself moves episode to episode and this point
    moves with it.

    Args:
        arm: Grasp arm, "left" or "right".
        goal_position: Fixed 3D target ``[x, y, z]`` (meters) in the chassis frame.
        goal_radius: Distance (m) at which the goal counts as reached.
        success_scale: Logistic width (m) for ``success_probability``; smaller =
            sharper transition around ``goal_radius``.
    """

    def __init__(
        self,
        arm: str = "right",
        goal_position: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        goal_radius: float = 0.03,
        success_scale: float = 0.02,
    ):
        self.arm = arm
        self.goal_position = np.asarray(goal_position, np.float32)
        self.goal_radius = goal_radius
        self.success_scale = success_scale

    # -- SuccessReward interface ----------------------------------------------
    def _ee_position(self, obs: dict) -> np.ndarray | None:
        """Grasp arm's gripper-tip position ``[x, y, z]`` (chassis frame), or None."""
        state = obs.get("state")
        if state is None or getattr(state, "size", 0) == 0:
            return None
        state = np.asarray(state, dtype=np.float32)
        if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
            return None
        row = state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)[
            STATE_POSE_ROWS[f"chassis_T_{self.arm}_gripper_tip"]]
        return row[:3].copy()

    def _distance(self, obs: dict) -> float | None:
        pos = self._ee_position(obs)
        return None if pos is None else float(np.linalg.norm(pos - self.goal_position))

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        d = self._distance(obs)
        if d is None:
            return 0.0
        logit = (self.goal_radius - d) / max(self.success_scale, 1e-6)
        return 1.0 / (1.0 + math.exp(-logit))

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        d = self._distance(obs)
        return d is not None and d <= self.goal_radius

    def reward(self, obs: dict, action: dict | None = None) -> float:
        """Sparse reward: 1.0 if the gripper tip is within goal_radius, else 0.0."""
        return 1.0 if self.is_success(obs, action) else 0.0
