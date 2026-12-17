"""Goal-pose-region success reward: reach a fixed SE(3) pose within a position
radius AND an orientation tolerance.

State-based (proprioceptive) estimator of ``P(reach success)`` for a full 6-DoF
pose target -- extends :class:`GoalRegionReward`'s (position-only) idea with an
orientation term. Same loopback-vs-hardware equivalence rationale: pose error is
exactly as meaningful in the kinematic loopback sim as on real hardware, so this
validates ``ReachPoseEnv``'s full stack the same way ``GoalRegionReward``
validates ``ReachEnv``. See ``envs/mmt_online_rl_reach_pose_env.py``.

Unlike ``GoalRegionReward``, ``reward()`` is left DENSE (the ``SuccessReward``
base class default -- equal to ``success_probability()``) rather than overridden
to a sparse 0/1 indicator: this task exists specifically to give online RL a
smooth, informative gradient across the whole approach, not only right at the
goal.

Input: the RAW ``receive_status()`` dict -- same contract as every
:class:`SuccessReward` (``rewards/base.py``).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# Make ``src.ptr...`` importable when this file is run/loaded outside the trainer.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.envs.mmt_online_rl_env import STATE_POSE_ROWS, ZZK_STATE_COLS, ZZK_STATE_ROWS
from src.ptr.rewards.base import SuccessReward


class GoalPoseRegionReward(SuccessReward):
    """Reach-success probability from the grasp arm's full gripper-tip pose.

    The goal is a FIXED absolute pose (position + orientation) in the chassis
    frame -- see ``GoalRegionReward``'s docstring for why this requires a
    repeatable base-home reset. Position and orientation each get their own
    logistic-in-error term (mirroring ``GoalRegionReward``'s single term
    exactly); the combined probability is their PRODUCT, since reaching the
    goal requires being close on BOTH -- being perfectly positioned but far
    off in orientation is not success, and a product enforces that (unlike a
    sum/average, which lets one term compensate for the other).

    Orientation error is the ANGLE of the proper SO(3) relative rotation
    between the current and goal orientation (via scipy ``Rotation``
    composition), NOT an elementwise Euler-angle subtraction -- the latter
    breaks at wraparound/gimbal-lock (see ``PlaceEnv._within_state_range``'s
    docstring for the same gotcha elsewhere in this codebase).

    Args:
        arm: Grasp arm, "left" or "right".
        goal_position: Fixed 3D target ``[x, y, z]`` (meters) in the chassis frame.
        goal_orientation: Fixed target orientation ``[rx, ry, rz]`` (intrinsic
            'xyz' Euler radians, chassis frame -- same convention as
            ``pose_feature``/ZZK's raw state).
        goal_radius: Distance (m) at which the position counts as reached.
        goal_angle: Angle (rad) at which the orientation counts as reached.
        position_scale: Logistic width (m) for the position term.
        orientation_scale: Logistic width (rad) for the orientation term.
    """

    def __init__(
        self,
        arm: str = "right",
        goal_position: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        goal_orientation: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        goal_radius: float = 0.03,
        goal_angle: float = 0.1,
        position_scale: float = 0.02,
        orientation_scale: float = 0.05,
    ):
        self.arm = arm
        self.goal_position = np.asarray(goal_position, np.float32)
        self.goal_orientation = np.asarray(goal_orientation, np.float32)
        self._goal_rotation = Rotation.from_euler("xyz", self.goal_orientation)
        self.goal_radius = goal_radius
        self.goal_angle = goal_angle
        self.position_scale = position_scale
        self.orientation_scale = orientation_scale

    # -- SuccessReward interface ----------------------------------------------
    def _ee_pose(self, obs: dict) -> np.ndarray | None:
        """Grasp arm's full gripper-tip pose ``[x,y,z,rx,ry,rz]`` (chassis frame),
        or None. Mirrors ``GoalRegionReward._ee_position``, keeping the full pose
        (not only position) since the orientation term needs it too."""
        state = obs.get("state")
        if state is None or getattr(state, "size", 0) == 0:
            return None
        state = np.asarray(state, dtype=np.float32)
        if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
            return None
        row = state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)[
            STATE_POSE_ROWS[f"chassis_T_{self.arm}_gripper_tip"]]
        return row.copy()

    def _position_distance(self, obs: dict) -> float | None:
        pose = self._ee_pose(obs)
        return None if pose is None else float(np.linalg.norm(pose[:3] - self.goal_position))

    def _orientation_distance(self, obs: dict) -> float | None:
        pose = self._ee_pose(obs)
        if pose is None:
            return None
        current = Rotation.from_euler("xyz", pose[3:6])
        rel = self._goal_rotation.inv() * current
        return float(np.linalg.norm(rel.as_rotvec()))

    @staticmethod
    def _logistic(threshold: float, error: float, scale: float) -> float:
        logit = (threshold - error) / max(scale, 1e-6)
        return 1.0 / (1.0 + math.exp(-logit))

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        d_pos = self._position_distance(obs)
        d_rot = self._orientation_distance(obs)
        if d_pos is None or d_rot is None:
            return 0.0
        p_pos = self._logistic(self.goal_radius, d_pos, self.position_scale)
        p_rot = self._logistic(self.goal_angle, d_rot, self.orientation_scale)
        return p_pos * p_rot

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        d_pos = self._position_distance(obs)
        d_rot = self._orientation_distance(obs)
        return (d_pos is not None and d_rot is not None
                and d_pos <= self.goal_radius and d_rot <= self.goal_angle)

    # reward() is intentionally NOT overridden -- SuccessReward's default (dense,
    # == success_probability()) is exactly what this task wants; see the module
    # docstring for why that's the whole point of ReachPoseEnv vs. ReachEnv.
