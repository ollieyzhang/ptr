#!/usr/bin/env python3
"""Place-task success reward: StatefulGRU insertion-detection classifier.

Reuses the trained state-based (motion + F/T) success classifier as the
place-success signal. Both training and inference use ``insertion_gru.py``'s
self-contained place-task implementation, with no runtime dependency on
``libs/insertion_detection`` (see ``docs/reward_classifier_main.md`` and
``docs/reward_classifier_state_based.md``). It feeds the gripper-tip-frame
twist + wrench window (see gripper_tip_twist/gripper_tip_wrench_buffer) into
the pretrained StatefulGRU every step and reads back P(success at time t). Sustained-success
semantics mirror PickSuccessClassifier: termination requires success_window
(default 5) consecutive steps with P(success) >= success_prob_threshold
(default 0.8). reward_mode (see PlaceRewardConfig.reward_mode) selects what
reward() actually returns: "sparse" (default) -- 1.0 on the same sustained-
success step that ends the episode, 0.0 otherwise; "dense" -- the raw
per-step P(success) at every step (see PlaceSuccessClassifier.reward()).
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

# Make ``src.ptr...`` importable when this file is run/loaded outside the trainer.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.envs.mmt_online_rl_env import (
    STATE_POSE_ROWS, ZZK_STATE_COLS, ZZK_STATE_ROWS, _compose_rpy_poses,
)
from src.ptr.rewards.base import SuccessReward
from src.ptr.rewards.utils import finite_diff_twist, wrench_sensor_to_gripper_tip

# The trained deployment checkpoint the place_small task uses (see
# data/place_<size>/runs/<exp>_<timestamp>/{model_final.pt,scaler.pkl,config.json},
# written by src/ptr/utils/assembly_reward_train_eval.sh's "[2] TRAIN FINAL" mode).
# Keep in sync with PlaceRewardConfig.checkpoint_path in config/place_small_config.py.
# Pass checkpoint_path=... to PlaceSuccessClassifier to use a different one.
DEFAULT_CHECKPOINT = (
    _REPO_ROOT / "data" / "place_small" / "runs"
    / "stateful_gru_wrench_enc_20260910_112245" / "model_final.pt"
)


class PlaceSuccessClassifier(SuccessReward):
    """Place-success reward: the pretrained StatefulGRU insertion-detection
    classifier, fed gripper-tip-frame twist + wrench (see module docstring).

    Args:
        arm: Grasp arm, "left" or "right".
        checkpoint_path: Path to model_final.pt (a FILE; its config.json and
            scaler.pkl are read from the same directory). Defaults to
            DEFAULT_CHECKPOINT.
        device: torch device string. "cpu" by default -- this reward is tiny;
            GPU stays JAX's (matches pyproject.toml's own torch comment).
        success_prob_threshold: sustained-success P(success) cutoff (0.8, same
            as PickSuccessClassifier).
        success_window: consecutive steps required above threshold (5 steps =
            1s at 5 Hz, same as PickSuccessClassifier).
        reward_mode: "sparse" (default) -- reward() returns 1.0 on the same
            sustained-success step that is_success() trips, 0.0 otherwise.
            "dense" -- reward() returns the raw per-step success_probability()
            instead (the original behavior). See PlaceRewardConfig.reward_mode.
        target_pose_fn: REQUIRED iff the loaded checkpoint has use_pose=True
            (see InsertionGruPredictor.use_pose) -- a callable
            ``status -> eef_target_T_chassis | None`` (same signature/
            semantics as each place env's own ``_eef_target_T_chassis``,
            e.g. mmt_online_rl_place_middle_env.py's, which env construction
            sites pass straight through). Returns None when the Δ-correction
            isn't valid yet (mobile-base calibration not done this episode) --
            success_probability() then returns 0.0 for that step rather than
            feeding a meaningless pose, same fail-safe convention as a
            missing twist/wrench. Ignored (must stay None) for a checkpoint
            with use_pose=False.
    """

    def __init__(
        self,
        arm: str = "right",
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        success_prob_threshold: float = 0.8,
        success_window: int = 5,
        grace_period_seconds: float = 1.0,
        reward_mode: str = "sparse",
        target_pose_fn: Optional[Callable[[dict], Optional[np.ndarray]]] = None,
    ):
        if reward_mode not in ("sparse", "dense"):
            raise ValueError(f"reward_mode must be sparse|dense, got {reward_mode!r}")
        self.reward_mode = reward_mode
        # TODO[rl-agent]: mmt_online_rl.py --single_process puts JAX (GPU, the
        # agent/learner) and this class's torch model in the SAME process.
        # torch has no CUDA libs here (pyproject.toml pins the CPU-only wheel),
        # so no CUDA-context conflict, but the two frameworks' bundled OpenMP
        # runtimes (libiomp5/libomp) can occasionally double-init and crash. If
        # --single_process crashes in a way that looks OpenMP-related, first
        # try KMP_DUPLICATE_LIB_OK=TRUE or torch.set_num_threads(1) as a
        # 5-minute diagnostic. If that's not it (or recurs), the real fix is
        # porting StatefulGRU + WrenchEncoder (insertion_gru.py) to Flax/JAX
        # and loading the trained torch weights into it -- watch PyTorch GRU's
        # stacked reset/update/new gate order vs. flax.linen.GRUCell's, they
        # may not match.
        from src.ptr.rewards.place.insertion_gru import InsertionGruPredictor

        self.arm = arm
        self._prev_gripper_tip_pose: np.ndarray | None = None
        self._prev_timestamp: int | None = None
        # Memoizes success_probability() per timestamp: MmtOnlineRlEnv calls it
        # twice a step (once via reward(), once via is_success()) -- fine for a
        # stateless heuristic like PickSuccessClassifier, but the GRU's hidden
        # state advances on every InsertionGruPredictor.update() call, so
        # calling it twice per step would silently double-step (and desync)
        # the model.
        self._last_timestamp_computed: int | None = None
        self._last_probability: float = 0.0
        # Diagnostic snapshot of the inputs behind _last_probability -- lets a
        # caller (e.g. tests/1test_success_reward.py) inspect what was actually
        # fed to the model without calling gripper_tip_twist()/
        # gripper_tip_wrench_buffer() again, which would double-advance the
        # twist's pose-history state.
        self._last_twist: np.ndarray | None = None
        self._last_wrench_buf: np.ndarray | None = None
        self._last_pose: np.ndarray | None = None

        self.success_prob_threshold = success_prob_threshold
        self.success_window = success_window
        self._prob_history: deque[float] = deque(maxlen=success_window)
        # Memoizes is_success() per obs["timestamp"], same rationale as
        # _last_timestamp_computed above: in "sparse" reward_mode, reward()
        # calls is_success() itself, and MmtOnlineRlEnv._compute_terminated()
        # calls it again right after on the SAME status -- without this cache,
        # that second call would append success_probability() a second time
        # into _prob_history and silently halve success_window's real-time
        # meaning (2 appends per control tick instead of 1).
        self._last_is_success_timestamp: int | None = None
        self._last_is_success: bool = False

        # Grace period: see PlaceRewardConfig.grace_period_seconds for why this
        # exists. _reset_timestamp anchors "how long since reset()" -- None
        # until the first reset() with a real obs, so a construction-time
        # success_probability() call (shouldn't happen, but be safe) isn't
        # masked against a start time that was never actually set.
        self.grace_period_seconds = grace_period_seconds
        self._reset_timestamp: int | None = None

        checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"PlaceSuccessClassifier checkpoint not found: {checkpoint_path}")
        self._device = torch.device(device)
        self._predictor = InsertionGruPredictor(checkpoint_path, self._device)
        if self._predictor.use_pose and target_pose_fn is None:
            raise ValueError(
                f"{checkpoint_path} was trained with use_pose=True -- "
                "target_pose_fn must be passed.")
        if not self._predictor.use_pose and target_pose_fn is not None:
            raise ValueError(
                f"{checkpoint_path} was trained with use_pose=False -- "
                "target_pose_fn was passed but can't be used.")
        self._target_pose_fn = target_pose_fn

    # -- SuccessReward interface ----------------------------------------------
    def reset(self, obs: dict | None = None) -> None:
        """Clear all per-episode state: pose/timestamp history (so
        :meth:`gripper_tip_twist` doesn't diff across an episode boundary),
        the memoized-probability cache, the sustained-success window, AND the
        StatefulGRU's own hidden state + wrench high-pass baseline (forgetting
        to reset hidden state is THE classic streaming-inference bug).

        Also anchors the grace period (see PlaceRewardConfig.grace_period_seconds)
        at this episode's start timestamp, if ``obs`` has one."""
        self._prev_gripper_tip_pose = None
        self._prev_timestamp = None
        self._last_timestamp_computed = None
        self._last_probability = 0.0
        self._last_twist = None
        self._last_wrench_buf = None
        self._last_pose = None
        self._prob_history.clear()
        self._predictor.reset()
        self._reset_timestamp = obs.get("timestamp") if obs is not None else None
        self._last_is_success_timestamp = None
        self._last_is_success = False

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        """Sustained-success: True once P(success) has stayed above
        success_prob_threshold for the last success_window steps (default 0.8
        for 5 steps = 1s at 5Hz) -- mirrors PickSuccessClassifier exactly. A
        momentary spike does not count; the placement must hold.

        Stateful: call once per step (MmtOnlineRlEnv._compute_terminated
        does, and reward() also does in "sparse" reward_mode -- see its
        docstring), and reset() clears the window each episode.

        Memoized per obs["timestamp"] so a second call this same step (see
        reward()) doesn't double-append to _prob_history.
        """
        timestamp = obs.get("timestamp")
        if timestamp is not None and timestamp == self._last_is_success_timestamp:
            return self._last_is_success

        self._prob_history.append(self.success_probability(obs, action))
        result = (len(self._prob_history) == self.success_window
                  and all(p >= self.success_prob_threshold for p in self._prob_history))

        if timestamp is not None:
            self._last_is_success_timestamp = timestamp
        self._last_is_success = result
        return result

    def reward(self, obs: dict, action: dict | None = None) -> float:
        """"sparse" reward_mode (default): 1.0 on the step is_success() first
        trips (sustained placement, see that method), 0.0 every other step --
        overrides SuccessReward.reward()'s dense default. "dense": the raw
        per-step success_probability() instead (the original behavior, kept
        for comparison/ablation). See PlaceRewardConfig.reward_mode."""
        if self.reward_mode == "dense":
            return self.success_probability(obs, action)
        return 1.0 if self.is_success(obs, action) else 0.0

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        """P(placed at time t) from the pretrained StatefulGRU, fed the
        gripper-tip-frame twist + wrench window every step (see module
        docstring), PLUS the chassis-frame EEF pose (target-relative, via
        target_pose_fn) iff this checkpoint has use_pose=True. 0.0 whenever
        any required input isn't ready yet -- the first step after reset()
        (no previous pose for the twist diff), the wrench buffer /
        gripper_tip_T_{arm}_arm_force_sensor pose missing from ``obs`` this
        step, or (use_pose checkpoints only) target_pose_fn returning None
        because mobile-base calibration isn't valid yet this episode -- OR
        during the grace_period_seconds window right after reset() (see
        PlaceRewardConfig.grace_period_seconds): the
        checkpoint's training data is dominated by resetting/displacement
        frames rather than genuine placement/insertion frames, so a quiet,
        just-settled start reads as spuriously high P(success) before real
        in-episode evidence overrides that prior. The model still runs and
        updates its hidden state normally during this window -- only the
        RETURNED value is masked -- so it's exactly caught up the instant the
        window ends, not restarted.

        Memoized per ``obs["timestamp"]`` -- see the note on
        ``_last_timestamp_computed`` in :meth:`__init__` for why re-calling
        this within the same step must NOT re-step the model.
        """
        timestamp = obs.get("timestamp")
        if timestamp is not None and timestamp == self._last_timestamp_computed:
            return self._last_probability

        dt = None
        if timestamp is not None and self._prev_timestamp is not None:
            dt = (timestamp - self._prev_timestamp) * 1e-9   # ns -> s
        self._prev_timestamp = timestamp

        # dt only matters once self._prev_gripper_tip_pose is set (i.e. not the
        # first call after reset); the 1.0 fallback just guards a missing
        # timestamp mid-episode, which shouldn't happen in practice.
        twist = self.gripper_tip_twist(obs, dt if dt and dt > 0 else 1.0)
        wrench_buf = self.gripper_tip_wrench_buffer(obs)
        self._last_twist = twist
        self._last_wrench_buf = wrench_buf

        pose = None
        pose_ready = True
        if self._predictor.use_pose:
            pose_ready = False
            eef_target_T_chassis = self._target_pose_fn(obs)
            gripper_tip_pose = self._gripper_tip_pose(obs)
            if eef_target_T_chassis is not None and gripper_tip_pose is not None:
                pose = _compose_rpy_poses(eef_target_T_chassis, gripper_tip_pose)
                pose_ready = True
        self._last_pose = pose

        probability = 0.0
        if twist is not None and wrench_buf is not None and pose_ready:
            probability = self._predictor.update(twist=twist, wrench=wrench_buf, pose=pose)

        if (self._reset_timestamp is not None and timestamp is not None
                and (timestamp - self._reset_timestamp) * 1e-9 < self.grace_period_seconds):
            probability = 0.0   # grace period: mask the output, not the model's own update above

        if timestamp is not None:
            self._last_timestamp_computed = timestamp
        self._last_probability = probability
        return probability

    # -- Frame helpers (usable now, independent of the undesigned success logic) --
    def _gripper_tip_pose(self, obs: dict) -> np.ndarray | None:
        """chassis_T_{arm}_gripper_tip, (6,) [x, y, z, rx, ry, rz], from the RAW
        receive_status() dict's (11, 6) state matrix -- mirrors
        GoalRegionReward._ee_position, just keeping the full pose (not only
        position) since twist needs the orientation too. None if absent/malformed.
        """
        state = obs.get("state")
        if state is None or getattr(state, "size", 0) == 0:
            return None
        state = np.asarray(state, dtype=np.float32)
        if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
            return None
        row = state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)[
            STATE_POSE_ROWS[f"chassis_T_{self.arm}_gripper_tip"]]
        return row.copy()

    def gripper_tip_twist(self, obs: dict, dt: float) -> np.ndarray | None:
        """Measured EE twist in the GRIPPER-TIP frame, via proper SO(3)
        finite-difference of consecutive chassis_T_{arm}_gripper_tip poses (see
        rewards/utils.py::finite_diff_twist) -- matches insertion_detection's
        arm_action_without_compliance_tcp. Stateful: call once per step, and
        call :meth:`reset` each episode (already wired via the SuccessReward
        interface). Returns None on the first call after reset (no previous
        pose yet) or if the gripper-tip pose is unavailable this step.

        Args:
            dt: seconds between this call and the previous one. insertion_detection
                trained on a 2-output-step lookback (~0.4s @ 5Hz control), not a
                single control step -- pass whatever spacing matches the deployed
                model, not necessarily control_period.
        """
        pose = self._gripper_tip_pose(obs)
        if pose is None:
            return None
        twist = None
        if self._prev_gripper_tip_pose is not None:
            twist = finite_diff_twist(self._prev_gripper_tip_pose, pose, dt)
        self._prev_gripper_tip_pose = pose
        return twist

    def gripper_tip_wrench_buffer(self, obs: dict) -> np.ndarray | None:
        """The {arm}_arm_wrench_buffer (sensor frame, up to 40 x 6 samples at
        200 Hz) transformed into gripper-tip (TCP) frame, matching
        insertion_detection's wrench_at_TCP -- see
        rewards/utils.py::wrench_sensor_to_gripper_tip. Requires
        gripper_tip_T_{arm}_arm_force_sensor (see zzk_api_client.py -- needs the
        mmt_zebase F/T-sensor-pose exposure change, branch "yan"). None if
        either that pose or the wrench buffer is absent/empty.
        """
        buf = obs.get(f"{self.arm}_arm_wrench_buffer")
        pose = obs.get(f"gripper_tip_T_{self.arm}_arm_force_sensor")
        if buf is None or pose is None:
            return None
        buf = np.asarray(buf, np.float32)
        if buf.size == 0:
            return None
        return wrench_sensor_to_gripper_tip(buf, pose)
