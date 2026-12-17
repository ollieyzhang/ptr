#!/usr/bin/env python3
"""Place-task reward from the pose + vision + F/T StatefulGRU (vision_ft_gru.py), run live.

The online counterpart of ``VisionFtGruPredictor.score_episode``: every control step it builds
the same features the run was trained on -- gripper-tip twist (finite difference of consecutive
poses), the 40 x 6 gripper-tip wrench window (causal high-pass), the pose in the EEF-target frame
and the frozen ResNet18 features of the cropped head / left wrist / right wrist frames -- and
steps the GRU once. The model has one output per hole (A, B).

Success and reward are deliberately different signals:
  * success (``is_success``, ends the episode): ``min(A, B)`` stays >= ``success_prob_threshold``
    for ``success_window`` consecutive steps (5 steps = 1 s at 5 Hz), i.e. BOTH holes are in;
  * reward (``reward``): ``mean(A, B)`` every step in "dense_mean" mode, so seating one hole
    already pays about 0.5; "sparse" pays 1.0 on the step success trips and 0.0 otherwise.
Both are 0.0 for ``grace_period_seconds`` after reset() (the model still runs, only the output is
masked -- same reason as PlaceSuccessClassifier).

The status -> feature conversion borrows PlaceSuccessClassifier's helpers (same frames, same
finite difference), so it matches the F/T-only reward exactly.
"""
from __future__ import annotations

import logging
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

from src.ptr.envs.mmt_online_rl_env import _compose_rpy_poses
from src.ptr.rewards.base import SuccessReward
from src.ptr.rewards.place.insertion_gru import WRENCH_SAMPLES_PER_STEP
from src.ptr.rewards.place.place_success_classifier_state import PlaceSuccessClassifier
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

REWARD_MODES = ("dense_mean", "sparse")


class PlaceFusionSuccessClassifier(SuccessReward):
    """Live pose + vision + F/T reward (see module docstring).

    Args:
        run_dir: a vision_ft_gru.py ``train-final`` run folder (model_final.pt, scaler.pkl,
            config.json) -- the crop boxes and the encoder come from its config.json.
        arm: grasp arm, "left" or "right".
        device: torch device. "cpu" on the robot: its JAX is the CPU build, and a torch GPU would
            not be shared cleanly with it.
        num_threads: torch CPU threads (None = leave torch's default). The encoder runs on the
            control thread, so keep it well below the core count.
        success_prob_threshold / success_window: the sustained ``min`` over holes rule.
        grace_period_seconds: output masked to 0 for this long after reset().
        reward_mode: "dense_mean" (mean over holes every step) | "sparse".
        target_pose_fn: ``status -> eef_target_T_chassis | None`` (the env's
            ``_eef_target_T_chassis``); required when the run uses the relative pose.
        policy_vision_run_dir: only for a frozen-attention run (config.json encoder "resnet18-layer3", see vision_ft_attn_resnet.py): a legacy vision_ft_gru.py run folder whose
            ResNet18 global features keep feeding the policy (``encode_vision``), so a changed reward model does not change the policy's vision input. None = the run's own
            attended vectors (512-d) are the policy features.
        policy_pool: "torch" | "jax" -- which implementation of the frozen attention makes those attended vectors (frozen-attention runs only; "jax" = the Flax copy of
            jax_attention_pool.py, same weights, so the policy can later train it). The reward's own GRU always uses the torch pool.
    """

    # Same frames and finite difference as the F/T-only reward -- these only read self.arm and
    # self._prev_gripper_tip_pose, so they work unchanged here.
    _gripper_tip_pose = PlaceSuccessClassifier._gripper_tip_pose
    gripper_tip_twist = PlaceSuccessClassifier.gripper_tip_twist
    gripper_tip_wrench_buffer = PlaceSuccessClassifier.gripper_tip_wrench_buffer

    def __init__(
        self,
        run_dir: str | Path,
        arm: str = "right",
        device: str = "cpu",
        num_threads: int | None = 4,
        success_prob_threshold: float = 0.85,
        success_window: int = 5,
        grace_period_seconds: float = 1.0,
        reward_mode: str = "dense_mean",
        target_pose_fn: Optional[Callable[[dict], Optional[np.ndarray]]] = None,
        policy_vision_run_dir: str | Path | None = None,
        policy_pool: str = "torch",
    ):
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {reward_mode!r}")
        run_dir = Path(run_dir)
        # Two kinds of run folder: a vision_ft_gru.py ``train-final`` run (model_final.pt, pose + ResNet18 global features + F/T), or a frozen-attention run
        # (config.json with encoder "resnet18-layer3": per-hole crop / camera / weights, see vision_ft_attn_resnet.py).
        new_style = False
        if (run_dir / "config.json").exists():
            import json
            new_style = json.loads((run_dir / "config.json").read_text()).get("encoder") == "resnet18-layer3"
        from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor, is_ft_hole_run
        ft_hole = is_ft_hole_run(run_dir)       # third kind: F/T-only per-hole GRU (no camera input), same live rule and dashboard
        if not new_style and not ft_hole and not (run_dir / "model_final.pt").exists():
            raise FileNotFoundError(f"PlaceFusionSuccessClassifier run not found: {run_dir}")
        if num_threads:
            torch.set_num_threads(num_threads)
        self.arm = arm
        self.reward_mode = reward_mode
        self.success_prob_threshold = success_prob_threshold
        self.success_window = success_window
        self.grace_period_seconds = grace_period_seconds
        if ft_hole:
            self._predictor = FtHoleGruPredictor(run_dir, device=device)
        elif new_style:
            from src.ptr.rewards.place.vision_ft_attn_resnet import AttnFtResnetPredictor
            self._predictor = AttnFtResnetPredictor(run_dir, device=device, policy_vision_run_dir=policy_vision_run_dir, policy_pool=policy_pool)
        else:
            self._predictor = VisionFtGruPredictor(run_dir, device=device)
        self.hole_names = list(self._predictor.hole_names)
        if self._predictor.use_pose and target_pose_fn is None:
            raise ValueError(f"{run_dir} uses the relative pose -- target_pose_fn must be passed.")
        self._target_pose_fn = target_pose_fn

        self._prev_gripper_tip_pose: np.ndarray | None = None
        self._prev_timestamp: int | None = None
        self._reset_timestamp: int | None = None
        # MmtOnlineRlEnv calls reward() and is_success() on the same status each step, and the GRU
        # advances on every update(), so the model must run once per timestamp (as in
        # PlaceSuccessClassifier).
        self._last_timestamp_computed: int | None = None
        self._last_hole_probs = np.zeros(len(self.hole_names), np.float32)
        self._prob_history: deque[float] = deque(maxlen=success_window)
        self._last_is_success_timestamp: int | None = None
        self._last_is_success = False
        self._warned_wrench_len = False
        # One ResNet pass per timestamp, shared by the reward and the policy state (encode_vision).
        self._vision_timestamp: int | None = None
        self._vision_feat: np.ndarray | None = None
        # Inputs behind the last probability, for a caller (e.g. a live viewer) to inspect.
        self._last_twist: np.ndarray | None = None
        self._last_wrench_buf: np.ndarray | None = None
        self._last_pose: np.ndarray | None = None

    # -- SuccessReward interface ----------------------------------------------
    def reset(self, obs: dict | None = None) -> None:
        """Clear the per-episode state: pose/timestamp history, the GRU hidden state, the wrench
        high-pass baseline, the held camera features and the success window."""
        self._prev_gripper_tip_pose = None
        self._prev_timestamp = None
        self._last_timestamp_computed = None
        self._last_hole_probs = np.zeros(len(self.hole_names), np.float32)
        self._prob_history.clear()
        self._predictor.reset()
        self._reset_timestamp = obs.get("timestamp") if obs is not None else None
        self._last_is_success_timestamp = None
        self._last_is_success = False
        self._vision_timestamp = None
        self._vision_feat = None
        self._last_twist = self._last_wrench_buf = self._last_pose = None

    def hole_probabilities(self, obs: dict) -> np.ndarray:
        """``(K,)`` per-hole P(placed) for this step (0 during the grace period or while an input
        is missing). Steps the model once per timestamp."""
        timestamp = obs.get("timestamp")
        if timestamp is not None and timestamp == self._last_timestamp_computed:
            return self._last_hole_probs

        dt = None
        if timestamp is not None and self._prev_timestamp is not None:
            dt = (timestamp - self._prev_timestamp) * 1e-9   # ns -> s
        self._prev_timestamp = timestamp

        # None on the first step after reset (no previous pose): feed a zero twist, as the
        # training features do for tick 0.
        twist = self.gripper_tip_twist(obs, dt if dt and dt > 0 else 1.0)
        if twist is None:
            twist = np.zeros(6, np.float32)
        wrench = self._wrench_window(obs)
        pose, pose_ready = None, True
        if self._predictor.use_pose:
            pose_ready = False
            eef_target_T_chassis = self._target_pose_fn(obs)
            tip_pose = self._gripper_tip_pose(obs)
            if eef_target_T_chassis is not None and tip_pose is not None:
                pose = _compose_rpy_poses(eef_target_T_chassis, tip_pose)
                pose_ready = True
        vision = self.encode_vision(obs)
        self._last_twist, self._last_wrench_buf, self._last_pose = twist, wrench, pose

        probs = np.zeros(len(self.hole_names), np.float32)
        if wrench is not None and pose_ready and vision is not None:
            probs = self._predictor.update(twist, wrench, pose, vision)
        if (self._reset_timestamp is not None and timestamp is not None
                and (timestamp - self._reset_timestamp) * 1e-9 < self.grace_period_seconds):
            probs = np.zeros_like(probs)   # grace period: mask the output, not the model's update

        if timestamp is not None:
            self._last_timestamp_computed = timestamp
        self._last_hole_probs = probs
        return probs

    @property
    def vision_dim(self) -> int:
        """Length of encode_vision()'s output: cameras x encoder feature size."""
        return len(self._predictor.cameras) * self._predictor.encoder.output_dim

    def encode_vision(self, obs: dict) -> np.ndarray | None:
        """The frozen ResNet features of this status's cropped camera frames, ``(vision_dim,)``
        (None until every camera has been seen once). Memoized per timestamp: the policy's state
        and the reward both call it on the same status, and the ResNet (~30 ms) runs only once."""
        timestamp = obs.get("timestamp")
        if timestamp is not None and timestamp == self._vision_timestamp:
            return self._vision_feat
        feat = self._predictor.encode_frames(
            {cam: obs.get(cam) for cam in self._predictor.cameras})
        if timestamp is not None:
            self._vision_timestamp = timestamp
        self._vision_feat = feat
        return feat

    def encode_tokens(self, obs: dict) -> dict | None:
        """The ResNet18 layer3 token grids of this status, ``{hole: (N, 256) float16}`` (frozen-attention runs only). Same memoized ResNet pass as encode_vision (it is run first), so the policy's tokens and
        the reward's input come from one forward pass. None until every camera has been seen once."""
        if self.encode_vision(obs) is None:
            return None
        return self._predictor.last_tokens()

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        """P(all holes placed): the minimum over the per-hole outputs."""
        return float(self.hole_probabilities(obs).min())

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        """True once min over holes has stayed >= success_prob_threshold for success_window steps.
        Stateful: once per step (memoized per timestamp), cleared by reset()."""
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
        """"dense_mean": mean over the holes' P(placed); "sparse": 1.0 on the step is_success()
        trips, else 0.0. NOT the success rule's own min -- see the module docstring."""
        if self.reward_mode == "sparse":
            return 1.0 if self.is_success(obs, action) else 0.0
        return float(self.hole_probabilities(obs).mean())

    # -- inputs ------------------------------------------------------------------
    def _wrench_window(self, obs: dict) -> np.ndarray | None:
        """The gripper-tip wrench window as exactly WRENCH_SAMPLES_PER_STEP rows (the last ones;
        padded in front with the first row if the buffer is short). None if unavailable."""
        buf = self.gripper_tip_wrench_buffer(obs)
        if buf is None:
            return None
        n = WRENCH_SAMPLES_PER_STEP
        if buf.shape[0] != n:
            if not self._warned_wrench_len:
                logging.warning("wrench buffer has %d samples, the model expects %d -- %s.",
                                buf.shape[0], n, "using the last ones" if buf.shape[0] > n
                                else "padding the front with the first sample")
                self._warned_wrench_len = True
            buf = buf[-n:] if buf.shape[0] > n else np.concatenate(
                [np.repeat(buf[:1], n - buf.shape[0], axis=0), buf])
        return buf
