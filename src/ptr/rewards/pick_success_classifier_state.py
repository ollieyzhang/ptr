"""Pick-task success reward from gripper state + arm force-torque.

State-based (proprioceptive) estimator of ``P(grasp success)``. Under
quasi-static manipulation a tared F/T sensor reads only the payload weight
during a free-space hold, and that weight acts purely along gravity — so the
grasp condition is the **vertical (z) force** in a gravity-aligned frame
exceeding a threshold, not the full force magnitude ``|F|`` (which also picks up
lateral contact/friction forces that are not weight). Two estimators sit behind
the same :class:`SuccessReward` interface:

  - ``"heuristic"`` (default): a smooth logistic on the gravity-direction force
    ``fz`` (optionally with a baseline subtracted and a gripper-closed gate).
    No training data needed.
  - ``"learned"``: an offline-trained classifier loaded from disk that consumes
    the same state features.

Input: the RAW ``receive_status()`` dict. ``fz`` is read from
``wrench_at_gripper_tip_in_chassis`` (a ``(2, 6)`` array; the grasp arm's row is
selected), gravity-aligned when the base is level (chassis z up), so ``fz`` ≈
payload weight regardless of wrist orientation.
"""
from __future__ import annotations

import logging
import math
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when this file is run/loaded outside the trainer.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.base import SuccessReward
from src.ptr.rewards.gripper import GripperCloseDetector

# Index of the gravity/vertical axis in a [fx, fy, fz, tx, ty, tz] wrench, when
# expressed in a gravity-aligned frame (chassis z up). fz is force index 2.
GRAVITY_AXIS = 2

# Map the reward's ``frame`` name to the raw receive_status() wrench key. Each is a
# (2, 6) array: row 0 = left arm, row 1 = right arm.
FRAME_KEYS = {
    "sensor": "wrench",
    "gripper_tip": "wrench_at_gripper_tip",
    "gripper_tip_in_chassis": "wrench_at_gripper_tip_in_chassis",
}
ARM_ROW = {"left": 0, "right": 1}


class PickSuccessClassifier(SuccessReward):
    """Grasp-success probability from the grasp arm's force-torque + gripper.

    Args:
        arm: Grasp arm, "left" or "right".
        frame: Wrench frame to read. Must be gravity-aligned so that axis z is
            vertical ("gripper_tip_in_chassis" is, when the base is level).
        force_threshold: vertical force ``|fz|`` (N) at the logistic midpoint —
            the payload weight above which a grasp is judged successful
            (p = 0.5 there).
        force_scale: Logistic width (N); smaller = sharper decision.
        gripper_detector: gripper-close condition (a :class:`GripperCloseDetector`,
            e.g. ``GripperPositionDetector.robotiq((lo, hi))`` or
            ``GripperPositionDetector.magnetic(closed_below=0.2)``). When set,
            success is gated on it (AND with the force check). ``None`` disables
            the gate (force-only).
        subtract_baseline: If True, subtract the per-episode baseline ``fz``
            captured at :meth:`reset` (residual tare/tool weight) before scoring.
        mode: "heuristic" or "learned".
        model_path: Path to the offline classifier (required for mode="learned").
    """

    def __init__(
        self,
        arm: str = "right",
        frame: str = "gripper_tip_in_chassis",
        force_threshold: float = 3.0,
        force_scale: float = 1.0,
        gripper_detector: GripperCloseDetector | None = None,
        subtract_baseline: bool = True,
        mode: str = "heuristic",
        model_path: str | None = None,
        success_prob_threshold: float = 0.8,
        success_window: int = 5,
    ):
        if mode not in ("heuristic", "learned"):
            raise ValueError(f"mode must be 'heuristic' or 'learned', got {mode!r}")
        self.arm = arm
        self.frame = frame
        self.force_threshold = force_threshold
        self.force_scale = force_scale
        self.gripper_detector = gripper_detector
        self.subtract_baseline = subtract_baseline
        self.mode = mode
        self.model_path = model_path
        # Sustained-grasp success: P(success) must stay above success_prob_threshold for
        # success_window consecutive steps (default 0.8 for 5 steps = 1 s at 5 Hz control).
        self.success_prob_threshold = success_prob_threshold
        self.success_window = success_window
        self._prob_history: deque[float] = deque(maxlen=success_window)

        self._baseline: float | None = None
        self._model = None
        if mode == "learned":
            self._load_model(model_path)

    # -- SuccessReward interface ----------------------------------------------
    def reset(self, obs: dict | None = None) -> None:
        """Capture the post-tare baseline vertical force ``fz`` and clear the success
        window for this episode."""
        self._baseline = self._force_z(obs) if obs is not None else None
        self._prob_history.clear()
        if self.gripper_detector is not None:
            self.gripper_detector.reset(obs, self.arm)

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        """Sustained-grasp success: True once ``P(success)`` has stayed above
        ``success_prob_threshold`` for the last ``success_window`` steps (default 0.8 for
        5 steps = 1 s at 5 Hz). A momentary spike does not count — the grasp must hold.

        Stateful: call once per step (``MmtOnlineRlEnv._compute_terminated`` does), and
        reset the window each episode via :meth:`reset`.
        """
        self._prob_history.append(self.success_probability(obs, action))
        return (len(self._prob_history) == self.success_window
                and all(p >= self.success_prob_threshold for p in self._prob_history))

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        # This state-based estimator reads only the observation (force-torque +
        # gripper); ``action`` is accepted for interface parity and ignored.
        if self.mode == "learned":
            return self._success_prob_learned(obs)
        return self._success_prob_heuristic(obs)

    # -- Shared feature extraction --------------------------------------------
    def _wrench(self, obs: dict) -> np.ndarray | None:
        """The grasp arm's 6-vector [fx, fy, fz, tx, ty, tz] in ``self.frame``, from
        the RAW receive_status() dict.

        Reads the (2, 6) single-sample wrench for ``self.frame`` (row 0 = left,
        1 = right) and returns the grasp arm's row. (For a 40-sample mean, feed the
        arm buffer key ``"<arm>_arm_wrench_buffer"`` — sensor frame — instead.)
        """
        arr = obs.get(FRAME_KEYS.get(self.frame, self.frame))
        if arr is None:
            return None
        arr = np.asarray(arr, dtype=np.float32).reshape(-1, 6)   # (2,6) frame sample or (N,6)
        if arr.shape[0] == 2:                    # (2,6): pick the grasp arm's row
            return arr[ARM_ROW.get(self.arm, 1)]
        return arr.mean(axis=0)                  # (N,6) buffer / (1,6) -> mean

    def _force_z(self, obs: dict) -> float | None:
        """Gravity-direction (vertical) force, buffer-averaged; ``None`` if absent."""
        w = self._wrench(obs)
        return None if w is None else float(w[GRAVITY_AXIS])

    def _gripper_gate(self, obs: dict) -> float:
        """1.0 if the gripper is closed on an object (per the detector), else 0.0.

        No detector configured -> no gate (1.0), i.e. force-only success.
        """
        if self.gripper_detector is None:
            return 1.0
        return 1.0 if self.gripper_detector.is_closed(obs, self.arm) else 0.0

    # -- Heuristic estimator ---------------------------------------------------
    def _success_prob_heuristic(self, obs: dict) -> float:
        fz = self._force_z(obs)
        if fz is None:
            return 0.0
        if self.subtract_baseline and self._baseline is not None:
            fz = fz - self._baseline
        # Payload weight along gravity; |.| is sign-convention agnostic (a held
        # object may read +z or -z depending on the sensor axis direction).
        load = abs(fz)
        logit = (load - self.force_threshold) / max(self.force_scale, 1e-6)
        prob = 1.0 / (1.0 + math.exp(-logit))
        return prob * self._gripper_gate(obs)

    # -- Learned estimator -----------------------------------------------------
    def _features(self, obs: dict) -> np.ndarray:
        """State feature vector for the learned classifier: wrench(6) + gripper(1)."""
        w = self._wrench(obs)
        wrench = np.zeros(6, dtype=np.float32) if w is None else w
        pos = obs.get(f"{self.arm}_gripper_position")   # raw receive_status() key
        gripper = np.float32(0.0 if pos is None else pos)
        return np.concatenate([wrench, [gripper]]).astype(np.float32)

    def _load_model(self, model_path: str | None) -> None:
        """Load an offline classifier exposing ``predict_proba`` (e.g. sklearn).

        Swap this for the StatefulGRU loader (``infer.load_model_and_scaler``)
        if you deploy the temporal insertion-style model instead.
        """
        if not model_path:
            raise ValueError("model_path is required for mode='learned'.")
        with open(model_path, "rb") as fh:
            self._model = pickle.load(fh)
        logging.info("Loaded pick success classifier from %s", model_path)

    def _success_prob_learned(self, obs: dict) -> float:
        if self._model is None:
            raise RuntimeError("Learned model not loaded; call _load_model first.")
        feats = self._features(obs)[None, :]  # (1, D)
        proba = self._model.predict_proba(feats)[0]
        # Assume class 1 == success for a binary classifier.
        return float(proba[1] if len(proba) > 1 else proba[0])
