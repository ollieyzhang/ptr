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

Frame: ``fz`` is read in ``gripper_tip_in_chassis``, gravity-aligned when the
base is level (chassis z points up), so ``fz`` ≈ payload weight regardless of
wrist orientation. When the observation carries the 200 Hz wrench buffer
(``(N, 6)``), the per-step value is the mean over the N samples — matching the
training-time 40-sample average; a single ``(6,)`` sample also works until the
buffer is exposed to Python (see docs/mmt_zebase_online_rl_main.md TODO).
"""
from __future__ import annotations

import logging
import math
import pickle
import sys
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

        self._baseline: float | None = None
        self._model = None
        if mode == "learned":
            self._load_model(model_path)

    # -- SuccessReward interface ----------------------------------------------
    def reset(self, obs: dict | None = None) -> None:
        """Capture the post-tare baseline vertical force ``fz`` for this episode."""
        self._baseline = self._force_z(obs) if obs is not None else None
        if self.gripper_detector is not None:
            self.gripper_detector.reset(obs, self.arm)

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        # This state-based estimator reads only the observation (force-torque +
        # gripper); ``action`` is accepted for interface parity and ignored.
        if self.mode == "learned":
            return self._success_prob_learned(obs)
        return self._success_prob_heuristic(obs)

    # -- Shared feature extraction --------------------------------------------
    def _wrench(self, obs: dict) -> np.ndarray | None:
        """The grasp arm's mean 6-vector [fx, fy, fz, tx, ty, tz] in the frame.

        Accepts either a single ``(6,)`` sample or a ``(N, 6)`` 200 Hz buffer;
        a buffer is averaged over its N samples (matching the training-time
        40-sample mean).
        """
        w = obs.get("wrench", {}).get(self.frame, {}).get(self.arm)
        if w is None:
            return None
        w = np.asarray(w, dtype=np.float32)
        if w.ndim == 2:                 # (N, 6) buffer -> mean over samples
            w = w.mean(axis=0)
        return w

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
        pos = obs.get("gripper", {}).get(self.arm)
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
