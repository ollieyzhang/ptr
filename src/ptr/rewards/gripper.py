"""Gripper-close (grasp-engaged) detection.

All mmt_zebase grippers expose a single gripper-joint position scalar in the raw
receive_status() dict (``{left,right}_gripper_position``), so one detector covers
every gripper — only the decision rule differs:

  - Robotiq / jaw grippers: the fingers stall at the object's width, so a
    successful grasp lands the opening in a band between fully-open and
    fully-closed → ``closed_range=(lo, hi)``.
  - Magnetic gripper (tzkm/tzkmc): the magnet is modeled as a *virtual* revolute
    joint (``{arm}_gripper_joint``, range ``[0, 1.571]`` rad) with magnet ON at
    ``min`` (≈0) and OFF at ``max`` (≈π/2). There is no physical finger; the
    joint angle just encodes magnet state → engaged when the position is below a
    small cutoff → ``closed_below=<cutoff>``.

The reward (e.g. ``PickSuccessClassifier``) injects a detector and calls
``is_closed(obs, arm)``, staying gripper-agnostic.

Semantics: ``is_closed`` is a hard condition (AND'd with the force check), so on
missing data it returns ``False`` ("no evidence of a grasp") rather than
silently passing.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

__all__ = ["GripperCloseDetector", "GripperPositionDetector"]


class GripperCloseDetector(ABC):
    """Maps an observation to whether the gripper is closed on an object."""

    def reset(self, obs: dict | None = None, arm: str = "right") -> None:
        """Reset per-episode state. Default: no-op (position detectors are stateless)."""

    @abstractmethod
    def is_closed(self, obs: dict, arm: str = "right") -> bool:
        """Return True iff the gripper is holding an object. False if unknown."""


class GripperPositionDetector(GripperCloseDetector):
    """Gripper-close from the single scalar ``obs["{arm}_gripper_position"]`` (raw status).

    Configure with exactly one rule:
      - ``closed_range=(lo, hi)`` — closed when ``lo <= pos <= hi`` (Robotiq/jaw).
      - ``closed_below=x``        — closed when ``pos <= x`` (magnetic: near min≈0).
      - ``closed_above=x``        — closed when ``pos >= x`` (opposite convention).

    Prefer the ``robotiq`` / ``magnetic`` classmethods for readable call sites.
    Calibrate the bounds to your gripper's units/convention.
    """

    def __init__(
        self,
        closed_range: tuple[float, float] | None = None,
        closed_below: float | None = None,
        closed_above: float | None = None,
    ):
        rules = [closed_range, closed_below, closed_above]
        if sum(r is not None for r in rules) != 1:
            raise ValueError(
                "specify exactly one of closed_range / closed_below / closed_above"
            )
        if closed_range is not None:
            lo, hi = closed_range
            if lo > hi:
                raise ValueError(f"closed_range lo>hi: {closed_range}")
            closed_range = (float(lo), float(hi))
        self.closed_range = closed_range
        self.closed_below = None if closed_below is None else float(closed_below)
        self.closed_above = None if closed_above is None else float(closed_above)
        self._warned = False

    # -- convenience constructors ---------------------------------------------
    @classmethod
    def robotiq(cls, closed_range: tuple[float, float]) -> "GripperPositionDetector":
        """Jaw gripper: opening in ``closed_range`` (fingers stalled on object)."""
        return cls(closed_range=closed_range)

    @classmethod
    def magnetic(cls, closed_below: float = 0.2) -> "GripperPositionDetector":
        """Magnetic gripper: virtual joint near ``min`` (magnet ON ≈ 0 rad)."""
        return cls(closed_below=closed_below)

    # -- interface ------------------------------------------------------------
    def is_closed(self, obs: dict, arm: str = "right") -> bool:
        # obs is the RAW receive_status() dict -> {left,right}_gripper_position.
        pos = obs.get(f"{arm}_gripper_position")
        if pos is None:
            if not self._warned:
                logging.warning("GripperPositionDetector: no gripper[%s] in obs.", arm)
                self._warned = True
            return False
        pos = float(pos)
        if self.closed_range is not None:
            lo, hi = self.closed_range
            return lo <= pos <= hi
        if self.closed_below is not None:
            return pos <= self.closed_below
        return pos >= self.closed_above
