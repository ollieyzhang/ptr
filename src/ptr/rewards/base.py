"""Task-agnostic success-reward interface.

Each task defines its own reward by subclassing :class:`SuccessReward`, sharing
this structure so the training loop stays task-agnostic: ``OnlineRLTrainer``
holds a ``SuccessReward`` and calls ``reset()`` / ``reward()`` without knowing
which task it is. A concrete reward estimates ``P(success | obs)`` either with a
heuristic or an offline-learned function.

Observation format: the structured dict produced by
``OnlineRLTrainer.extract_obs_from_zzk_status`` (keys: ``images``, ``cartesian``,
``joints``, ``gripper``, ``wrench``, ``timestamp``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class SuccessReward(ABC):
    """Maps a structured observation to a task success probability.

    Subclasses must implement :meth:`success_probability`. The default
    :meth:`reward` is dense (equals the probability); override it for sparse or
    shaped rewards. Override :meth:`reset` when the estimator is stateful (e.g.
    it captures a per-episode force baseline or runs a temporal filter).
    """

    def reset(self, obs: dict | None = None) -> None:
        """Reset per-episode internal state (baselines, temporal filters).

        Called at the start of each episode. ``obs`` is the first observation
        after the robot reset (e.g. arm homed, gripper open, F/T re-tared), so a
        stateful reward can capture a baseline from it. Default: no-op.
        """

    @abstractmethod
    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        """Return ``P(success | obs, action)`` in ``[0, 1]``.

        ``action`` is the command applied at this step (same format as
        ``OnlineRLTrainer.send_action``); state-only estimators may ignore it.
        """

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        """
        Boolean success by thresholding the probability.
        
        is_success() may not only depends on the predicted probability, 
        users are free to override this function to implement their own success criteria.
        """

    def reward(self, obs: dict, action: dict | None = None) -> float:
        """Scalar reward for ``(obs, action)``.

        Default: dense reward equal to the success probability. Override for a
        sparse terminal reward or a shaped signal (e.g. an action penalty).
        """
        return self.success_probability(obs, action)

    def __call__(self, obs: dict, action: dict | None = None) -> float:
        return self.reward(obs, action)
