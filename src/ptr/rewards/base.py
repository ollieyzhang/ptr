"""Task-agnostic success-reward interface.

Each task defines its own reward by subclassing :class:`SuccessReward`, sharing
this structure so the training loop stays task-agnostic: ``MmtOnlineRlEnv`` holds
a ``SuccessReward`` and calls ``reset()`` / ``reward()`` without knowing which
task it is. A concrete reward estimates ``P(success | obs)`` either with a
heuristic or an offline-learned function.

Observation format: the RAW dict returned by
``zzk_api_client.ZzkApiClient.receive_status()`` — the full status, e.g. the
(11,6) pose ``state``; ``wrench`` / ``wrench_at_gripper_tip`` /
``wrench_at_gripper_tip_in_chassis`` as ``(2,6)`` (row 0 = left, 1 = right);
``left/right_arm_wrench_buffer`` ``(N,6)``; ``left/right_gripper_position``; joint
statuses; images; timestamps; command/intervention flags. A reward reads whatever
keys it needs.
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
        """Boolean task success (drives episode termination).

        Default: threshold the instantaneous probability at 0.5. Subclasses may override
        for a stronger criterion — e.g. ``PickSuccessClassifier`` requires the probability
        to stay high for a sustained window (a momentary spike is not a grasp). A stateful
        override must be called once per step and reset each episode via :meth:`reset`.
        """
        return self.success_probability(obs, action) >= 0.5

    def reward(self, obs: dict, action: dict | None = None) -> float:
        """Scalar reward for ``(obs, action)``.

        Default: dense reward equal to the success probability. Override for a
        sparse terminal reward or a shaped signal (e.g. an action penalty).
        """
        return self.success_probability(obs, action)

    def __call__(self, obs: dict, action: dict | None = None) -> float:
        return self.reward(obs, action)
