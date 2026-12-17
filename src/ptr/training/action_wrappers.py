#!/usr/bin/env python3
"""
Gym action wrappers implementing TRAINING STRATEGIES that combine a fixed,
hand-written "base"/guide policy with a learned exploration policy --
Residual RL and Jump-Start RL. Deliberately kept in ``src/ptr/training/``,
not ``src/ptr/envs/``: these are about HOW an agent is trained against a
task env, not about the task env/robot interface itself -- both wrappers are
generic/task-agnostic (neither has any idea what "jig frame" or "place"
means; ``base_policy_fn`` is entirely the caller's business, see
envs/mmt_online_rl_place_small_env.py::bang_bang_attractor_action for the one in
use today) and are only ever imported by this directory's own entry
scripts (mmt_online_rl_residual.py, mmt_online_rl_jumpstart.py).
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
except ImportError as e:
    raise ImportError("action_wrappers requires gymnasium. `uv add gymnasium`.") from e


class ResidualActionWrapper(gym.Wrapper):
    """Turns a task env's policy action into a RESIDUAL correction on top of a
    fixed, hand-written "base"/attractor policy -- Residual Reinforcement
    Learning (Silver et al. 2018, "Residual Policy Learning"; Johannink et
    al. 2019, "Residual RL for Robot Control", a peg-insertion task closely
    matching this repo's place task). See mmt_online_rl_residual.py for the
    training entry point.

    Executed action = ``clip(base_policy_fn(env) + residual_action, -1, 1)``,
    fed to the WRAPPED env's own ``step()`` -- so every existing safety
    check/denormalize_action/reward computation downstream is completely
    unaware this wrapper exists. ``base_policy_fn(env) -> np.ndarray`` reads
    whatever it needs off the wrapped env (e.g.
    ``current_ee_pose_eef_target_frame()``) and returns a normalized action
    of the SAME shape as ``env.action_space``.

    Also relabels ``info["intervene_action"]`` (a human teleop override --
    see transition_routing.py::classify_transition) from an ABSOLUTE executed
    action into the RESIDUAL that would have produced that SAME combined
    effect: ``human_action - base_action``, clipped to ``[-1, 1]`` (a tanh-
    squashed policy can never output a value outside that range, so an
    unclipped label would ask the critic to evaluate an action the policy
    can't reproduce). ``base_action`` here is the SAME value just used to
    build this step's executed action, from the OBSERVATION the policy acted
    on -- not recomputed after the step.

    Without this relabeling, the replay/demo buffer would silently mix two
    different meanings of "action" under one action space: the online
    buffer's own residual actions (correct as-is -- ``env.step()`` is always
    called with the residual action itself, so nothing needs converting
    there) versus absolute human actions from interventions (and any
    preloaded ``--demo_path`` collected under a non-residual run, which
    would need the SAME conversion done to it offline before use here) --
    corrupting the critic's Q(s, a) into learning atop two incompatible
    action spaces at once.

    IMPORTANT: a residual-trained checkpoint is NEVER a standalone policy --
    it only produces sensible behavior when ALWAYS combined with the SAME
    base_policy_fn, forever, even at deployment/eval time. See
    mmt_online_rl_residual_eval.py, the ONLY correct way to evaluate one."""

    def __init__(self, env, base_policy_fn):
        super().__init__(env)
        self.base_policy_fn = base_policy_fn

    def step(self, residual_action):
        base_action = np.asarray(self.base_policy_fn(self.env), np.float32)
        combined = np.clip(base_action + np.asarray(residual_action, np.float32), -1.0, 1.0)
        obs, reward, terminated, truncated, info = self.env.step(combined)
        if info.get("intervene_action") is not None:
            info["intervene_action"] = np.clip(
                np.asarray(info["intervene_action"], np.float32) - base_action, -1.0, 1.0)
        return obs, reward, terminated, truncated, info


class JumpStartActionWrapper(gym.Wrapper):
    """Jump-Start Reinforcement Learning (Uchendu et al., 2023, "Jump-Start
    Reinforcement Learning") -- a DECAYING-PROBABILITY variant, see
    mmt_online_rl_jumpstart.py's module docstring for the full design
    rationale and exactly how/why this differs from the paper's literal
    Algorithm 1 (a fixed-length guide-controlled PREFIX of each episode,
    which assumes a known, fixed task horizon -- this repo's episodes end at
    a variable length instead, most ending early on success rather than at a
    fixed step count, so a PER-STEP decaying probability is used instead: it
    keeps the EXPECTED fraction of guide-controlled steps in an episode
    equal to p(step) regardless of how long that particular episode actually
    runs, which a horizon-relative prefix fraction cannot guarantee here).

    At EVERY step, independently draws Bernoulli(p(cumulative_step)) with
    ``p(step) = max(0, p0 * (1 - step / decay_steps))`` -- using the
    CUMULATIVE step count across the whole run (not per-episode), so guide
    involvement anneals away once and for all as training progresses, never
    resetting per episode. On a "hit", ``base_policy_fn(env)`` is executed
    for JUST that one step in place of the exploration policy's own action --
    exactly like a scripted/automatic teleop intervention, and for the SAME
    reason ResidualActionWrapper reuses ``info["intervene_action"]``/
    classify_transition rather than a new code path: a tanh-squashed policy
    can never itself decide to defer control, so the replay/demo buffer must
    record what ACTUALLY got executed on a guide-driven step (the guide's
    action), not what the exploration policy would have sampled instead.
    RLPD's 50/50 online/demo split additionally keeps these steps
    well-represented in training even as they become rare late in the decay.

    UNLIKE ResidualActionWrapper, the exploration policy's own action is used
    AS-IS (no addition) on every non-guide step -- it must learn the WHOLE
    action from scratch, since nothing adds a persistent base term at
    deployment time. This means a jump-start-trained checkpoint IS a
    complete, standalone policy once training ends (p(step) -> 0): evaluate
    it with the PLAIN mmt_online_rl_eval.py, no wrapper needed there at all
    -- unlike a residual-trained checkpoint, which needs the wrapper forever."""

    def __init__(self, env, base_policy_fn, *, p0: float = 0.9, decay_steps: int = 5000,
                rng: np.random.Generator | None = None):
        super().__init__(env)
        self.base_policy_fn = base_policy_fn
        self.p0 = p0
        self.decay_steps = decay_steps
        self.cumulative_step = 0
        self._rng = rng if rng is not None else np.random.default_rng()

    def current_probability(self) -> float:
        """p(cumulative_step) -- see class docstring's formula. Exposed as its
        own method so a caller (e.g. a logging hook) can read/report the
        CURRENT guide-intervention probability without duplicating the
        formula."""
        if self.decay_steps <= 0:
            return 0.0
        return float(max(0.0, self.p0 * (1.0 - self.cumulative_step / self.decay_steps)))

    def step(self, action):
        guide_takes_over = self._rng.random() < self.current_probability()
        if guide_takes_over:
            action = np.asarray(self.base_policy_fn(self.env), np.float32)
        self.cumulative_step += 1
        obs, reward, terminated, truncated, info = self.env.step(action)
        if guide_takes_over and "intervene_action" not in info:
            # Only set if the underlying env didn't ALREADY report a real
            # human intervention this same step (extremely unlikely during
            # automated training, but a real one must never be silently
            # clobbered by this synthetic one).
            info["intervene_action"] = action
        return obs, reward, terminated, truncated, info
