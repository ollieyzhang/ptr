#!/usr/bin/env python3
"""
Jump-Start RL online training entry point (Uchendu et al., 2023, "Jump-Start
Reinforcement Learning"): mmt_online_rl.py's SAC/RLPD agent learns the WHOLE
action from scratch, while a fixed, hand-written base/guide policy (see
envs/mmt_online_rl_place_small_env.py::bang_bang_attractor_action -- the SAME one
mmt_online_rl_residual.py uses) takes over individual steps at a probability
that decays from p0 down to 0 over the first --jsrl_decay_steps actor steps
of the run, then never intervenes again.

THIS IS NOT THE PAPER'S LITERAL ALGORITHM 1 -- that algorithm hands off a
FIXED-LENGTH PREFIX of each episode (guide controls steps 1..h, exploration
controls h+1..H, h annealed in discrete stages gated by a performance
threshold). This repo's episodes end at a variable length (most end early on
success, not at a fixed step count), so a fixed-horizon prefix fraction would
give a different EFFECTIVE guide-share on a short episode than a long one.
Instead, action_wrappers.py::JumpStartActionWrapper uses a PER-STEP decaying
Bernoulli probability: p(step) = max(0, p0 * (1 - step/decay_steps)), using
the actor's CUMULATIVE step count (not per-episode). This keeps the EXPECTED
fraction of guide-controlled steps in any given episode equal to p(step)
regardless of how long that episode actually runs.

This deviation is consistent with, not contrary to, the paper's own
conclusions: they separately show "JSRL-Random" (which samples the guide-step
count uniformly at random every episode, independent of performance) "performs
quite competitively" against their performance-gated curriculum, and conclude
that the largest benefits of JSRL stem from the PRESENCE of good visitation
states the guide induces, more so than the specific SCHEDULE by which its
influence is removed. A decaying per-step probability is in that same spirit
(not performance-gated), just deterministic instead of per-episode-random,
and it is also a direct generalization of a mechanism already in this
codebase -- train_single_process()'s --sim_intervene_prob (a FIXED-probability
synthetic intervention using a random action) -- with a DECAYING probability
and the guide-policy's action instead of noise.

Guide-driven steps are routed through the EXACT SAME info["intervene_action"]/
classify_transition mechanism as a real human teleop override (see
action_wrappers.py::JumpStartActionWrapper's own docstring for why this
reuse, not a new code path, is necessary) -- so mmt_online_rl.py's actor()/
learner() need NO changes at all, same as mmt_online_rl_residual.py.

IMPORTANT ASYMMETRY WITH RESIDUAL RL: the exploration policy here learns the
COMPLETE action, not a residual -- once p(step) decays to 0, a jump-start
run's checkpoint is a fully standalone policy with NO dependency on the
guide/base policy at deployment time. Evaluate it with the PLAIN
mmt_online_rl_eval.py (no wrapper, no special eval script needed) -- unlike a
residual-trained checkpoint, which needs mmt_online_rl_residual_eval.py
forever.

Only the place tasks define a base_policy_fn today -- this refuses to run for any
other --task, same guard as mmt_online_rl_residual.py.

Usage: identical to mmt_online_rl.py otherwise --actor / --learner /
--single_process, --task place_small --robot ... etc. Always pass an explicit
--checkpoint_path distinct from any other run for this task -- while the
FINAL checkpoint here is a standalone policy, buffers/checkpoints saved
DURING a jump-start run still reflect this run's own particular decay
schedule and are not meaningfully comparable to a plain or residual run's.

    uv run python src/ptr/training/mmt_online_rl_jumpstart.py --learner \\
        --task place_small --checkpoint_path src/ptr/training/outputs/place_small_jumpstart_v1
    uv run python src/ptr/training/mmt_online_rl_jumpstart.py --actor \\
        --ip <learner_ip> --task place_small --robot tzkm0004 \\
        --checkpoint_path src/ptr/training/outputs/place_small_jumpstart_v1 \\
        --jsrl_p0 0.9 --jsrl_decay_steps 5000
"""
import functools
import signal
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from absl import app, flags

from src.ptr.training.action_wrappers import JumpStartActionWrapper
from src.ptr.training import mmt_online_rl as train

FLAGS = flags.FLAGS
flags.DEFINE_float(
    "jsrl_p0", 0.9,
    "Initial (step-0) probability that the guide/base policy takes over any "
    "given actor step -- see JumpStartActionWrapper's own docstring for the "
    "exact decay formula and why this is a per-step probability rather than "
    "the paper's literal fixed-length episode prefix.")
flags.DEFINE_integer(
    "jsrl_decay_steps", 5000,
    "Actor steps (cumulative across the whole run, NOT per-episode) over "
    "which --jsrl_p0 decays linearly to 0. Past this many steps, the guide "
    "never intervenes again -- the exploration policy is fully autonomous "
    "for the remainder of training and at deployment.")


def _wrap_with_jumpstart(env, task):
    """mmt_online_rl.main()'s env_wrapper_fn hook -- see that function's
    docstring. Looks up the task's own base_policy_fn generically (same
    getattr-hook convention as encoder_cls/policy_output_bias_init/
    mmt_online_rl_residual.py's own _wrap_with_residual), so this file never
    needs to import anything place-specific."""
    base_policy_fn = getattr(task, "base_policy_fn", None)
    if base_policy_fn is None:
        raise SystemExit(
            f"{task.__name__} has no base_policy_fn -- jump-start training is only "
            f"wired for the place tasks today (see envs/mmt_online_rl_place_small_env.py::"
            f"bang_bang_attractor_action).")
    # Seeded (not a fresh, unseeded generator) so a run's guide-intervention
    # schedule is reproducible under --seed, same convention as this
    # process's other RNGs (e.g. train_single_process()'s own irng).
    rng = np.random.default_rng(FLAGS.seed + 11)
    return JumpStartActionWrapper(
        env, base_policy_fn, p0=FLAGS.jsrl_p0, decay_steps=FLAGS.jsrl_decay_steps, rng=rng)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(functools.partial(
        train.main,
        env_wrapper_fn=_wrap_with_jumpstart,
        # Force-disabled -- see mmt_online_rl_residual.py's own reasoning:
        # the guide policy already supplies strong, explicit early guidance,
        # so the network's own initial-bias trick would just be redundant.
        policy_output_bias_init_override=None,
    ))
