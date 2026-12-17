#!/usr/bin/env python3
"""
Residual-RL online training entry point: mmt_online_rl.py's SAC/RLPD agent
learns a RESIDUAL correction on top of a fixed, hand-written attractor "base"
policy -- Residual Reinforcement Learning (Silver et al. 2018, "Residual
Policy Learning"; Johannink et al. 2019, "Residual Reinforcement Learning for
Robot Control" -- a peg-insertion task closely matching this repo's place
task).

Motivation (place task): a plain SAC policy with a fully free 4D action space
was converging to ~60% success and getting stuck in local minima. The base
policy here always pulls toward the jig/EEF-target frame's origin (x, y, z)
and zero yaw, at a FIXED speed (see envs/mmt_online_rl_place_small_env.py::
bang_bang_attractor_action / config/place_small_config.py::PlaceResidualConfig) --
covering "go toward the peg and insert" for free, so the residual SAC policy
only has to learn (a) the ~2cm offset between that assumed origin and the
TRUE successful-insertion region (a camera pose-estimation error, not
something the base policy can know about) and (b) contact-rich corrections
(escaping local minima, retracting when stuck) the hand-written attractor
can't handle.

Reuses mmt_online_rl.py's ENTIRE flag surface + actor()/learner()/
train_single_process() loops UNCHANGED -- same reuse pattern as
mmt_online_rl_eval.py (see that script's module docstring) -- via two small
optional hooks on mmt_online_rl.main() (env_wrapper_fn,
policy_output_bias_init_override; see that function's own docstring). The
ONLY behavioral differences from a plain mmt_online_rl.py run:
  1. The env gets wrapped in action_wrappers.py::ResidualActionWrapper
     before anything else touches it (composes base+residual, and relabels
     info["intervene_action"] from an absolute action into the RESIDUAL that
     would have produced the same effect -- see that class's docstring for
     why this matters: without it, the replay/demo buffer would mix two
     different meanings of "action" under one action space).
  2. PlaceSmallEnv's own policy_output_bias_init (a fresh-agent initial-bias trick
     for the SAME kind of "encourage descent" nudge) is force-disabled --
     the base policy already supplies a persistent, stronger version of that
     pull every step, so stacking both would just eat into the residual's
     effective range right at the start of training.

Only the place tasks define a base_policy_fn today -- this refuses to run for any
other --task.

CAUTION: any --demo_path pickle collected under a PLAIN (non-residual) run
stores ABSOLUTE actions -- preloading it here without first converting each
transition's action to `absolute_action - base_policy_fn(state)` would hit
the exact same action-space-mixing problem ResidualActionWrapper's
intervention relabeling avoids for LIVE interventions. Start with an empty
demo buffer (no --demo_path) unless you've converted an existing one.

Usage: identical to mmt_online_rl.py otherwise --actor / --learner /
--single_process, --task place_small --robot ... etc. Always pass an explicit
--checkpoint_path distinct from any plain (non-residual) place run -- the
stored replay/demo buffer actions and the agent's action semantics are
fundamentally different (residual vs. absolute), so they can never be mixed
or resumed into each other.

    uv run python src/ptr/training/mmt_online_rl_residual.py --learner \\
        --task place_small --checkpoint_path src/ptr/training/outputs/place_residual_v1
    uv run python src/ptr/training/mmt_online_rl_residual.py --actor \\
        --ip <learner_ip> --task place_small --robot tzkm0004 \\
        --checkpoint_path src/ptr/training/outputs/place_residual_v1
"""
import functools
import signal
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from absl import app

from src.ptr.training.action_wrappers import ResidualActionWrapper
from src.ptr.training import mmt_online_rl as train


def _wrap_with_residual(env, task):
    """mmt_online_rl.main()'s env_wrapper_fn hook -- see that function's
    docstring. Looks up the task's own base_policy_fn generically (same
    getattr-hook convention as encoder_cls/policy_output_bias_init), so this
    file never needs to import anything place-specific."""
    base_policy_fn = getattr(task, "base_policy_fn", None)
    if base_policy_fn is None:
        raise SystemExit(
            f"{task.__name__} has no base_policy_fn -- residual training is only "
            f"wired for the place tasks today (see envs/mmt_online_rl_place_small_env.py::"
            f"bang_bang_attractor_action).")
    return ResidualActionWrapper(env, base_policy_fn)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(functools.partial(
        train.main,
        env_wrapper_fn=_wrap_with_residual,
        # Force-disabled -- see module docstring point 2.
        policy_output_bias_init_override=None,
    ))
