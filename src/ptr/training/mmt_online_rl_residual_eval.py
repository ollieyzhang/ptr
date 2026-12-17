#!/usr/bin/env python3
"""
Residual-RL online-RL EVALUATION entry point: deterministic (or
--stochastic) rollout of a checkpoint trained by mmt_online_rl_residual.py --
the eval-only sibling of that script, kept as a SEPARATE file (rather than a
flag on mmt_online_rl_eval.py) so a residual run is never evaluated by
accident with the wrong (unwrapped) env, or a plain run with the wrong
(wrapped) one -- see mmt_online_rl_eval.py's module docstring for why that
mistake is silent (identical checkpoint shapes either way) rather than an
error.

Shares mmt_online_rl_eval.py's ENTIRE flag surface + run_eval()/main() logic
UNCHANGED (which in turn shares mmt_online_rl.py's -- --task/--checkpoint_path/
--robot/--episodes/--stochastic/--tag/... all still apply) via the SAME
env_wrapper_fn hook mmt_online_rl_residual.py uses on mmt_online_rl.main() --
see run_eval()'s own docstring. The ONLY difference from a plain eval run:
the env gets wrapped in envs/mmt_online_rl_env.py::ResidualActionWrapper
before RecordEpisodeStatistics, so the restored agent's actions are
correctly interpreted as residuals on top of the base/attractor policy,
exactly matching how they were trained.

Only the place tasks define a base_policy_fn today -- this refuses to run for any
other --task (same guard as mmt_online_rl_residual.py).

Usage: identical to mmt_online_rl_eval.py otherwise --task place_small
--checkpoint_path <a checkpoint produced by mmt_online_rl_residual.py>
--robot ... --episodes ...

    uv run python src/ptr/training/mmt_online_rl_residual_eval.py --task place_small \\
        --checkpoint_path src/ptr/training/outputs/place_residual_v1 \\
        --robot loopback --episodes 10
"""
import functools
import signal
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from absl import app

# Registers mmt_online_rl_eval.py's (and transitively mmt_online_rl.py's)
# entire flag surface -- same reuse convention as those two scripts.
from src.ptr.training import mmt_online_rl_eval as evaluate
from src.ptr.training.mmt_online_rl_residual import _wrap_with_residual

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(functools.partial(evaluate.main, env_wrapper_fn=_wrap_with_residual))
