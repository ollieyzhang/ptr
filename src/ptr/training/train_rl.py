"""Online RL (RLPD) orchestration — the actor/learner loop.

``run`` launches one role (learner trains on fake_env + publishes weights; actor rolls
out on the robot, takes interventions, streams transitions). ``evaluate`` runs the policy
deterministically. See docs/mmt_zebase_online_rl.md §1, §5.3.

STATUS: API contract only. Implement on top of a faithful RLPD agent (ptr.agents.rl),
the robot seam (ptr.robot), buffers (ptr.data), and the env (ptr.envs).
"""
from __future__ import annotations

from ptr.configs.base import Config

_TODO = (
    "ptr.training.train_rl.{fn} is not implemented yet.\n"
    "This is where the RLPD actor/learner loop lives (docs/mmt_zebase_online_rl.md §5.3).\n"
    "It needs: a faithful RLPD agent (ptr.agents.rl, docs §5.2), the robot seam "
    "(ptr.robot, docs §6), replay + demo buffers with 50/50 symmetric sampling "
    "(ptr.data, docs §8), and the env (ptr.envs)."
)


def run(
    config: Config,
    role: str,
    use_fake_env: bool = False,
    learner_ip: str = "localhost",
    checkpoint_step: int | None = None,
    seed: int = 0,
    debug: bool = False,
) -> None:
    raise NotImplementedError(
        _TODO.format(fn="run")
        + f"\n[called] task={config.name!r} role={role!r} fake_env={use_fake_env} ip={learner_ip}"
    )


def evaluate(
    config: Config,
    checkpoint: str,
    n_episodes: int = 20,
    use_fake_env: bool = False,
    save_video: bool = False,
    seed: int = 0,
) -> dict:
    raise NotImplementedError(
        _TODO.format(fn="evaluate")
        + f"\n[called] task={config.name!r} checkpoint={checkpoint!r} n_episodes={n_episodes}"
    )
