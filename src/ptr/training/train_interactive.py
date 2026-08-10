"""Interactive imitation (HG-DAgger / IWR) loop.

STATUS: API contract only. Reuses the same robot seam, teleop, and intervention wrapper
as online RL; differs only in the loss (docs/mmt_zebase_online_rl.md §4.5, §9).
"""
from __future__ import annotations

from ptr.configs.base import Config


def run(
    config: Config,
    method: str = "hg_dagger",
    learner_ip: str = "localhost",
    seed: int = 0,
    debug: bool = False,
) -> None:
    raise NotImplementedError(
        "ptr.training.train_interactive.run is not implemented yet — the HG-DAgger/IWR "
        "loop (ptr.agents.interactive) goes here.\n"
        f"[called] task={config.name!r} method={method!r}"
    )
