"""Offline behavior cloning loop.

STATUS: API contract only. Shares env/encoders/data with online RL; only the loss differs
(docs/mmt_zebase_online_rl.md §9). Implement on ptr.agents.imitation.BCAgent.
"""
from __future__ import annotations

from ptr.configs.base import Config


def run(
    config: Config,
    steps: int | None = None,
    batch_size: int | None = None,
    seed: int = 0,
    debug: bool = False,
) -> None:
    raise NotImplementedError(
        "ptr.training.train_imitation.run is not implemented yet — the BC training loop "
        "(ptr.agents.imitation) goes here.\n"
        f"[called] task={config.name!r} demo_path={config.demo_path!r} steps={steps}"
    )
