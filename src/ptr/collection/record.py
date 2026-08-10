"""Record teleop demonstrations and labeled success/failure episodes.

STATUS: API contract only. Both build the env from the config (ptr.envs), read teleop
(ptr.collection.teleop), and write the shared ptr.data.schema format.
See docs/mmt_zebase_online_rl.md §7, §8.
"""
from __future__ import annotations

from ptr.configs.base import Config


def collect_demonstrations(
    config: Config,
    num_episodes: int,
    out_path: str,
    seed: int = 0,
) -> int:
    """Record ``num_episodes`` teleop demos to ``out_path``; returns the count written."""
    raise NotImplementedError(
        "ptr.collection.record.collect_demonstrations is not implemented yet — "
        "build env (ptr.envs) + teleop (ptr.collection.teleop), roll out, save "
        "ptr.data.schema.Transition episodes.\n"
        f"[called] task={config.name!r} num_episodes={num_episodes} out_path={out_path!r}"
    )


def collect_success_failure(
    config: Config,
    num_episodes: int,
    out_dir: str,
    auto_label: bool = False,
    seed: int = 0,
) -> dict:
    """Record labeled episodes to ``out_dir`` (success/, failure/); returns label counts.

    ``auto_label=True`` derives the label from the F/T success signal (grasping); otherwise
    the operator labels manually (assembly).
    """
    raise NotImplementedError(
        "ptr.collection.record.collect_success_failure is not implemented yet.\n"
        f"[called] task={config.name!r} num_episodes={num_episodes} out_dir={out_dir!r} "
        f"auto_label={auto_label}"
    )
