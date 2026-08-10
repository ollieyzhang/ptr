"""Task registry — maps a task name to a factory that builds its :class:`Config`.

This is the single place scripts touch to resolve ``--task <name>`` (mirrors HIL-SERL's
``examples/experiments/mappings.py`` ``CONFIG_MAPPING``). Register a new task by adding a
factory here; grasping and assembly are two entries, not two scripts.
"""
from __future__ import annotations

from typing import Callable

from ptr.configs.base import Config
from ptr.configs.tasks.grasp.config import grasp_v0

# name -> zero-arg factory returning a fresh Config
CONFIG_MAPPING: dict[str, Callable[[], Config]] = {
    "grasp_v0": grasp_v0,
    # "assembly_v0": assembly_v0,   # added in Stage B (docs/mmt_zebase_online_rl.md §2)
}


def get_config(name: str) -> Config:
    """Return a fresh Config for ``name`` or raise KeyError listing available tasks."""
    if name not in CONFIG_MAPPING:
        raise KeyError(
            f"Unknown task {name!r}. Available tasks: {available_tasks()}. "
            "Register new tasks in ptr/configs/registry.py."
        )
    return CONFIG_MAPPING[name]()


def available_tasks() -> list[str]:
    return sorted(CONFIG_MAPPING)
