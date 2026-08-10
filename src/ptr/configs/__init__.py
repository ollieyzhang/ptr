"""Experiment configuration: the per-task registry and the shared Config schema.

A *task* is one entry in ``registry.CONFIG_MAPPING`` (e.g. ``grasp_v0``). Scripts resolve
tasks by name via :func:`ptr.configs.registry.get_config` and never hardcode a task —
this is what keeps the pipeline task-agnostic (docs/mmt_zebase_online_rl.md §9).
"""
