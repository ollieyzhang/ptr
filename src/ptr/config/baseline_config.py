"""Run settings of the heuristic baselines (the PTR state machine), shared by place_small, place_middle and place_large; each task's config
holds one instance as BASELINE_DEFAULT."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class BaselineRunConfig:
    """Settings of the baseline runs, read by training/mmt_heuristic_baseline.py (the PTR state machine, the baseline; started with
    training/ptr_baseline.sh --task <task> --robot <robot>) and by the older training/mmt_bang_bang_baseline.py (no longer a baseline). Each field can be overridden for one run by the
    flag of the same name; the bang-bang motion itself (speeds, x-and-y-first rule, tolerance) is in PlaceResidualConfig."""
    # JSON start list from utils/heuristic_init_configs.py: row i = the reset target bias of episode i. The SAME file must be used by
    # every method (state machine, bang-bang, RL policy); never regenerate it after the first run.
    init_configs: str
    tag_prefix: str                      # output folder: src/ptr/training/baseline_outputs/<tag_prefix>_<timestamp>
    episodes: int = 30
    start_episode: int = 0               # first row of the file (to resume a run)
    # False (default) = calibrate the mobile base ONCE from the visualizer; every reset only checks that a valid calibration exists.
    # True = calibrate the mobile base (jig pose estimate) before EVERY demonstration-based reset and log the per-episode delta.
    calibrate_each_episode: bool = False
    traj_steps: int = 0                  # fixed trajectory length in control steps; 0 = the env's max_traj_length (100 steps = 20 s at 5 Hz)

    def __post_init__(self):
        if not self.init_configs:
            raise ValueError("BaselineRunConfig.init_configs must be a path to the start-list JSON.")
        if self.episodes < 1 or self.start_episode < 0 or self.traj_steps < 0:
            raise ValueError(f"BaselineRunConfig: episodes must be >= 1 and start_episode, traj_steps >= 0, got "
                             f"{self.episodes}, {self.start_episode}, {self.traj_steps}")
