"""place_small_config.BASELINE_DEFAULT: the run settings of training/bang_bang_baseline.sh (mmt_bang_bang_baseline.py)."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from src.ptr.config import place_small_config as cfg
from src.ptr.utils.heuristic_init_configs import load_init_configs

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_defaults():
    run = cfg.BASELINE_DEFAULT
    assert run.calibrate_each_episode is False and run.traj_steps == 0 and run.start_episode == 0
    assert run.tag_prefix and run.episodes >= 1


def test_start_list_exists_matches_the_task_and_is_long_enough():
    run = cfg.BASELINE_DEFAULT
    starts = load_init_configs(REPO_ROOT / run.init_configs)
    assert starts.task == "place_small" and starts.action_mode == "4D"
    assert run.start_episode + run.episodes <= len(starts)
    # the starts are those of the place_small_jumpstart_20260924v9 training run (the center is 0): x +-1 cm, y +-2 cm, yaw +-8 deg
    assert abs(starts.biases[:, 0]).max() <= 0.01 + 1e-9
    assert abs(starts.biases[:, 1]).max() <= 0.02 + 1e-9
    assert abs(starts.biases[:, 5]).max() <= np.radians(8) + 1e-9
    # the baseline starts are at the seated height (z bias 0) for every episode
    assert abs(starts.biases[:, 2]).max() <= 1e-9


def test_validation():
    for kwargs in ({"episodes": 0}, {"start_episode": -1}, {"traj_steps": -1}, {"init_configs": ""}):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg.BASELINE_DEFAULT, **kwargs)
