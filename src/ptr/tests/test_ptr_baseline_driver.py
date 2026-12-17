"""The PTR state-machine baseline driver reads its run settings from the task config (BASELINE_DEFAULT), like the launcher says."""
import ast
from pathlib import Path

from src.ptr.config import place_small_config as cfg

REPO = Path(__file__).resolve().parents[3]
DRIVER = REPO / "src/ptr/training/mmt_heuristic_baseline.py"
LAUNCHER = REPO / "src/ptr/training/ptr_baseline.sh"


def test_driver_parses_and_defines_the_config_driven_flags():
    src = DRIVER.read_text()
    ast.parse(src)
    for name in ("init_configs", "episodes", "start_episode", "traj_steps", "calibrate_each_episode"):
        assert f'"{name}"' in src
    assert "BASELINE_DEFAULT" in src and "PTR_CALIBRATE_EVERY_EPISODE" in src
    assert "FLAGS.episodes" not in src and "FLAGS.init_configs" not in src   # only through _setting(): the flag, else the config


def test_launcher_runs_the_state_machine_driver_with_the_seat_prompt_by_default():
    sh = LAUNCHER.read_text()
    assert "mmt_heuristic_baseline.py" in sh and "mmt_bang_bang" not in sh
    assert 'PTR_SEAT_CALIBRATION="${PTR_SEAT_CALIBRATION:-1}"' in sh
    assert 'PTR_SEAT_POSE_RESET="${PTR_SEAT_POSE_RESET:-1}"' in sh


def test_the_baseline_config_names_the_state_machine_output():
    assert cfg.BASELINE_DEFAULT.tag_prefix == "ptr_small"


def test_driver_waits_for_the_arm_to_move_instead_of_asking_for_enter_after_run():
    src = DRIVER.read_text()
    assert "Enter after pressing Run" not in src and "wait_for_motion(env" in src


class _FakeEnv:
    """Tip at x = 0 for the first ``still`` ticks, then at x = ``jump``."""

    def __init__(self, still, jump):
        self.still, self.jump, self.ticks = still, jump, 0

    def current_ee_pose(self):
        import numpy as np
        return np.array([self.jump if self.ticks > self.still else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def observe(self):
        self.ticks += 1
        return {"tick": self.ticks}


def test_wait_for_motion_returns_the_first_tick_that_shows_the_motion():
    from src.ptr.utils.wait_for_motion import wait_for_motion
    env = _FakeEnv(still=3, jump=0.01)
    assert wait_for_motion(env, threshold=0.003) == {"tick": 4}


def test_wait_for_motion_ignores_motion_below_the_threshold():
    from src.ptr.utils.wait_for_motion import wait_for_motion
    env = _FakeEnv(still=2, jump=0.002)
    env_big = _FakeEnv(still=5, jump=0.05)
    assert wait_for_motion(env_big, threshold=0.003)["tick"] == 6
    import pytest
    env.observe = lambda: (_ for _ in ()).throw(KeyboardInterrupt) if env.ticks >= 6 else _FakeEnv.observe(env)
    with pytest.raises(KeyboardInterrupt):
        wait_for_motion(env, threshold=0.003)   # 2 mm never counts as motion: it waits until interrupted
