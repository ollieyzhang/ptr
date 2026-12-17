"""bang_bang_attractor_action's optional xy_first rule (place_small): z is held until |x| and |y| are within the tolerance."""
import dataclasses
import types

import numpy as np
import pytest

from src.ptr.envs import mmt_online_rl_place_small_env as env_mod

MAX_SPEED = env_mod.MAX_SPEED


class _Env:
    def __init__(self, pose6):
        self.action_config = types.SimpleNamespace(mode="4D")
        self._status = {}
        self._pose = np.asarray(pose6, np.float64)

    def current_ee_pose(self):
        return self._pose


@pytest.fixture
def identity_target_frame(monkeypatch):
    # target frame == chassis frame, so the returned chassis action equals the jig-frame command
    monkeypatch.setattr(env_mod, "_eef_target_T_chassis", lambda status: np.zeros(6))


def _action(pose6, **cfg_kwargs):
    base = env_mod.place_config.RESIDUAL_DEFAULT
    env_mod.place_config.RESIDUAL_DEFAULT = dataclasses.replace(base, **cfg_kwargs)
    try:
        return env_mod.bang_bang_attractor_action(_Env(pose6))
    finally:
        env_mod.place_config.RESIDUAL_DEFAULT = base


def test_default_is_xy_first_then_z(identity_target_frame):
    assert env_mod.place_config.RESIDUAL_DEFAULT.xy_first is True
    assert env_mod.place_config.RESIDUAL_DEFAULT.xy_reach_tolerance == pytest.approx(0.005)
    a = env_mod.bang_bang_attractor_action(_Env([0.02, 0.0, 0.02, 0, 0, 0]))
    assert a[0] < 0 and a[2] == pytest.approx(0.0)    # x moves, z waits


def test_xy_first_off_is_all_axes_at_once(identity_target_frame):
    a = _action([0.02, 0.0, 0.02, 0, 0, 0], xy_first=False)
    assert a[0] < 0 and a[2] < 0          # both x and z move toward the origin


def test_z_held_while_x_or_y_out_of_tolerance(identity_target_frame):
    for pose in ([0.02, 0.0, 0.02, 0, 0, 0], [0.0, -0.02, 0.02, 0, 0, 0], [0.006, 0.0, 0.02, 0, 0, 0]):
        a = _action(pose, xy_first=True)
        assert a[2] == pytest.approx(0.0), pose
    a = _action([0.02, 0.0, 0.02, 0, 0, 0], xy_first=True)
    assert a[0] == pytest.approx(-env_mod.place_config.RESIDUAL_DEFAULT.xy_speed / MAX_SPEED)   # x still corrected


def test_z_descends_once_xy_within_tolerance(identity_target_frame):
    z_speed = env_mod.place_config.RESIDUAL_DEFAULT.z_speed
    a = _action([0.002, -0.003, 0.02, 0, 0, 0], xy_first=True)
    assert a[2] == pytest.approx(-z_speed / MAX_SPEED)
    a = _action([0.002, -0.003, -0.02, 0, 0, 0], xy_first=True)   # below the target: moves up
    assert a[2] == pytest.approx(+z_speed / MAX_SPEED)
    # x and y keep being corrected during the descent
    a = _action([0.002, -0.003, 0.02, 0, 0, 0], xy_first=True)
    assert a[0] < 0 and a[1] > 0


def test_tolerance_is_adjustable_and_yaw_is_always_corrected(identity_target_frame):
    assert _action([0.008, 0.0, 0.02, 0, 0, 0], xy_first=True, xy_reach_tolerance=0.01)[2] < 0
    assert _action([0.008, 0.0, 0.02, 0, 0, 0], xy_first=True, xy_reach_tolerance=0.005)[2] == pytest.approx(0.0)
    a = _action([0.02, 0.0, 0.02, 0, 0, 0.1], xy_first=True)
    assert a[3] < 0                       # yaw is corrected while z is held


def test_negative_tolerance_rejected():
    base = env_mod.place_config.RESIDUAL_DEFAULT
    with pytest.raises(ValueError):
        dataclasses.replace(base, xy_reach_tolerance=-0.001)
