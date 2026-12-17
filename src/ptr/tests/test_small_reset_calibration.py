"""PlaceSmallEnv._reset_robot: the reset only CHECKS for a valid calibration, unless a calibrating reset is requested
(config calibrate_every_episode or PTR_CALIBRATE_EVERY_EPISODE=1), in which case every reset calibrates first."""
import dataclasses

import numpy as np
import pytest

from src.ptr.envs import mmt_online_rl_place_small_env as env_mod


@pytest.fixture
def env(monkeypatch):
    e = env_mod.PlaceSmallEnv(fake_env=True)
    e.fake_env = False                       # exercise the hardware branch with every robot call replaced
    e._status = {"mobile_base_calibration_count": 4, "mobile_base_calibration_valid": True}
    calls = {"require": 0, "confirm": [], "reset": []}
    e._require_valid_calibration = lambda: calls.__setitem__("require", calls["require"] + 1)
    e._confirm_mobile_base_calibration = lambda prev: calls["confirm"].append(prev)
    e.reset_base_arm = lambda **kw: calls["reset"].append(kw)
    monkeypatch.setattr(env_mod.time, "sleep", lambda s: None)
    monkeypatch.delenv("PTR_CALIBRATE_EVERY_EPISODE", raising=False)
    monkeypatch.setenv("PTR_SEAT_CALIBRATION", "0")   # these tests are about the base calibration, not the seat prompt
    e.calls = calls
    return e


def _demo_phase(kw):
    return [p for p in kw["arm_move_phases"] if p.type == "demonstration"][0]


def test_default_checks_calibration_and_never_calibrates(env):
    env._reset_robot(target_bias_override=(0.0,) * 6)
    assert env.calls["require"] == 1 and env.calls["confirm"] == []
    kw = env.calls["reset"][0]
    assert kw["wait_seconds"] == env_mod.EPISODE_RESET_WAIT_SECONDS
    assert not _demo_phase(kw).perform_mobile_base_calibration


def test_env_var_calibrates_every_reset_without_a_prior_calibration(env, monkeypatch):
    monkeypatch.setenv("PTR_CALIBRATE_EVERY_EPISODE", "1")
    env._reset_robot(target_bias_override=(0.0,) * 6)
    assert env.calls["require"] == 0                       # no earlier calibration needed
    assert env.calls["confirm"] == [4]                     # the count must advance past 4
    kw = env.calls["reset"][0]
    assert kw["wait_seconds"] == env_mod.EPISODE_RESET_WAIT_SECONDS_WITH_CALIBRATION
    assert _demo_phase(kw).perform_mobile_base_calibration


def test_env_var_off_overrides_the_config_flag(env, monkeypatch):
    base = env_mod.place_config.RESET_DEFAULT
    monkeypatch.setattr(env_mod.place_config, "RESET_DEFAULT", dataclasses.replace(base, calibrate_every_episode=True))
    env._reset_robot(target_bias_override=(0.0,) * 6)      # variable unset: the config flag decides
    assert env.calls["confirm"] == [4] and env.calls["require"] == 0
    monkeypatch.setenv("PTR_CALIBRATE_EVERY_EPISODE", "0")
    env._reset_robot(target_bias_override=(0.0,) * 6)      # "0" wins over the config flag
    assert env.calls["require"] == 1 and len(env.calls["confirm"]) == 1


def test_fake_env_never_calibrates(env, monkeypatch):
    env.fake_env = True
    monkeypatch.setenv("PTR_CALIBRATE_EVERY_EPISODE", "1")
    env._reset_robot(target_bias_override=(0.0,) * 6)
    assert env.calls["confirm"] == [] and env.calls["require"] == 1
