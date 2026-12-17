"""The PTR state-machine baseline of place_middle and place_large: run settings, start lists and the demonstration-free reset, like place_small."""
import json
import importlib

import numpy as np
import pytest

from src.ptr.config.baseline_config import BaselineRunConfig
from src.ptr.utils.heuristic_init_configs import load_init_configs

TASKS = ("small", "middle", "large")


def _cfg(t):
    return importlib.import_module(f"src.ptr.config.place_{t}_config")


def _env(t):
    return importlib.import_module(f"src.ptr.envs.mmt_online_rl_place_{t}_env")


@pytest.mark.parametrize("t", TASKS)
def test_baseline_default_and_start_list(t):
    run = _cfg(t).BASELINE_DEFAULT
    assert isinstance(run, BaselineRunConfig) and run.tag_prefix == f"ptr_{t}" and run.calibrate_each_episode is False
    starts = load_init_configs(run.init_configs)
    assert starts.task == f"place_{t}" and starts.action_mode == "4D"
    assert run.start_episode + run.episodes <= len(starts)
    b = starts.biases
    assert abs(b[:, 2]).max() == 0.0                                  # the seated height
    x, y, yaw = {"small": (0.01, 0.02, 8), "middle": (0.008, 0.008, 2), "large": (0.01, 0.01, 0)}[t]   # small = the v9 training run's randomization; large = place_large's own (x 0 to +1 cm, y +-1 cm, no yaw)
    assert abs(b[:, 0]).max() <= x + 1e-9 and abs(b[:, 1]).max() <= y + 1e-9 and abs(b[:, 5]).max() <= np.radians(yaw) + 1e-9
    assert abs(b[:, 3:5]).max() == 0.0                                # no roll or pitch


def test_the_three_start_lists_use_the_same_random_numbers():
    """Same seed, so the same uniform draws; place_middle's list (2026-12-05) has smaller ranges (xy 0.8 cm, yaw 2 deg), so compare the draws scaled to [-1, 1]."""
    def unit(t):
        path = _cfg(t).BASELINE_DEFAULT.init_configs
        meta = json.loads(open(path).read())
        scale = np.array([meta["random_target_bias_xyz_range"][0], meta["random_target_bias_xyz_range"][1], 1.0, 1.0, 1.0, meta["random_target_bias_rpy_range"][2]])
        return load_init_configs(path).biases / scale
    np.testing.assert_allclose(unit("small")[:, [0, 1, 5]], unit("middle")[:, [0, 1, 5]], atol=1e-6)
    large = load_init_configs(_cfg("large").BASELINE_DEFAULT.init_configs).biases      # large: x centered at +0.5 cm (+-0.5 cm), y +-1 cm, no yaw
    np.testing.assert_allclose((large[:, 0] - 0.005) / 0.005, unit("small")[:, 0], atol=1e-6)
    np.testing.assert_allclose(large[:, 1] / 0.01, unit("small")[:, 1], atol=1e-6)
    assert np.abs(large[:, 5]).max() == 0.0


def test_place_middle_baseline_starts_are_smaller_than_the_others():
    lst = load_init_configs(_cfg("middle").BASELINE_DEFAULT.init_configs)
    assert np.abs(lst.biases[:, :2]).max() <= 0.008 + 1e-9 and np.abs(lst.biases[:, 5]).max() <= np.radians(2) + 1e-9


@pytest.mark.parametrize("t", TASKS)
def test_reset_config_has_the_seat_pose_flag_off_by_default(t):
    assert _cfg(t).RESET_DEFAULT.reset_to_seat_pose is False
    assert _cfg(t).RESET_DEFAULT.seat_reset_lift_position == 0.6    # the lift value of the posture ptr_top_down_right_only


@pytest.fixture(params=("middle", "large"))
def reset_env(request, monkeypatch):
    mod = _env(request.param)
    e = mod.PlaceMiddleEnv(fake_env=True) if request.param == "middle" else mod.PlaceLargeEnv(fake_env=True)
    e.fake_env = False
    e._status = {"mobile_base_calibration_count": 4, "mobile_base_calibration_valid": True}
    e._require_valid_calibration = lambda: None
    e._confirm_mobile_base_calibration = lambda prev: None
    e.calls = []
    e.reset_base_arm = lambda **kw: e.calls.append(kw)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr("src.ptr.envs.seat_pose_reset.time.sleep", lambda s: None)
    monkeypatch.setenv("PTR_SEAT_CALIBRATION", "0")
    monkeypatch.setenv("PTR_CALIBRATE_EVERY_EPISODE", "0")
    monkeypatch.setenv("PTR_SEAT_POSE_RESET", "1")
    e.mod = mod
    return e


SEAT = np.array([0.70, -0.30, 0.97, -3.08, -0.04, -1.70])


def _wire(e):
    """Fake robot: lift sensor 0.55 m, reaches a commanded lift position at the next poll; the reset calls are recorded."""
    state = {"lift": 0.55, "target": None, "events": []}

    class Client:
        def send_position_command(self, command, tool_center_point=None):
            state["events"].append("lift_command")
            state["target"] = command["lift"]["joint_position"]

    def poll():
        if state["target"] is not None:
            state["lift"] = state["target"]
        e._status = {"sensed_joint_positions": {"lift": [state["lift"]]}}

    e.tcp, e.zzk_client, e._poll_status = "gripper_tip", Client(), poll
    e._status = {"sensed_joint_positions": {"lift": [0.55]}}
    e.reset_base_arm = lambda **kw: (state["events"].append("reset"), e.calls.append(kw))
    return state


def _is_large(e):
    return e.mod.__name__.endswith("large_env")


def test_seat_pose_reset_is_a_lift_then_the_lift_joint_then_an_absolute_move(reset_env):
    """small / middle: arm up 5 cm, the lift joint, one absolute move. large: arm up 8 cm, the lift joint, the move to the start."""
    from src.ptr.envs.seat_pose_reset import seat_start_pose
    state = _wire(reset_env)
    reset_env._seat_pose = SEAT
    row = (0.01, -0.02, 0.0, 0.0, 0.0, 0.05)
    assert reset_env._reset_robot(target_bias_override=row) == row
    assert state["target"] == 0.6
    phases = [kw["arm_move_phases"][0] for kw in reset_env.calls]
    lift, move = phases[0], phases[-1]
    assert (lift.type, lift.axis, lift.positive_direction) == ("manual_relative", "z", True)
    assert move.type == "absolute"
    np.testing.assert_allclose(move.absolute_target, seat_start_pose(SEAT, np.array(row)), atol=1e-12)
    if _is_large(reset_env):
        assert state["events"] == ["reset", "lift_command", "reset"] and abs(lift.distance_meters - 0.08) < 1e-12
    else:
        assert abs(lift.distance_meters - 0.05) < 1e-12
    assert state["events"] == ["reset", "lift_command", "reset"] and [p.type for p in phases] == ["manual_relative", "absolute"]


def test_only_place_large_has_the_8_cm_lift():
    assert _cfg("large").RESET_DEFAULT.seat_reset_up_meters == 0.08
    for t in ("small", "middle"):                                                                 # unchanged: 5 cm
        assert not hasattr(_cfg(t).RESET_DEFAULT, "seat_reset_up_meters")


def test_seat_pose_reset_random_draw_has_no_seat_offset(reset_env):
    _wire(reset_env)
    reset_env._seat_pose = SEAT
    reset_env._seat_calibrated = True
    reset_env._seat_applied = True               # with the seat check done place_middle does not add its no-seat xy offset
    reset_env._seat_bias_center = np.array([0.01, -0.02, 0.003])   # the seat offset that _sample_target_bias adds for the demonstration reset
    nominal = reset_env._reset_robot()
    assert not any(p.type == "demonstration" for kw in reset_env.calls for p in kw["arm_move_phases"])
    centre = np.asarray(_cfg("middle" if reset_env.mod.__name__.endswith("middle_env") else "large").RESET_DEFAULT.random_target_bias_xyz_center)
    rng = np.asarray(_cfg("middle" if reset_env.mod.__name__.endswith("middle_env") else "large").RESET_DEFAULT.random_target_bias_xyz_range)
    assert np.all(np.abs(np.asarray(nominal[:3]) - centre) <= rng + 1e-12)   # drawn around the config center, without the seat offset


def test_seat_pose_reset_without_the_seated_pose_is_an_error(reset_env):
    with pytest.raises(RuntimeError, match="seated pose"):
        reset_env._reset_robot(target_bias_override=(0.0,) * 6)


def test_the_demonstration_reset_is_unchanged_when_the_flag_is_off(reset_env, monkeypatch):
    monkeypatch.setenv("PTR_SEAT_POSE_RESET", "0")
    reset_env._reset_robot(target_bias_override=(0.0,) * 6)
    (kw,) = reset_env.calls
    assert any(p.type == "demonstration" for p in kw["arm_move_phases"])
