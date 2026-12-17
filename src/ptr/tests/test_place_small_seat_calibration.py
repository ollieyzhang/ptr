"""place_small seat calibration (ported from place_middle_cam / place_large_cam): the math that turns the operator-seated tip pose into a new EEF-target position and a chassis-frame reset-bias offset, and the flag, target update and bias center. No robot."""
from __future__ import annotations

import numpy as np
import pytest

from src.ptr.config import place_small_config as cfg
from src.ptr.envs import mmt_online_rl_place_small_env as env
from src.ptr.envs.mmt_online_rl_env import _compose_rpy_poses as compose, _invert_rpy_pose as invert

DELTA = np.array([0.031, -0.022, 0.004, 0.01, -0.02, np.radians(2.5)])
TARGET = np.array([0.6966, -0.2966, 0.9676, -3.0841, -0.0401, -1.7017])


def test_flag_is_on_by_default():
    assert cfg.RESET_DEFAULT.seat_calibration_prompt is True


def test_zero_error_gives_zero_offset_and_bias():
    r = env.seat_calibration(DELTA, compose(DELTA, TARGET), TARGET)
    np.testing.assert_allclose(r["offset"], 0, atol=1e-6)
    np.testing.assert_allclose(r["chassis_bias"], 0, atol=1e-6)
    np.testing.assert_allclose(r["new_target"], TARGET, atol=1e-6)


def test_offset_is_seated_minus_configured_and_target_takes_the_seated_xyz():
    e = np.array([0.012, -0.007, 0.004])
    seated = TARGET.copy(); seated[:3] += e
    r = env.seat_calibration(DELTA, compose(DELTA, seated), TARGET)
    np.testing.assert_allclose(r["offset"], e, atol=1e-5)
    np.testing.assert_allclose(r["new_target"][:3], seated[:3], atol=1e-5)
    np.testing.assert_allclose(r["new_target"][3:], TARGET[3:], atol=1e-9)         # orientation is not changed
    assert abs(np.linalg.norm(r["chassis_bias"]) - np.linalg.norm(e)) < 1e-6      # a rotation of the same vector


def test_bias_moves_the_hover_by_the_offset_in_the_demonstrated_frame():
    e = np.array([0.012, -0.007, 0.004])
    hover = TARGET.copy(); hover[2] -= 0.045
    seated = TARGET.copy(); seated[:3] += e
    r = env.seat_calibration(DELTA, compose(DELTA, seated), TARGET)
    reset_chassis = compose(DELTA, hover).copy(); reset_chassis[:3] += r["chassis_bias"]   # the reset: bias added in the chassis frame
    np.testing.assert_allclose(compose(invert(DELTA), reset_chassis)[:3], hover[:3] + e, atol=1e-5)


def _obj(seat_bias):
    obj = env.PlaceSmallEnv.__new__(env.PlaceSmallEnv)
    obj.action_config = cfg.ACTION_DEFAULT
    obj.np_random = np.random.default_rng(0)
    obj._seat_bias_center = np.asarray(seat_bias, np.float64)
    return obj


def test_sample_target_bias_is_nominal_and_does_not_contain_the_seat_bias():
    rng = np.asarray(cfg.RESET_DEFAULT.random_target_bias_xyz_range)
    centre = np.asarray(cfg.RESET_DEFAULT.random_target_bias_xyz_center)
    b = np.array(_obj(np.array([0.01, -0.02, 0.003]))._sample_target_bias())
    assert np.all(np.abs(b[:3] - centre) <= rng + 1e-12)


@pytest.fixture
def reset_env(monkeypatch):
    e = env.PlaceSmallEnv(fake_env=True)
    e.fake_env = False
    e._status = {"mobile_base_calibration_count": 4, "mobile_base_calibration_valid": True}
    e._require_valid_calibration = lambda: None
    e._confirm_mobile_base_calibration = lambda prev: None
    e.calls = []
    e.reset_base_arm = lambda **kw: e.calls.append(kw)
    monkeypatch.setattr(env.time, "sleep", lambda s: None)
    monkeypatch.setenv("PTR_SEAT_CALIBRATION", "0")
    monkeypatch.setenv("PTR_CALIBRATE_EVERY_EPISODE", "0")
    return e


def _demo_bias(kw):
    return np.asarray([p for p in kw["arm_move_phases"] if p.type == "demonstration"][0].target_bias)


def test_a_start_list_row_gets_the_seat_offset_and_the_nominal_bias_is_returned(reset_env):
    reset_env._seat_bias_center = np.array([0.01, -0.02, 0.003])
    row = (0.004, -0.006, 0.0, 0.0, 0.0, 0.05)
    returned = reset_env._reset_robot(target_bias_override=row)
    np.testing.assert_allclose(_demo_bias(reset_env.calls[0]), [0.014, -0.026, 0.003, 0.0, 0.0, 0.05], atol=1e-12)   # the move uses nominal + seat offset
    assert returned == row                                                                                            # replaying the returned bias does not double-add the offset


def test_without_a_seat_calibration_the_row_is_unchanged(reset_env):
    row = (0.004, -0.006, 0.0, 0.0, 0.0, 0.05)
    reset_env._reset_robot(target_bias_override=row)
    np.testing.assert_allclose(_demo_bias(reset_env.calls[0]), row, atol=1e-12)


def test_a_random_draw_also_gets_the_seat_offset_once(reset_env):
    reset_env.np_random = np.random.default_rng(0)
    reset_env._seat_bias_center = np.array([0.01, -0.02, 0.003])
    nominal = reset_env._reset_robot()
    np.testing.assert_allclose(_demo_bias(reset_env.calls[0])[:3], np.asarray(nominal[:3]) + [0.01, -0.02, 0.003], atol=1e-12)


def test_fake_env_skips_the_prompt_and_changes_nothing():
    e = env.PlaceSmallEnv(fake_env=True)
    before = env.DEMONSTRATED_CHASSIS_T_EEF_TARGET.copy()
    e._calibrate_seat_target()
    assert e._seat_calibrated is True
    np.testing.assert_array_equal(env.DEMONSTRATED_CHASSIS_T_EEF_TARGET, before)
    np.testing.assert_array_equal(e._seat_bias_center, np.zeros(3))


def test_the_prompt_updates_the_target_and_bias_with_a_valid_calibration(monkeypatch):
    e = env.PlaceSmallEnv(fake_env=True)
    e.fake_env = False
    saved = env.DEMONSTRATED_CHASSIS_T_EEF_TARGET.copy()
    seated = saved.copy(); seated[:3] += [0.01, -0.01, 0.002]
    monkeypatch.setattr("builtins.input", lambda *_: "yes")
    monkeypatch.setattr(e, "_poll_status", lambda: None)
    e._status = {"mobile_base_calibration_valid": True, "chassis_T_demonstrated_chassis": DELTA.tolist()}
    monkeypatch.setattr(e, "current_ee_pose", lambda: compose(DELTA, seated))
    try:
        e._calibrate_seat_target()
        np.testing.assert_allclose(env.DEMONSTRATED_CHASSIS_T_EEF_TARGET[:3], seated[:3], atol=1e-5)
        assert e._seat_calibrated and np.linalg.norm(e._seat_bias_center) == pytest.approx(np.linalg.norm([0.01, -0.01, 0.002]), abs=1e-6)
    finally:
        env.DEMONSTRATED_CHASSIS_T_EEF_TARGET[:] = saved


def test_the_prompt_needs_a_valid_calibration(monkeypatch):
    e = env.PlaceSmallEnv(fake_env=True)
    e.fake_env = False
    monkeypatch.setattr("builtins.input", lambda *_: "yes")
    monkeypatch.setattr(e, "_poll_status", lambda: None)
    e._status = {"mobile_base_calibration_valid": False}
    with pytest.raises(RuntimeError):
        e._calibrate_seat_target()


# ---- the demonstration-free reset: up 5 cm, over the start, down to the seated height ----
from scipy.spatial.transform import Rotation


def _seat():
    return np.array([0.70, -0.30, 0.97, -3.08, -0.04, -1.70])


def test_seat_start_pose_is_the_seat_plus_bias_at_the_same_height():
    seat = _seat()
    bias = np.array([0.02, -0.01, 0.0, 0.0, 0.0, np.radians(5)])
    start = env.seat_start_pose(seat, bias)
    np.testing.assert_allclose(start[:3], seat[:3] + bias[:3], atol=1e-12)
    turn = Rotation.from_euler("xyz", seat[3:6]).inv() * Rotation.from_euler("xyz", start[3:6])
    np.testing.assert_allclose(turn.as_rotvec(), [0.0, 0.0, np.radians(5)], atol=1e-6)   # a turn of 5 deg about the TIP z axis


def test_seat_start_pose_without_bias_is_the_seat():
    np.testing.assert_allclose(env.seat_start_pose(_seat(), np.zeros(6))[:3], _seat()[:3], atol=1e-12)


class _LiftRobot:
    """Fake lift: it reaches a commanded position at the next status poll; records the order of the reset steps."""

    def __init__(self, lift=0.55):
        self.lift, self.events = lift, []
        self.zzk_client = self

    def send_position_command(self, command, tool_center_point=None):
        self.events.append(("lift_command", command))
        self.target = command["lift"]["joint_position"]

    def poll(self):
        if hasattr(self, "target"):
            self.lift = self.target


def _wire(renv):
    robot = _LiftRobot()
    renv.tcp = "gripper_tip"
    renv._status = {"sensed_joint_positions": {"lift": [robot.lift]}}

    def poll():
        robot.poll()
        renv._status = {"sensed_joint_positions": {"lift": [robot.lift]}}
    renv._poll_status = poll
    renv.zzk_client = robot
    renv.reset_base_arm = lambda **kw: (robot.events.append(("reset", kw)), renv.calls.append(kw))
    return robot


def test_seat_pose_reset_lifts_the_arm_moves_the_lift_then_goes_to_the_start_without_a_demonstration(reset_env, monkeypatch):
    renv = reset_env
    monkeypatch.setenv("PTR_SEAT_POSE_RESET", "1")
    robot = _wire(renv)
    renv._seat_pose = _seat()
    renv.fake_env = False
    nominal = (0.01, -0.01, 0.0, 0.0, 0.0, 0.05)
    assert renv._reset_robot(target_bias_override=nominal) == nominal
    kinds = [e[0] for e in robot.events]
    assert kinds == ["reset", "lift_command", "reset"]                      # arm up, then the lift joint, then the tip to the start
    up_phase = robot.events[0][1]["arm_move_phases"][0]
    assert (up_phase.type, up_phase.axis, up_phase.positive_direction) == ("manual_relative", "z", True)
    assert abs(up_phase.distance_meters - 0.05) < 1e-12                     # the lift (0.55) goes UP to 0.6: no extra arm lift needed
    assert robot.events[1][1] == {"lift": {"joint_position": 0.6}}
    (move,) = robot.events[2][1]["arm_move_phases"]
    assert move.type == "absolute"
    assert not any(p.type == "demonstration" for kw in renv.calls for p in kw["arm_move_phases"])
    np.testing.assert_allclose(move.absolute_target, env.seat_start_pose(_seat(), np.array(nominal)), atol=1e-12)


def test_the_arm_lifts_extra_by_the_distance_the_lift_is_going_down(reset_env, monkeypatch):
    renv = reset_env
    monkeypatch.setenv("PTR_SEAT_POSE_RESET", "1")
    robot = _wire(renv)
    robot.lift = 0.72                                                        # above the 0.6 target: the lift goes down 12 cm
    renv._status = {"sensed_joint_positions": {"lift": [0.72]}}
    renv._seat_pose = _seat()
    renv.fake_env = False
    renv._reset_robot(target_bias_override=(0.0,) * 6)
    assert abs(robot.events[0][1]["arm_move_phases"][0].distance_meters - (0.05 + 0.12)) < 1e-9


def test_without_a_lift_position_the_lift_is_not_moved(reset_env, monkeypatch):
    renv = reset_env
    monkeypatch.setenv("PTR_SEAT_POSE_RESET", "1")
    robot = _wire(renv)
    renv._seat_pose = _seat()
    renv.fake_env = False
    from src.ptr.envs.seat_pose_reset import reset_to_seat_pose
    reset_to_seat_pose(renv, (0.0,) * 6, 1.0, lift_position=None)
    assert [e[0] for e in robot.events] == ["reset", "reset"]


def test_seat_pose_reset_without_the_seated_pose_is_an_error(reset_env, monkeypatch):
    monkeypatch.setenv("PTR_SEAT_POSE_RESET", "1")
    reset_env.fake_env = False
    with pytest.raises(RuntimeError, match="seated pose"):
        reset_env._reset_robot(target_bias_override=(0.0,) * 6)
