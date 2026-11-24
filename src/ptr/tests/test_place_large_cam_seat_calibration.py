"""place_large_cam seat calibration: the math that turns the operator-seated tip pose into a new EEF-target position and a chassis-frame reset-bias offset. Pure functions; no robot."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _mods():
    from src.ptr.config import place_large_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_large_cam_env as env
    from src.ptr.envs.mmt_online_rl_env import _compose_rpy_poses, _invert_rpy_pose
    return cfg, env, _compose_rpy_poses, _invert_rpy_pose


DELTA = np.array([0.031, -0.022, 0.004, 0.01, -0.02, np.radians(2.5)])        # Δ with a few cm and a few degrees
TARGET = np.array([0.52, -0.17, 0.926, -3.0758, -0.0803, -1.4954])


def test_flag_is_on_by_default():
    cfg, *_ = _mods()
    assert cfg.RESET_DEFAULT.seat_calibration_prompt is True


def test_zero_error_gives_zero_offset_and_bias():
    _, env, compose, invert = _mods()
    chassis_T_tip = compose(DELTA, TARGET)                    # the tip is exactly at the configured seat
    r = env.seat_calibration(DELTA, chassis_T_tip, TARGET)
    np.testing.assert_allclose(r["offset"], 0, atol=1e-6)
    np.testing.assert_allclose(r["chassis_bias"], 0, atol=1e-6)
    np.testing.assert_allclose(r["new_target"], TARGET, atol=1e-6)
    np.testing.assert_allclose(r["rotation_diff_deg"], 0, atol=1e-3)


def test_offset_is_the_seated_minus_configured_position_in_the_demonstrated_frame():
    _, env, compose, invert = _mods()
    e = np.array([0.012, -0.008, 0.003])
    seated = TARGET.copy(); seated[:3] += e
    r = env.seat_calibration(DELTA, compose(DELTA, seated), TARGET)
    np.testing.assert_allclose(r["offset"], e, atol=1e-5)
    np.testing.assert_allclose(r["new_target"][:3], seated[:3], atol=1e-5)
    np.testing.assert_allclose(r["new_target"][3:], TARGET[3:])                # orientation untouched


def test_bias_moves_the_hover_by_e_and_the_new_target_keeps_the_start_pose_relative_to_it():
    """The reset puts the tip at  T(bias) * Δ * hover  (chassis frame). With the bias from seat_calibration and the new target, the hover's pose relative to the target is the same as before the error."""
    _, env, compose, invert = _mods()
    hover = TARGET.copy(); hover[2] += 0.15                        # 15 cm above the configured seat (demonstrated frame)
    e = np.array([-0.02, 0.015, 0.002])
    seated = TARGET.copy(); seated[:3] += e                         # where the seat REALLY is, in the demonstrated frame
    r = env.seat_calibration(DELTA, compose(DELTA, seated), TARGET)
    # reset tip pose in the chassis frame: bias translation first (pre-multiplied), then Δ * hover
    reset_chassis = compose(np.concatenate([r["chassis_bias"], np.zeros(3)]), compose(DELTA, hover))
    # express it relative to the NEW target, in the demonstrated frame
    rel_new = compose(invert(r["new_target"]), compose(invert(DELTA), reset_chassis))
    rel_old = compose(invert(TARGET), hover)                        # what the hover was meant to be relative to the seat
    np.testing.assert_allclose(rel_new[:3], rel_old[:3], atol=1e-5)
    # and the hover sits above the real seat: its xy offset to the seated position equals the configured hover xy offset
    np.testing.assert_allclose((compose(invert(DELTA), reset_chassis)[:3] - seated[:3])[:2], (hover[:3] - TARGET[:3])[:2], atol=1e-5)


def test_bias_is_the_offset_rotated_by_delta():
    _, env, compose, invert = _mods()
    e = np.array([0.02, 0.0, 0.0])
    seated = TARGET.copy(); seated[:3] += e
    r = env.seat_calibration(DELTA, compose(DELTA, seated), TARGET)
    from scipy.spatial.transform import Rotation
    np.testing.assert_allclose(r["chassis_bias"], Rotation.from_euler("xyz", DELTA[3:]).apply(e), atol=1e-5)
    assert abs(np.linalg.norm(r["chassis_bias"]) - 0.02) < 1e-6


def test_sample_target_bias_uses_the_seat_bias_in_its_center():
    cfg, env, *_ = _mods()
    obj = env.PlaceLargeCamEnv.__new__(env.PlaceLargeCamEnv)
    obj.action_config = cfg.ACTION_DEFAULT
    obj.np_random = np.random.default_rng(0)
    obj._seat_bias_center = np.array([0.01, -0.02, 0.003])
    bias = np.array(obj._sample_target_bias())
    rng = np.asarray(cfg.RESET_DEFAULT.random_target_bias_xyz_range)
    assert np.all(np.abs(bias[:3] - obj._seat_bias_center) <= rng + 1e-12)
    assert np.any(np.abs(bias[:3] - obj._seat_bias_center) > 0) or not np.any(rng)
    obj._seat_bias_center = np.zeros(3)
    obj.np_random = np.random.default_rng(0)
    assert np.all(np.abs(np.array(obj._sample_target_bias())[:3]) <= rng + 1e-12)
