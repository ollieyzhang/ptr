"""place_large_cam 5D action mode: [vx, vy, vz, wx, wz], wx = rotation rate about CHASSIS +X (2026-11-21). The tilt hold keeps only the other tilt axis, tilt_x_limit bounds the learned tilt, the pose block gets
the tilt as its last number, interventions and the JSRL guide map onto the 5D action. 4D must behave exactly as before. No robot needed."""
from __future__ import annotations

import dataclasses
import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
CFG, ENV = "src.ptr.config.place_large_cam_config", "src.ptr.envs.mmt_online_rl_place_large_cam_env"


def _mods():
    return importlib.import_module(CFG), importlib.import_module(ENV)


def _stub(mode, current_rpy=(0.0, 0.0, 0.0), reset_rpy=(0.0, 0.0, 0.0), **extra):
    """An env-like object with exactly what the action functions read (the real env needs the robot)."""
    cfg, _ = _mods()
    attrs = dict(
        action_config=dataclasses.replace(cfg.ACTION_DEFAULT, mode=mode), _status={}, arm="right",
        cfg=SimpleNamespace(orientation_hold_gain=cfg.ACTION_DEFAULT.orientation_hold_gain, max_orientation_hold_rate=cfg.ACTION_DEFAULT.max_orientation_hold_rate),
        current_ee_pose=lambda: np.array([0.0, 0.0, 0.0, *current_rpy]), reset_ee_orientation=np.array(reset_rpy))
    attrs.update(extra)
    return SimpleNamespace(**attrs)


def test_default_stays_4d_and_5d_is_valid_with_a_positive_tilt_limit():
    cfg, env = _mods()
    assert cfg.ACTION_DEFAULT.mode == "4D" and abs(math.degrees(cfg.ACTION_DEFAULT.tilt_x_limit) - 8.0) < 1e-9
    assert dataclasses.replace(cfg.ACTION_DEFAULT, mode="5D").mode == "5D"
    for bad in (dict(mode="7D"), dict(tilt_x_limit=0.0), dict(tilt_x_limit=-0.1)):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg.ACTION_DEFAULT, **bad)


def test_5d_tables_pose_layout_and_pose_normalization():
    cfg, env = _mods()
    assert env._ACTION_DIMS["5D"] == 5 and env._INTERVENTION_COMPONENTS["5D"].tolist() == [0, 1, 2, 3, 5]
    np.testing.assert_allclose(env._ACTION_SCALES["5D"], [env.MAX_SPEED_XY, env.MAX_SPEED_XY, env.MAX_SPEED] + [env.MAX_ANGULAR_SPEED] * 2)
    assert env._POSE_FEAT_DIMS["5D"] == env._POSE_FEAT_DIMS["4D"] + 1
    assert env.state_layout("5D")["size"][1] == env.state_layout("4D")["size"][1] + 1
    box, limit = cfg.STATE_RANGE_DEFAULT, cfg.ACTION_DEFAULT.tilt_x_limit
    centre = (np.asarray(box.position_lo) + np.asarray(box.position_hi)) / 2
    pose = lambda tilt: jnp.asarray(np.concatenate([centre, [0.0, 1.0, tilt]]), jnp.float32)
    out = np.asarray(env.normalize_pose_block(pose(limit), "5D"))
    np.testing.assert_allclose(out, [0, 0, 0, 0, 0, 1.0], atol=1e-6)                               # tilt at the limit -> +1, the rest as in 4D
    np.testing.assert_allclose(np.asarray(env.normalize_pose_block(pose(-limit), "5D"))[-1], -1.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(env.normalize_pose_block(pose(0.0), "5D"))[:5], np.asarray(env.normalize_pose_block(pose(0.0)[:5], "4D")), atol=1e-6)


def test_tilt_x_sign_and_the_5d_hold_leaves_chassis_x_to_the_policy():
    cfg, env = _mods()
    s5 = _stub("5D", current_rpy=(0.05, 0.0, 0.0))                                                  # tool axis tilted +0.05 rad about chassis x
    assert env._tilt_x(s5) == pytest.approx(0.05, abs=1e-9)
    a = np.zeros(5, np.float32)
    w5 = env.denormalize_action(s5, a)
    assert w5[3] == pytest.approx(0.0, abs=1e-9)                                                    # 5D: the hold does NOT pull chassis x back (the policy owns it)
    w4 = env.denormalize_action(_stub("4D", current_rpy=(0.05, 0.0, 0.0)), np.zeros(4, np.float32))
    assert w4[3] < -1e-6                                                                            # 4D: the hold restores the x tilt
    ty5 = env.denormalize_action(_stub("5D", current_rpy=(0.0, 0.05, 0.0)), a)                      # a tilt about y is still held in 5D, exactly as in 4D
    ty4 = env.denormalize_action(_stub("4D", current_rpy=(0.0, 0.05, 0.0)), np.zeros(4, np.float32))
    np.testing.assert_allclose(ty5[3:], ty4[3:], atol=1e-7)
    assert ty5[4] != 0.0


def test_5d_action_mapping_wx_and_yaw_and_the_tilt_limit():
    cfg, env = _mods()
    ws = env.MAX_ANGULAR_SPEED
    s = _stub("5D")
    out = env.denormalize_action(s, np.array([1.0, -1.0, 0.5, 1.0, -1.0], np.float32))
    np.testing.assert_allclose(out[:3], np.array([1.0, -1.0, 0.5]) * np.array([env.MAX_SPEED_XY, env.MAX_SPEED_XY, env.MAX_SPEED]), atol=1e-7)
    np.testing.assert_allclose(out[3:], [ws, 0.0, -ws], atol=1e-7)                                  # wx on chassis x, yaw on chassis z, nothing on y when aligned
    limit = cfg.ACTION_DEFAULT.tilt_x_limit
    up = env.denormalize_action(_stub("5D", current_rpy=(limit - 0.01, 0, 0)), np.array([0, 0, 0, 1, 0], np.float32))
    assert up[3] == pytest.approx(ws, abs=1e-7)                                                     # inside the limit: passes through
    over = env.denormalize_action(_stub("5D", current_rpy=(limit + 0.01, 0, 0)), np.array([0, 0, 0, 1, 0], np.float32))
    assert over[3] == pytest.approx(-min(cfg.ACTION_DEFAULT.orientation_hold_gain * 0.01, cfg.ACTION_DEFAULT.max_orientation_hold_rate), abs=1e-6)   # further out is zeroed, and the excess is returned
    inward = env.denormalize_action(_stub("5D", current_rpy=(limit + 0.01, 0, 0)), np.array([0, 0, 0, -1, 0], np.float32))
    assert inward[3] < -ws + 1e-9 or inward[3] <= -ws                                               # moving back toward zero is allowed (plus the return rate)
    neg = env.denormalize_action(_stub("5D", current_rpy=(-limit - 0.01, 0, 0)), np.array([0, 0, 0, -1, 0], np.float32))
    assert neg[3] > 0.0                                                                             # the same on the negative side: outward is zeroed, return is positive


def test_4d_hold_is_unchanged_against_the_original_implementation():
    """The refactor (_tilt_error_vector) must not change 3D/4D: compare with a copy of the pre-change algorithm on random orientations."""
    cfg, env = _mods()

    def original(current_rpy, reset_rpy, gain, max_rate):
        tool_z = np.array([0.0, 0.0, 1.0])
        ca, ra = Rotation.from_euler("xyz", current_rpy).apply(tool_z), Rotation.from_euler("xyz", reset_rpy).apply(tool_z)
        cross = np.cross(ca, ra); sin_angle = float(np.linalg.norm(cross)); cos_angle = float(np.clip(np.dot(ca, ra), -1.0, 1.0))
        if sin_angle < 1e-8:
            err = np.zeros(3) if cos_angle > 0.0 else None
        else:
            err = cross * (np.arctan2(sin_angle, cos_angle) / sin_angle)
        corr = gain * err
        m = float(np.linalg.norm(corr))
        if m > max_rate and m > 0.0:
            corr = corr * (max_rate / m)
        return corr.astype(np.float32)
    rng = np.random.RandomState(0)
    for _ in range(40):
        cur, ref = rng.uniform(-0.4, 0.4, 3) + [np.pi, 0, 0], rng.uniform(-0.1, 0.1, 3) + [np.pi, 0, 0]
        s = _stub("4D", current_rpy=cur, reset_rpy=ref)
        np.testing.assert_allclose(env._roll_pitch_hold_velocity(s), original(cur, ref, s.cfg.orientation_hold_gain, s.cfg.max_orientation_hold_rate), atol=1e-7)
    assert np.all(env._roll_pitch_hold_velocity(SimpleNamespace(_status=None)) == 0)                # fake env: zeros


def test_intervention_projection_keeps_chassis_x_rotation_in_5d():
    cfg, env = _mods()
    twist = [0.0125, -0.0125, 0.0, 0.04, 0.03, -0.04]                                               # chassis-frame teleop twist [v, w]
    s = _stub("5D", _status={"executed_parts_reference_motions": [{"source": env.TELEOP_SOURCE, "part_motions": {"right_arm": {"chassis_V_tcp": np.array(twist, np.float32)}}}]})
    a = env.normalize_action(s, s._status)
    np.testing.assert_allclose(a, np.clip(np.array([0.0125, -0.0125, 0.0, 0.04, -0.04]) / env._ACTION_SCALES["5D"], -1, 1), atol=1e-6)
    assert a.shape == (5,) and a[3] == pytest.approx(1.0)                                           # wx kept, wy (0.03) projected away
    s4 = _stub("4D", _status=s._status)
    assert env.normalize_action(s4, s4._status).shape == (4,)


def test_guide_action_pads_a_zero_wx_in_5d_and_equals_4d_otherwise():
    cfg, env = _mods()
    status = {"mobile_base_calibration_valid": True, "chassis_T_demonstrated_chassis": np.zeros(6)}
    pose = np.array(env.DEMONSTRATED_CHASSIS_T_EEF_TARGET, np.float64) + np.array([0.01, -0.02, 0.03, 0.0, 0.0, 0.1])
    g4 = env.bang_bang_attractor_action(_stub("4D", _status=status, current_ee_pose=lambda: pose))
    g5 = env.bang_bang_attractor_action(_stub("5D", _status=status, current_ee_pose=lambda: pose))
    assert g4.shape == (4,) and g5.shape == (5,) and g5[3] == 0.0
    np.testing.assert_allclose(g5[[0, 1, 2, 4]], g4, atol=1e-7)
    with pytest.raises(ValueError):
        env.bang_bang_attractor_action(_stub("6D", _status=status))


def test_fake_env_in_5d_has_a_5d_action_space_a_6356_state_and_the_encoder_runs(monkeypatch):
    cfg, env = _mods()
    monkeypatch.setattr(cfg, "_find_zebase_root", lambda: None)
    orig = cfg.ACTION_DEFAULT
    cfg.ACTION_DEFAULT = dataclasses.replace(orig, mode="5D")
    try:
        mod = importlib.reload(importlib.import_module(ENV))
        e = mod.PlaceLargeCamEnv(arm="right", fake_env=True, enable_compliance=False)
        assert e.action_space.shape == (5,)
        size = mod.state_layout("5D")["size"][1]
        assert size == 6356 and mod.PlaceLargeCamEnv.ACTION_MODE == "5D"
        state = jnp.asarray(np.random.RandomState(2).randn(3, 1, size), jnp.float32)
        enc = mod.PlaceStateEncoder()
        params = enc.init(jax.random.PRNGKey(0), {"state": state})
        out = np.asarray(enc.apply(params, {"state": state}))
        assert out.shape == (3, 60 + 6) and np.isfinite(out).all()                                  # joint embedding + the 6-number pose block
        assert mod._INTERVENTION_COMPONENTS[e.action_config.mode].tolist() == [0, 1, 2, 3, 5]
    finally:
        cfg.ACTION_DEFAULT = orig
        importlib.reload(importlib.import_module(ENV))


def test_xy_speed_fraction_is_half_of_z_and_yaw_in_every_mode():
    """x and y run at TELEOP_VELOCITY_FRACTION_XY (0.1 -> 0.0125 m/s), z and the rotations at TELEOP_VELOCITY_FRACTION (0.2 -> 0.025 m/s, 0.04 rad/s)."""
    cfg, env = _mods()
    assert (cfg.TELEOP_VELOCITY_FRACTION_XY, cfg.TELEOP_VELOCITY_FRACTION) == (0.1, 0.2)
    assert env.MAX_SPEED_XY == pytest.approx(0.0125) and env.MAX_SPEED == pytest.approx(0.025) and env.MAX_ANGULAR_SPEED == pytest.approx(0.04)
    sc = env._ACTION_SCALES
    np.testing.assert_allclose(sc["3D"], [0.0125, 0.0125, 0.04], rtol=1e-6)
    np.testing.assert_allclose(sc["4D"], [0.0125, 0.0125, 0.025, 0.04], rtol=1e-6)
    np.testing.assert_allclose(sc["6D"], [0.0125, 0.0125, 0.025, 0.04, 0.04, 0.04], rtol=1e-6)
    out = env.denormalize_action(_stub("4D"), np.array([1.0, 1.0, 1.0, 1.0], np.float32))        # a full action: xy 0.0125 m/s, z 0.025 m/s, yaw 0.04 rad/s
    np.testing.assert_allclose(out[:3], [0.0125, 0.0125, 0.025], rtol=1e-6)
    assert out[5] == pytest.approx(0.04, rel=1e-6)


def test_guide_xy_action_is_normalized_by_the_xy_speed_so_its_physical_speed_is_unchanged():
    """The guide moves at the fixed physical xy speed (0.005 m/s): normalized by 0.0125 that is 0.4 (it was 0.2 at 0.025); z 0.01 m/s stays 0.4 of 0.025."""
    cfg, env = _mods()
    status = {"mobile_base_calibration_valid": True, "chassis_T_demonstrated_chassis": np.zeros(6)}
    pose = np.array(env.DEMONSTRATED_CHASSIS_T_EEF_TARGET, np.float64) + np.array([0.02, 0.03, 0.04, 0.0, 0.0, 0.1])   # off in x, y, z, yaw: every axis moves at its fixed speed
    g = env.bang_bang_attractor_action(_stub("4D", _status=status, current_ee_pose=lambda: pose))
    assert abs(g).max() <= 1.0 + 1e-6
    v = np.asarray(g) * env._ACTION_SCALES["4D"]                                                  # physical command of the guide
    r = cfg.RESIDUAL_DEFAULT
    # the guide's jig-frame velocity is (xy_speed, xy_speed, z_speed); a rotation into the chassis frame keeps its length, so the executed physical speed must equal it: nothing was clipped or mis-scaled
    assert np.linalg.norm(v[:3]) == pytest.approx(np.sqrt(2 * r.xy_speed ** 2 + r.z_speed ** 2), rel=1e-5)
    assert abs(np.asarray(g)[:2]).max() <= 1.0 and env.MAX_SPEED_XY / env.MAX_SPEED == pytest.approx(0.5)


def test_teleop_velocity_fraction_notice_matches_the_policy_scales():
    """The per-axis fractions printed for the teleoperator are policy speed / teleop ceiling: x,y 0.1, z 0.2, rotations 0.2; fraction x ceiling equals the action scales."""
    cfg, env = _mods()
    f = env.teleop_velocity_fractions()
    assert f["translation"] == pytest.approx((0.1, 0.1, 0.2)) and f["rotation"] == pytest.approx((0.2, 0.2, 0.2))
    sc = env._ACTION_SCALES["4D"]
    raw_t, raw_r = 0.125, 0.2                                                                       # teleop.json max_translation_velocity / max_rotation_velocity (the Teleop window's sliders multiply them)
    np.testing.assert_allclose(np.array(f["translation"]) * raw_t, sc[:3], rtol=1e-6)
    assert f["rotation"][2] * raw_r == pytest.approx(sc[3], rel=1e-6)
    text = env.teleop_velocity_fraction_notice()
    for needle in ("translation  x 0.10   y 0.10   z 0.20", "rotation     x 0.20   y 0.20   z 0.20", "12.5 / 12.5 / 25.0 mm/s", "0.040 rad/s"):
        assert needle in text, (needle, text)
