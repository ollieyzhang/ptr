"""Pose normalization of the policy state (place_small, place_middle, place_large): the relative-pose block is scaled inside the
encoder so the state-range box wall is about +-1 (raw meters would be +-0.05 at the wall, tiny next to the z-scored F/T features)."""
import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

TASKS = ("small", "middle", "large")


def _env(task):
    return importlib.import_module(f"src.ptr.envs.mmt_online_rl_place_{task}_env")


def _cfg(task):
    return importlib.import_module(f"src.ptr.config.place_{task}_config")


@pytest.mark.parametrize("task", TASKS)
def test_flag_is_on(task):
    assert _cfg(task).POSE_NORMALIZE is True


@pytest.mark.parametrize("task", TASKS)
def test_box_wall_maps_to_plus_minus_one(task, monkeypatch):
    env, cfg = _env(task), _cfg(task)
    if hasattr(cfg, "POSE_RELATIVE_TO_START"):
        monkeypatch.setattr(cfg, "POSE_RELATIVE_TO_START", False)   # the absolute-pose mode: the scale is the box
    box = cfg.STATE_RANGE_DEFAULT
    lo, hi = np.asarray(box.position_lo, np.float32), np.asarray(box.position_hi, np.float32)
    wall = box.orientation_range
    mode = cfg.ACTION_DEFAULT.mode
    assert mode == "4D"                                                      # the layout these tests build: x, y, z, sin, cos
    pose = lambda p, yaw: jnp.asarray([*p, np.sin(yaw), np.cos(yaw)], jnp.float32)
    at_hi = np.asarray(env.normalize_pose_block(pose(hi, 0.0), mode))
    at_lo = np.asarray(env.normalize_pose_block(pose(lo, 0.0), mode))
    at_centre = np.asarray(env.normalize_pose_block(pose((hi + lo) / 2, 0.0), mode))
    np.testing.assert_allclose(at_hi[:3], 1.0, atol=1e-5)
    np.testing.assert_allclose(at_lo[:3], -1.0, atol=1e-5)
    np.testing.assert_allclose(at_centre[:3], 0.0, atol=1e-5)
    np.testing.assert_allclose(at_centre[3:], [0.0, 0.0], atol=1e-6)         # yaw 0 -> (sin, cos - 1) = 0
    at_wall = np.asarray(env.normalize_pose_block(pose((hi + lo) / 2, wall), mode))
    np.testing.assert_allclose(at_wall[3:], [1.0, -1.0], atol=1e-5)          # yaw = the box rotation limit -> sin entry +1, (cos - 1) entry -1 (cos is below 1)
    assert at_hi.shape == (5,)


def test_batch_shape_is_kept():
    env = _env("small")
    x = jnp.zeros((3, 7, 5), jnp.float32)
    assert env.normalize_pose_block(x, "4D").shape == (3, 7, 5)


def test_small_encoder_applies_it_to_the_pose_block_only():
    env, cfg = _env("small"), _cfg("small")
    mode = cfg.ACTION_DEFAULT.mode
    windowed = env.WINDOWED_TICK_DIM * env.OBS_WINDOW_LEN
    pose_dim = env._POSE_FEAT_DIMS[mode]
    rng = np.random.default_rng(0)
    state = rng.normal(size=(2, 1, windowed + pose_dim)).astype(np.float32)
    raw_pose = jnp.asarray(state[:, 0, windowed:])
    enc = env.PlaceStateEncoder()
    variables = enc.init(jax.random.PRNGKey(0), {"state": jnp.asarray(state)})
    out = np.asarray(enc.apply(variables, {"state": jnp.asarray(state)}))
    assert out.shape == (2, cfg.ENCODER_DEFAULT.embed_dim + pose_dim)
    np.testing.assert_allclose(out[:, -pose_dim:], np.asarray(env.normalize_pose_block(raw_pose, mode)), atol=1e-5)
    assert not np.allclose(out[:, -pose_dim:], np.asarray(raw_pose))         # it really changed the pose values


def test_small_encoder_without_normalization_keeps_the_raw_pose(monkeypatch):
    env, cfg = _env("small"), _cfg("small")
    monkeypatch.setattr(cfg, "POSE_NORMALIZE", False)
    mode = cfg.ACTION_DEFAULT.mode
    windowed = env.WINDOWED_TICK_DIM * env.OBS_WINDOW_LEN
    pose_dim = env._POSE_FEAT_DIMS[mode]
    state = np.random.default_rng(1).normal(size=(1, 1, windowed + pose_dim)).astype(np.float32)
    enc = env.PlaceStateEncoder()
    out = np.asarray(enc.apply(enc.init(jax.random.PRNGKey(0), {"state": jnp.asarray(state)}), {"state": jnp.asarray(state)}))
    np.testing.assert_allclose(out[:, -pose_dim:], state[:, 0, windowed:], atol=1e-6)
