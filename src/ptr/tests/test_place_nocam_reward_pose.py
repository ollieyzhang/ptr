"""place_middle / place_large (no camera) follow the cam tasks' pose normalization, held-step penalty and alignment band (2026-12-01)."""
import math

import numpy as np
import pytest

MODS = ("middle", "large")


def _load(task):
    import importlib
    cfg = importlib.import_module(f"src.ptr.config.place_{task}_config")
    env = importlib.import_module(f"src.ptr.envs.mmt_online_rl_place_{task}_env")
    return cfg, env


@pytest.mark.parametrize("task", MODS)
def test_config_defaults(task):
    cfg, _ = _load(task)
    assert cfg.DEFAULT.reward_mode == "sparse"
    assert cfg.STATE_RANGE_DEFAULT.out_of_range_reward == -0.1
    assert cfg.STATE_RANGE_DEFAULT.orientation_range == pytest.approx(0.15 * math.pi)
    assert cfg.POSE_NORMALIZE is True
    band = cfg.ALIGNMENT_BAND_DEFAULT
    assert (band.position_xy, band.reward) == (0.02, 0.01) and band.yaw == pytest.approx(math.radians(5))
    with pytest.raises(ValueError):
        cfg.AlignmentBandConfig(reward=0.03)   # must stay below 1 - gamma = 0.03


@pytest.mark.parametrize("task", MODS)
def test_normalize_pose_block_puts_the_box_wall_at_one(task):
    import jax.numpy as jnp
    cfg, env = _load(task)
    box = cfg.STATE_RANGE_DEFAULT
    lo, hi = np.asarray(box.position_lo, np.float32), np.asarray(box.position_hi, np.float32)
    w = box.orientation_range
    pose = lambda p, yaw: np.concatenate([p, [math.sin(yaw), math.cos(yaw)]]).astype(np.float32)
    f = env.normalize_pose_block
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(pose(hi, w)), "4D")), [1, 1, 1, 1, -1], atol=1e-5)      # upper wall, yaw wall: sin -> 1, cos -> -1
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(pose(lo, -w)), "4D")), [-1, -1, -1, -1, -1], atol=1e-5)
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(pose((hi + lo) / 2, 0.0)), "4D")), [0, 0, 0, 0, 0], atol=1e-5)   # box centre, no yaw
    batch = jnp.asarray(np.random.default_rng(0).normal(size=(4, 3, 5)).astype(np.float32) * 0.01)
    assert f(batch, "4D").shape == batch.shape


@pytest.mark.parametrize("task", MODS)
def test_reward_priority_success_then_held_then_band_then_zero(task):
    cfg, env = _load(task)
    oor, bonus = env._apply_out_of_range_reward, env._apply_alignment_bonus
    def step(r, terminated, in_range, in_band):
        return bonus(oor(r, terminated, in_range), terminated, in_range, in_band)
    assert step(1.0, True, False, True) == 1.0                  # success keeps 1.0, even on a held step
    assert step(0.0, False, False, True) == -0.1                # held step: penalty, no band bonus
    assert step(0.0, False, True, True) == 0.01                 # aligned, in range: band
    assert step(0.0, False, True, False) == 0.0                 # neither
    assert step(0.5, False, True, True) == 0.5                  # the band is a floor, never lowers a bigger reward


@pytest.mark.parametrize("task", MODS)
def test_alignment_band_limits(task):
    cfg, env = _load(task)
    b = env._in_alignment_band
    assert b(np.array([0.019, -0.019, -0.03, 0.3, -0.2, math.radians(4.9)]))        # z, roll, pitch are not checked
    assert not b(np.array([0.021, 0.0, 0.0, 0, 0, 0.0]))
    assert not b(np.array([0.0, -0.021, 0.0, 0, 0, 0.0]))
    assert not b(np.array([0.0, 0.0, 0.0, 0, 0, math.radians(5.1)]))
    assert b(np.array([0.0, 0.0, 0.0, 0, 0, 2 * math.pi - math.radians(4.0)]))       # yaw is wrapped to [-pi, pi]
