"""place_large_cam: the -0.1 out-of-range reward, the +0.01 alignment band and the pose normalization inside the policy encoder (the same as place_middle_cam). Pure functions and the encoder only:
no robot, no reward model files needed."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def test_alignment_band_and_out_of_range_reward_levels():
    """+0.01 while |x|,|y| <= 2 cm and |yaw| <= 5 deg in the jig frame (z, roll, pitch ignored); success 1.0 and the -0.1 hold penalty keep priority; the config refuses a bonus >= 1 - gamma."""
    from src.ptr.config import place_large_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_large_cam_env as env
    b = cfg.ALIGNMENT_BAND_DEFAULT
    assert (b.position_xy, b.reward) == (0.02, 0.01) and abs(b.yaw - np.radians(5.0)) < 1e-12
    assert cfg.STATE_RANGE_DEFAULT.out_of_range_reward == -0.1
    pose = lambda x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, yaw=0.0: np.array([x, y, z, rx, ry, yaw])
    band = env._in_alignment_band
    assert band(pose()) and band(pose(0.0199, -0.0199, yaw=np.radians(4.99)))
    assert not band(pose(x=0.0201)) and not band(pose(y=-0.0201)) and not band(pose(yaw=np.radians(5.1)))
    assert band(pose(z=0.04, rx=0.4, ry=-0.4))
    assert band(pose(yaw=2 * np.pi - np.radians(3.0))) and not band(pose(yaw=np.pi))
    f = env._apply_alignment_bonus
    assert f(0.0, False, True, True) == 0.01
    assert f(0.0, False, True, False) == 0.0
    assert f(1.0, True, True, True) == 1.0
    assert f(-0.1, False, False, True) == -0.1
    assert f(0.5, False, True, True) == 0.5
    both = lambda r, term, in_range, aligned: env._apply_alignment_bonus(env._apply_out_of_range_reward(r, term, in_range), term, in_range, aligned)
    assert [both(1.0, True, True, True), both(0.0, False, True, True), both(0.0, False, True, False), both(0.0, False, False, True)] == [1.0, 0.01, 0.0, -0.1]
    assert env._apply_out_of_range_reward(1.0, True, False) == 1.0            # a success step keeps its reward even if the box was left
    for bad in (0.03, 0.05, -0.01):
        with pytest.raises(ValueError):
            cfg.AlignmentBandConfig(reward=bad)
    for bad in (dict(position_xy=0.0), dict(yaw=0.0)):
        with pytest.raises(ValueError):
            cfg.AlignmentBandConfig(**bad)


def test_normalize_pose_block_puts_the_large_box_wall_at_one():
    """x, y, z -> (v - centre) / half-width of the (asymmetric) large state box; yaw [sin, cos] -> [sin / sin(wall), (cos - 1) / (1 - cos(wall))]. The wall is +-1, the box centre is 0."""
    from src.ptr.config import place_large_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_large_cam_env as env
    box = cfg.STATE_RANGE_DEFAULT
    lo, hi, wall = np.asarray(box.position_lo), np.asarray(box.position_hi), box.orientation_range
    centre = (lo + hi) / 2.0

    def block(p, yaw):
        return jnp.asarray(np.concatenate([p, [np.sin(yaw), np.cos(yaw)]]), jnp.float32)

    out = np.asarray(env.normalize_pose_block(block(centre, 0.0), "4D"))
    np.testing.assert_allclose(out, [0, 0, 0, 0, 0], atol=1e-6)               # centre, zero yaw -> all zero
    np.testing.assert_allclose(np.asarray(env.normalize_pose_block(block(hi, wall), "4D")), [1, 1, 1, 1, -1], atol=1e-5)
    np.testing.assert_allclose(np.asarray(env.normalize_pose_block(block(lo, -wall), "4D")), [-1, -1, -1, -1, -1], atol=1e-5)
    batch = jnp.stack([block(lo, 0.0), block(hi, 0.0)])[:, None, :]            # works on any leading shape
    assert env.normalize_pose_block(batch, "4D").shape == batch.shape


def test_state_encoder_gets_the_normalized_pose_and_the_flag_turns_it_off(monkeypatch):
    """The pose block that reaches the networks is normalized when POLICY_INPUT.pose_normalize is true, raw when false; the state size is the same either way."""
    import importlib
    from src.ptr.config import place_large_cam_config as cfg
    assert cfg.POLICY_INPUT_FT_ONLY.use_vision is False and cfg.POLICY_INPUT_DEFAULT.pose_normalize is True
    env = importlib.import_module("src.ptr.envs.mmt_online_rl_place_large_cam_env")
    layout = env.state_layout(cfg.ACTION_DEFAULT.mode)
    size = layout["size"][1]
    state = np.zeros((2, 1, size), np.float32)
    lo, hi = layout["pose"]
    state[:, 0, lo:lo + 3] = np.asarray(cfg.STATE_RANGE_DEFAULT.position_hi, np.float32)     # x, y, z at the wall
    state[:, 0, lo + 3] = 0.0                                                               # sin
    state[:, 0, lo + 4] = 1.0                                                               # cos
    enc = env.PlaceStateEncoder()
    obs = {"state": jnp.asarray(state)}
    params = enc.init(jax.random.PRNGKey(0), obs)
    out_norm = np.asarray(enc.apply(params, obs))
    monkeypatch.setattr(env, "POLICY_INPUT", dataclasses.replace(env.POLICY_INPUT, pose_normalize=False))
    out_raw = np.asarray(enc.apply(params, obs))
    assert out_norm.shape == out_raw.shape
    diff = np.abs(out_norm - out_raw).max(axis=0)
    assert diff.max() > 0.5                                                                 # the pose entries differ by about 1 - 0.03
    # the last 5 outputs are the pose block: normalized x, y, z at the wall are +1; raw they are the metres
    np.testing.assert_allclose(out_norm[0, -5:-2], [1.0, 1.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(out_raw[0, -5:-2], np.asarray(cfg.STATE_RANGE_DEFAULT.position_hi), atol=1e-6)
