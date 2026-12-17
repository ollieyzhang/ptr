"""place_small policy-input features (2026-12-01): measured tip velocity next to the pose, a 20-tick window with a 120-number contact state (pretrained TCN, input scaler, 3 blocks),
slow online encoder updates, and the wider start range."""
import io
import contextlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.ptr.config import place_small_config as cfg
from src.ptr.envs import mmt_online_rl_place_small_env as env

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / cfg.ENCODER_DEFAULT.warmstart
needs_run = pytest.mark.skipif(not (RUN / "model_final.pt").exists(), reason="pretrained TCN run not on disk")
MODE = cfg.ACTION_DEFAULT.mode
POSE_DIM = env._POSE_FEAT_DIMS[MODE]
VEL_DIM = 4   # the width of the optional velocity block (VELOCITY_FEATURE, off by default since 2026-12-02)
WINDOWED = env.WINDOWED_TICK_DIM * env.OBS_WINDOW_LEN
EMBED = cfg.ENCODER_DEFAULT.embed_dim


@pytest.fixture
def legacy_features(monkeypatch):
    """The 2026-12-01 state: the absolute pose and the measured velocity (both optional since 2026-12-02)."""
    monkeypatch.setattr(cfg, "VELOCITY_FEATURE", True)
    monkeypatch.setattr(cfg, "POSE_RELATIVE_TO_START", False)


AUG = cfg.PoseOffsetAugmentConfig(radius_xyz=0.03, max_yaw_deg=5.0)   # the offset ranges (off by default now)


def test_config_defaults():
    e = cfg.ENCODER_DEFAULT
    assert (e.obs_window_len, e.embed_dim, e.frozen, e.lr_scale) == (20, 120, False, 0.1)
    assert cfg.VELOCITY_FEATURE is False and cfg.POSE_NORMALIZE is True and cfg.POSE_RELATIVE_TO_START is True
    assert env.OBS_WINDOW_LEN == 20 and MODE == "4D" and POSE_DIM == 5 and env.velocity_feature_dim(MODE) == 0
    assert not cfg.POSE_OFFSET_AUGMENT_DEFAULT.enabled and env.PlaceSmallEnv.batch_augment_fn is None


def test_encoder_config_validation():
    import dataclasses
    for kw in ({"obs_window_len": 0}, {"embed_dim": 0}, {"lr_scale": -0.1}):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg.ENCODER_DEFAULT, **kw)


def test_velocity_is_zero_on_the_first_tick_and_a_finite_difference_after():
    pose0 = np.array([0.01, -0.02, 0.03, 0.0, 0.0, 0.10])
    assert np.all(env.target_frame_velocity(pose0, None, 0.2, "4D") == 0) and env.target_frame_velocity(pose0, None, 0.2, "4D").shape == (4,)
    pose1 = pose0 + np.array([0.005, 0.0, -0.01, 0.0, 0.0, 0.04])
    np.testing.assert_allclose(env.target_frame_velocity(pose1, pose0, 0.2, "4D"), [0.025, 0.0, -0.05, 0.2], atol=1e-6)
    np.testing.assert_allclose(env.target_frame_velocity(pose1, pose0, 0.2, "3D"), [0.025, 0.0, 0.2], atol=1e-6)


def test_velocity_yaw_difference_is_wrapped():
    a = np.array([0, 0, 0, 0, 0, np.pi - 0.01]); b = np.array([0, 0, 0, 0, 0, -np.pi + 0.01])
    assert env.target_frame_velocity(b, a, 1.0, "4D")[3] == pytest.approx(0.02, abs=1e-6)   # +0.02 rad across the +-pi seam, not -6.26


def test_a_constant_pose_offset_does_not_change_the_velocity():
    rng = np.random.default_rng(0)
    p0, p1 = rng.normal(size=6) * 0.01, rng.normal(size=6) * 0.01
    offset = np.array([0.025, -0.013, 0.01, 0.0, 0.0, 0.05])
    np.testing.assert_allclose(env.target_frame_velocity(p1 + offset, p0 + offset, 0.2, "4D"),
                               env.target_frame_velocity(p1, p0, 0.2, "4D"), atol=1e-5)


def test_velocity_normalization_uses_the_maximum_speeds():
    v = jnp.asarray([[env.MAX_SPEED, -env.MAX_SPEED, 0.5 * env.MAX_SPEED, env.MAX_ANGULAR_SPEED]], jnp.float32)
    np.testing.assert_allclose(np.asarray(env.normalize_velocity_block(v, "4D")), [[1.0, -1.0, 0.5, 1.0]], atol=1e-5)
    assert env.normalize_velocity_block(jnp.zeros((3, 7, 4)), "4D").shape == (3, 7, 4)


def test_state_dimensions(legacy_features):
    e = env.PlaceSmallEnv(fake_env=True)
    assert e.cfg.state_dim == WINDOWED + POSE_DIM + VEL_DIM == 20 * 246 + 5 + 4 == 4929
    obs, _ = e.reset(seed=0)
    assert obs["state"].shape[-1] == 4929


def _state(batch=2, seed=0):
    return np.random.default_rng(seed).normal(size=(batch, 1, WINDOWED + POSE_DIM + VEL_DIM)).astype(np.float32)


@needs_run
def test_policy_input_is_129_wide_and_normalizes_pose_and_velocity(legacy_features):
    state = _state()
    enc = env.PlaceStateEncoder()
    variables = enc.init(jax.random.PRNGKey(0), {"state": jnp.asarray(state)})
    out = np.asarray(enc.apply(variables, {"state": jnp.asarray(state)}))
    assert out.shape == (2, EMBED + POSE_DIM + VEL_DIM) == (2, 129)
    tail = jnp.asarray(state[:, 0, WINDOWED:])
    np.testing.assert_allclose(out[:, EMBED:EMBED + POSE_DIM], np.asarray(env.normalize_pose_block(tail[:, :POSE_DIM], MODE)), atol=1e-5)
    np.testing.assert_allclose(out[:, EMBED + POSE_DIM:], np.asarray(env.normalize_velocity_block(tail[:, POSE_DIM:], MODE)), atol=1e-5)


@needs_run
def test_input_scaler_matches_the_saved_scaler():
    import pickle
    mean, std, clip = env._load_input_scaler(str(RUN))
    sc = pickle.load(open(RUN / "scaler.pkl", "rb"))
    assert mean.shape == std.shape == (env.WINDOWED_TICK_DIM,) and clip == sc["clip_value"]
    np.testing.assert_allclose(mean, sc["mean_"], rtol=1e-6)


@needs_run
def test_converted_flax_encoder_equals_the_torch_tcn_embedding():
    """The 3-block, 120-number TCN: the Flax encoder with the converted weights must give the torch model's embedding on a z-scored window."""
    import torch
    from src.ptr.rewards.place import contact_state_tcn as tcn
    ckpt = torch.load(RUN / "model_final.pt", map_location="cpu", weights_only=False)
    net = tcn._build_model(ckpt["input_dim"], window=env.OBS_WINDOW_LEN, embed_dim=EMBED)
    net.load_state_dict(ckpt["model_state_dict"]); net.eval()
    assert len(net.blocks) == 3
    x = np.random.default_rng(3).normal(size=(4, env.OBS_WINDOW_LEN, env.WINDOWED_TICK_DIM)).astype(np.float32)
    with torch.no_grad():
        want = net.embed(torch.from_numpy(x)).numpy()
    params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), env.pretrained_contact_encoder_params(RUN))
    tcn_cfg = env._tcn_config_for_window(env.OBS_WINDOW_LEN)
    flax_enc = env.ContactStateEncoder(num_channels=tuple(tcn_cfg["num_channels"]), kernel_size=tcn_cfg["kernel_size"],
                                       dilation_base=tcn_cfg["dilation_base"], contact_embed_dim=EMBED, frozen=False)
    got = np.asarray(flax_enc.apply({"params": params}, jnp.asarray(x)))
    assert got.shape == (4, EMBED)
    np.testing.assert_allclose(got, want, atol=2e-4, rtol=1e-3)


def test_slow_encoder_update_scale():
    assert env.PlaceStateEncoder.param_lr_scales == {"ContactStateEncoder_0": 0.1}


@needs_run
def test_agent_builds_with_warm_start_and_the_slow_encoder_rate():
    from src.ptr.training import mmt_online_rl as train
    e = env.PlaceSmallEnv(fake_env=True)
    agent = train.make_sac_state_agent(0, e.observation_space.sample(), e.action_space.sample(), discount=0.97,
                                       encoder_cls=env.PlaceStateEncoder)
    got = agent.state.params["modules_actor"]["encoder"]["ContactStateEncoder_0"]
    want = env.pretrained_contact_encoder_params(RUN)
    np.testing.assert_allclose(np.asarray(got["Dense_0"]["kernel"]), want["Dense_0"]["kernel"], atol=1e-6)   # the pretrained weights are in
    assert np.asarray(got["Dense_0"]["kernel"]).shape == (32, EMBED)
    assert "_FlaxCausalTemporalBlock_2" in got                                                                 # all three blocks
    assert not env.PlaceStateEncoder().frozen
    actions = agent.sample_actions(observations=e.observation_space.sample(), seed=jax.random.PRNGKey(1), argmax=True)
    assert np.asarray(actions).shape[-1] == 4


def test_new_start_range_around_the_seated_pose():
    e = env.PlaceSmallEnv(fake_env=True); e.reset(seed=0)
    with contextlib.redirect_stdout(io.StringIO()):
        b = np.array([e._sample_target_bias() for _ in range(3000)])
    assert b[:, 0].min() >= -0.025 - 1e-9 and b[:, 0].max() <= 0.025 + 1e-9 and b[:, 0].max() > 0.022 and b[:, 0].min() < -0.022
    assert b[:, 1].min() >= -0.025 - 1e-9 and b[:, 1].max() <= 0.025 + 1e-9
    assert b[:, 2].min() >= 0.03 - 1e-9 and b[:, 2].max() <= 0.06 + 1e-9 and b[:, 2].max() > 0.057   # z: 3 to 6 cm above the seat, always above the jig
    assert np.abs(b[:, 5]).max() <= np.radians(5) + 1e-9 and np.abs(b[:, 5]).max() > np.radians(4.5)
    assert np.all(b[:, 3:5] == 0)


def _structured(x, y, z, yaw):
    return {"cartesian": {"chassis_T_right_gripper_tip": [x, y, z, 0.0, 0.0, yaw]}}


def test_assemble_state_appends_the_measured_velocity_and_reset_clears_it(legacy_features):
    e = env.PlaceSmallEnv(fake_env=True)
    e.reset(seed=0)
    dt = e.control_period
    s0 = env.assemble_state(e, _structured(0.00, 0.00, 0.03, 0.00))
    s1 = env.assemble_state(e, _structured(0.005, 0.00, 0.02, 0.04))
    s2 = env.assemble_state(e, _structured(0.005, -0.004, 0.02, 0.04))
    assert s0.shape == s1.shape == s2.shape == (4929,)
    np.testing.assert_allclose(s0[-VEL_DIM:], 0.0, atol=1e-7)                                                      # first tick: no previous pose
    np.testing.assert_allclose(s1[-VEL_DIM:], [0.005 / dt, 0.0, -0.01 / dt, 0.04 / dt], rtol=1e-4, atol=1e-6)     # actual motion, target frame
    np.testing.assert_allclose(s2[-VEL_DIM:], [0.0, -0.004 / dt, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(s1[WINDOWED:WINDOWED + 3], [0.005, 0.0, 0.02], atol=1e-6)                           # the raw pose block is unchanged
    e.reset(seed=1)                                                                                                # a new episode forgets the previous pose
    s3 = env.assemble_state(e, _structured(0.03, 0.03, 0.03, 0.0))
    np.testing.assert_allclose(s3[-VEL_DIM:], 0.0, atol=1e-7)


# ---- learner-side pose-offset augmentation (PoseOffsetAugment, the place_middle_cam design with ranges) ----
import dataclasses  # noqa: E402

from flax.core.frozen_dict import freeze  # noqa: E402


def _batch(n, seed=0):
    rng = np.random.default_rng(seed)
    D = WINDOWED + POSE_DIM + VEL_DIM
    s = rng.normal(size=(n, 1, D)).astype(np.float32); s2 = rng.normal(size=(n, 1, D)).astype(np.float32)
    for x in (s, s2):                                              # a valid pose block: x, y, z (m), sin yaw, cos yaw
        x[..., WINDOWED:WINDOWED + 3] *= 0.01
        yaw = rng.uniform(-0.2, 0.2, size=(n, 1))
        x[..., WINDOWED + 3] = np.sin(yaw); x[..., WINDOWED + 4] = np.cos(yaw)
    return freeze({"observations": {"state": s}, "next_observations": {"state": s2}, "actions": np.zeros((n, 4), np.float32)}), s, s2


def test_augment_config_and_hook():
    c = AUG
    assert (c.radius_xyz, c.max_yaw_deg, c.enabled) == (0.03, 5.0, True)
    with pytest.raises(ValueError):
        dataclasses.replace(c, radius_xyz=-0.01)
    assert not dataclasses.replace(c, radius_xyz=0.0, max_yaw_deg=0.0).enabled


def test_offset_is_inside_a_3cm_ball_and_a_5deg_yaw_range():
    batch, s, _ = _batch(20000)
    out = env.PoseOffsetAugment(AUG, MODE)(batch)
    s_new = np.asarray(out["observations"]["state"])
    d = s_new[..., WINDOWED:WINDOWED + 3] - s[..., WINDOWED:WINDOWED + 3]                   # the xyz offset of every transition
    r = np.linalg.norm(d, axis=-1)
    assert r.max() <= 0.03 + 1e-5 and r.max() > 0.0285                                       # 3 cm in TOTAL, and the ball is filled up to its wall
    assert abs(r.mean() - 0.75 * 0.03) < 0.001                                               # uniform over the volume: mean radius = 3/4 R
    assert np.all(np.abs(d.mean(axis=(0, 1))) < 0.0007) and np.all(d.std(axis=(0, 1)) > 0.01)   # symmetric, and z moves as much as x and y
    yaw0 = np.arctan2(s[..., WINDOWED + 3], s[..., WINDOWED + 4]); yaw1 = np.arctan2(s_new[..., WINDOWED + 3], s_new[..., WINDOWED + 4])
    dyaw = np.degrees(yaw1 - yaw0)
    assert np.abs(dyaw).max() <= 5.0 + 1e-3 and np.abs(dyaw).max() > 4.9 and abs(dyaw.mean()) < 0.1
    np.testing.assert_allclose(s_new[..., WINDOWED + 3] ** 2 + s_new[..., WINDOWED + 4] ** 2, 1.0, atol=1e-5)   # still a unit [sin, cos]


def test_state_and_next_state_get_the_same_offset_and_nothing_else_changes():
    batch, s, s2 = _batch(512, seed=1)
    out = env.PoseOffsetAugment(AUG, MODE)(batch)
    a, b = np.asarray(out["observations"]["state"]), np.asarray(out["next_observations"]["state"])
    np.testing.assert_allclose(a[..., WINDOWED:WINDOWED + 3] - s[..., WINDOWED:WINDOWED + 3], b[..., WINDOWED:WINDOWED + 3] - s2[..., WINDOWED:WINDOWED + 3], atol=1e-6)
    yaw = lambda x: np.arctan2(x[..., WINDOWED + 3], x[..., WINDOWED + 4])
    w = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    np.testing.assert_allclose(w(yaw(a) - yaw(s)), w(yaw(b) - yaw(s2)), atol=1e-5)          # the move between the two poses stays exact
    np.testing.assert_array_equal(a[..., :WINDOWED], s[..., :WINDOWED])                       # the contact window is untouched
    np.testing.assert_array_equal(a[..., WINDOWED + POSE_DIM:], s[..., WINDOWED + POSE_DIM:])   # and so is the velocity block
    np.testing.assert_array_equal(np.asarray(out["actions"]), np.asarray(batch["actions"]))


def test_each_call_is_a_fresh_draw_and_disabled_passes_through():
    batch, s, _ = _batch(64, seed=2)
    aug = env.PoseOffsetAugment(AUG, MODE)
    first, second = np.asarray(aug(batch)["observations"]["state"]), np.asarray(aug(batch)["observations"]["state"])
    assert not np.allclose(first[..., WINDOWED:WINDOWED + 3], second[..., WINDOWED:WINDOWED + 3])
    off = env.PoseOffsetAugment(dataclasses.replace(AUG, radius_xyz=0.0, max_yaw_deg=0.0), MODE)
    assert off(batch) is batch


def test_3d_mode_offsets_x_and_y_only_inside_a_disc():
    n_pos, D = 2, 30
    rng = np.random.default_rng(4)
    s = rng.normal(size=(5000, 1, D)).astype(np.float32); s[..., 10:12] = 0.0; s[..., 12] = 0.0; s[..., 13] = 1.0
    out, _ = env._offset_poses(jnp.asarray(s), jnp.asarray(s), jax.random.PRNGKey(0), pose_lo=10, mode="3D", radius_xyz=0.03, max_yaw=np.radians(5))
    d = np.asarray(out)[..., 10:12]
    assert np.linalg.norm(d, axis=-1).max() <= 0.03 + 1e-5 and abs(np.linalg.norm(d, axis=-1).mean() - (2 / 3) * 0.03) < 0.001   # disc: mean radius 2/3 R
    np.testing.assert_array_equal(np.asarray(out)[..., :10], s[..., :10])


# ---- the asymmetric state box (2026-12-01): x, y +-5 cm, z from 8 cm above the seat (-0.08) to 2 cm below it (+0.02) ----
def _in_range(monkeypatch, pos, v):
    """env._within_state_range for a tip at ``pos`` (target frame = chassis frame here) commanded with linear velocity ``v`` for one control period."""
    e = env.PlaceSmallEnv(fake_env=True)
    monkeypatch.setattr(env, "_eef_target_T_chassis", lambda status: np.zeros(6))
    e._status = {}
    e.current_ee_pose = lambda: np.array([*pos, 0.0, 0.0, 0.0], np.float64)
    return e._within_state_range(np.array([*v, 0.0, 0.0, 0.0], np.float32))


def test_state_box_values():
    b = cfg.STATE_RANGE_DEFAULT
    assert b.position_lo == (-0.05, -0.05, -0.08) and b.position_hi == (0.05, 0.05, 0.02)
    assert env.STATE_RANGE == 0.05                                                    # the scalar scale of the optional distance shaping is unchanged
    centre = (np.asarray(b.position_hi) + np.asarray(b.position_lo)) / 2
    np.testing.assert_allclose(centre, [0.0, 0.0, -0.03], atol=1e-9)                  # the pose normalization centre in z moved with the box


def test_a_start_up_to_8cm_above_the_seat_can_move(monkeypatch):
    assert _in_range(monkeypatch, (0.0, 0.0, -0.07), (0, 0, 0))                       # the old +-5 cm cube would hold this start for ever
    assert _in_range(monkeypatch, (0.0, 0.0, -0.06), (0, 0, 0.025))                   # moving toward the seat
    assert not _in_range(monkeypatch, (0.0, 0.0, -0.079), (0, 0, -0.025))             # but not further up through the top (-8 cm)
    assert not _in_range(monkeypatch, (0.0, 0.0, -0.09), (0, 0, 0.0))                 # a tip already above the top stays held


def test_the_bottom_wall_is_2cm_below_the_seat(monkeypatch):
    assert _in_range(monkeypatch, (0.0, 0.0, 0.01), (0, 0, 0.025))                    # 1 cm below the seat -> 1.5 cm: inside
    assert not _in_range(monkeypatch, (0.0, 0.0, 0.016), (0, 0, 0.025))               # would reach 2.1 cm below the seat: held


def test_x_and_y_walls_are_still_5cm(monkeypatch):
    assert not _in_range(monkeypatch, (0.049, 0.0, -0.03), (0.025, 0, 0))
    assert not _in_range(monkeypatch, (0.0, -0.049, -0.03), (0, -0.025, 0))
    assert _in_range(monkeypatch, (0.0, 0.049, -0.03), (0, -0.025, 0))                # moving back inside is allowed
    assert _in_range(monkeypatch, (-0.051, 0.0, -0.03), (0.025, 0, 0))               # a tip just outside may return toward the box


# ---- pose relative to the episode's start pose (POSE_RELATIVE_TO_START, 2026-12-02) ----
def test_default_state_is_the_window_plus_the_relative_pose_only():
    e = env.PlaceSmallEnv(fake_env=True)
    assert e.cfg.state_dim == WINDOWED + POSE_DIM == 4925
    obs, _ = e.reset(seed=0)
    assert obs["state"].shape[-1] == 4925


def test_pose_block_is_relative_to_the_first_pose_of_the_episode():
    e = env.PlaceSmallEnv(fake_env=True)
    e.reset(seed=0)
    s0 = env.assemble_state(e, _structured(0.011, -0.02, -0.045, 0.03))
    s1 = env.assemble_state(e, _structured(0.015, -0.02, -0.035, 0.07))
    p0, p1 = s0[WINDOWED:], s1[WINDOWED:]
    np.testing.assert_allclose(p0, [0, 0, 0, 0, 1], atol=1e-7)                                      # first tick: exactly zero displacement
    np.testing.assert_allclose(p1[:3], [0.004, 0.0, 0.01], atol=1e-6)
    np.testing.assert_allclose(p1[3:], [np.sin(0.04), np.cos(0.04)], atol=1e-6)                     # relative yaw
    e.reset(seed=1)                                                                                  # a new episode takes a new start pose
    s2 = env.assemble_state(e, _structured(0.03, 0.03, -0.03, 0.0))
    np.testing.assert_allclose(s2[WINDOWED:], [0, 0, 0, 0, 1], atol=1e-7)


def test_a_constant_jig_frame_error_does_not_change_the_state():
    def run(shift):
        e = env.PlaceSmallEnv(fake_env=True)
        e.reset(seed=0)
        return [env.assemble_state(e, _structured(0.011 + shift[0] + k * 0.002, -0.02 + shift[1], -0.045 + shift[2] + k * 0.003, 0.03 + shift[3]))[WINDOWED:] for k in range(4)]
    for a, b in zip(run((0, 0, 0, 0)), run((0.02, -0.025, 0.015, 0.08))):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_relative_yaw_is_wrapped():
    e = env.PlaceSmallEnv(fake_env=True)
    e.reset(seed=0)
    env.assemble_state(e, _structured(0, 0, 0, 3.1))
    s = env.assemble_state(e, _structured(0, 0, 0, -3.1))
    np.testing.assert_allclose(s[WINDOWED + 3:], [np.sin(2 * np.pi - 6.2), np.cos(6.2)], atol=1e-6)    # the short way round (0.083 rad)


@needs_run
def test_relative_pose_is_scaled_by_the_travel_scale_with_centre_zero():
    n = jnp.asarray([0.05, -0.05, 0.08, 0.0, 1.0], jnp.float32)
    np.testing.assert_allclose(np.asarray(env.normalize_pose_block(n, MODE)), [1, -1, 1, 0, 0], atol=1e-6)
    state = _state()[..., : WINDOWED + POSE_DIM]
    enc = env.PlaceStateEncoder()
    out = np.asarray(enc.apply(enc.init(jax.random.PRNGKey(0), {"state": jnp.asarray(state)}), {"state": jnp.asarray(state)}))
    assert out.shape == (2, EMBED + POSE_DIM) == (2, 125)
