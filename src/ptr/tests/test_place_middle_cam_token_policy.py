"""Token-mode policy of place_middle_cam (POLICY_INPUT: use_vision=True, pool = attention | fixed_map): observation space, the two poolers inside the agent, warm starts, learning-rate scales,
real gradient updates from a TokenReplayBuffer, and the env's token-window helper. Needs no robot (fake env); builds the reward classifier from the files in data/ (skipped if they are missing)."""
from __future__ import annotations

import dataclasses
import importlib
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CFG = "src.ptr.config.place_middle_cam_config"
ENV = "src.ptr.envs.mmt_online_rl_place_middle_cam_env"
needs_data = pytest.mark.skipif(not (_REPO_ROOT / "data/vision_color_cue/fused_frozen_attn/resnet18/middle/holeA.pt").exists(), reason="reward model files not in data/")


@pytest.fixture
def token_env(monkeypatch):
    """Reload the env module with POLICY_INPUT patched (the config is read at import), restore afterwards. The mmt_zebase gains tag check is bypassed (that tag does not exist yet; a missing tag makes the env raise)."""
    cfg = importlib.import_module(CFG)
    monkeypatch.setattr(cfg, "_find_zebase_root", lambda: None)          # "no checkout" (like the robot): check_zebase_gains returns "NOT verified" instead of reading the missing tag
    orig, orig_fusion = cfg.POLICY_INPUT_DEFAULT, cfg.FUSION_REWARD_DEFAULT
    cfg.FUSION_REWARD_DEFAULT = dataclasses.replace(orig_fusion, run_dir="data/vision_color_cue/fused_frozen_attn/resnet18/middle")    # the vision policy needs the frozen-attention reward as its ResNet source (the config may point at the F/T-only reward)

    def build(pool, preset=None, **kw):
        base = preset or (cfg.POLICY_INPUT_RESNET_TCN if pool == "resnet_tcn" else cfg.POLICY_INPUT_ATTENTION)       # presets of the two arms; "frozen" / "fixed_map" start from the attention one; ``preset`` = e.g. the joint arm
        cfg.POLICY_INPUT_DEFAULT = dataclasses.replace(base, use_vision=True, pool=pool, **kw)
        mod = importlib.reload(importlib.import_module(ENV))
        return mod, mod.PlaceMiddleCamEnv(arm="right", fake_env=True, enable_compliance=False)
    yield build
    cfg.POLICY_INPUT_DEFAULT, cfg.FUSION_REWARD_DEFAULT = orig, orig_fusion
    importlib.reload(importlib.import_module(ENV))


def episode_buffer(env, n_ticks=40, capacity=32):
    """A TokenReplayBuffer filled with one random episode of the env's observation space (coherent windows: next window = obs window shifted)."""
    from src.ptr.training.token_replay_buffer import TokenReplayBuffer, token_obs_keys
    sp, rng = env.observation_space, np.random.default_rng(0)
    keys = token_obs_keys(sp)
    buf = TokenReplayBuffer(sp, env.action_space, capacity=capacity, token_keys=keys, frame_overhead=8.0)
    ticks = {k: rng.normal(size=(n_ticks + 1, *sp[k].shape[1:])).astype(np.float16) for k in keys}
    win = lambda k, t: ticks[k][[max(0, t - sp[k].shape[0] + 1 + j) for j in range(sp[k].shape[0])]]
    for t in range(n_ticks):
        o = {"state": sp["state"].sample(), **{k: win(k, t) for k in keys}}
        n = {"state": sp["state"].sample(), **{k: win(k, t + 1) for k in keys}}
        buf.insert(dict(observations=o, next_observations=n, actions=env.action_space.sample(), rewards=float(rng.normal()), masks=1.0, dones=False))
    return buf


@needs_data
@pytest.mark.parametrize("pool", ["attention", "fixed_map"])
def test_agent_with_trainable_pooler(token_env, pool):
    from src.ptr.training.mmt_online_rl import make_sac_state_agent
    mod, env = token_env(pool)
    sp = env.observation_space
    assert set(sp.spaces) == {"state", "vision_A", "vision_B"}
    assert sp["vision_A"].shape == (5, 196, 256) and sp["vision_B"].shape == (5, 252, 256) and sp["vision_A"].dtype == np.float16
    layout = mod.state_layout(mod.place_config.ACTION_DEFAULT.mode)
    assert "vision" not in layout and layout["size"][1] == sp["state"].shape[-1]
    agent = make_sac_state_agent(0, sp.sample(), env.action_space.sample(), discount=0.97, ensemble_size=2, encoder_cls=mod.PlaceStateEncoder)
    enc = agent.state.params["modules_actor"]["encoder"]
    assert {"pool_A", "pool_B", "vision", "ContactStateEncoder_0"} <= set(enc)
    assert mod.PlaceStateEncoder.param_lr_scales["pool_A"] == mod.POLICY_INPUT.encoder_lr_scale
    if pool == "attention":                                   # starts from the reward model's attention
        from src.ptr.rewards.place.jax_attention_pool import load_pool
        _, ref, _ = load_pool(_REPO_ROOT / "data/vision_color_cue/fused_frozen_attn/resnet18/middle/holeB.pt")
        assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(enc["pool_B"]), jax.tree_util.tree_leaves(ref["params"])))
    obs = sp.sample()                                          # acting on one unbatched observation
    a = agent.sample_actions(observations=jax.device_put(obs), seed=jax.random.PRNGKey(1), argmax=False)
    assert np.isfinite(np.asarray(a)).all()
    buf = episode_buffer(env)
    before = jax.tree_util.tree_map(np.asarray, agent.state.params["modules_actor"]["encoder"])
    for _ in range(3):
        agent, info = agent.update(buf.sample(16))
    leaves = [np.asarray(v) for v in jax.tree_util.tree_leaves(info)]
    assert leaves and all(np.isfinite(l).all() for l in leaves if l.dtype.kind in 'fc')       # losses and q statistics are finite
    after = jax.tree_util.tree_map(np.asarray, agent.state.params["modules_actor"]["encoder"])
    moved = lambda name: max(float(np.abs(x - y).max()) for x, y in zip(jax.tree_util.tree_leaves(before[name]), jax.tree_util.tree_leaves(after[name])))
    assert moved("pool_A") > 0 and moved("pool_B") > 0 and moved("vision") > 0                 # the pooler and the head are trained by the critic loss
    assert moved("ContactStateEncoder_0") == 0                                                  # the contact encoder is frozen in ENCODER_DEFAULT


def test_pooler_math():
    from src.ptr.rewards.place.jax_poolers import POOLS, FixedMapPool
    assert POOLS == ("attention", "fixed_map")
    x = np.random.default_rng(0).normal(size=(3, 7, 4)).astype(np.float32)
    fm = FixedMapPool(n_feat=2, d_out=6)
    p = fm.init(jax.random.PRNGKey(0), x)
    z = np.einsum("bnc,nck->bck", x, np.asarray(p["params"]["kernel"])).reshape(3, 8)             # z[c, k] = sum_n F[n, c] W[n, c, k]
    d = p["params"]["dense"]
    h = z @ np.asarray(d["kernel"]) + np.asarray(d["bias"])
    h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)
    n = p["params"]["norm"]
    assert np.allclose(fm.apply(p, x), np.tanh(h * np.asarray(n["scale"]) + np.asarray(n["bias"])), atol=1e-5)
    assert fm.apply(p, x[0]).shape == (6,) and fm.apply(p, np.stack([x, x])).shape == (2, 3, 6)  # free leading dims


@needs_data
def test_token_window_helper(token_env):
    mod, _ = token_env("attention")
    rng = np.random.default_rng(0)
    ticks = [{h: rng.normal(size=(n, 256)).astype(np.float16) for h, n in (("A", 196), ("B", 252))} for _ in range(4)]
    env = SimpleNamespace(_status={"t": 0}, _last_tokens=None, _token_window={h: deque(maxlen=5) for h in "AB"}, _vision_source=SimpleNamespace(encode_tokens=lambda s: ticks[s["t"]]))
    o0 = mod._vision_token_obs(env)
    assert o0["vision_A"].shape == (5, 196, 256) and o0["vision_B"].dtype == np.float16
    assert all(np.array_equal(o0["vision_A"][j], ticks[0]["A"]) for j in range(5))              # first tick of an episode: the window is padded by repeating it
    env._status = {"t": 1}
    o1 = mod._vision_token_obs(env)
    assert np.array_equal(o1["vision_B"][-1], ticks[1]["B"]) and np.array_equal(o1["vision_B"][-2], ticks[0]["B"])
    env._vision_source.encode_tokens = lambda s: None                                           # a camera not seen: reuse the previous tick
    o2 = mod._vision_token_obs(env)
    assert np.array_equal(o2["vision_A"][-1], ticks[1]["A"])


@needs_data
def test_frozen_mode_keeps_the_plain_buffer_setup(token_env):
    """pool="frozen" (the tagged plain-buffer setup): state-only observation with the vision window (5 ticks x 512) inside, no token keys, plain ReplayBufferDataStore."""
    from src.ptr.training.mmt_online_rl import FLAGS, _new_buffer, make_sac_state_agent
    from src.ptr.training.token_replay_buffer import token_obs_keys
    mod, env = token_env("frozen")
    layout = mod.state_layout(mod.place_config.ACTION_DEFAULT.mode)
    assert set(env.observation_space.spaces) == {"state"} and token_obs_keys(env.observation_space) == ()
    assert layout["vision"][1] - layout["vision"][0] == 5 * 512 and layout["size"][1] == env.observation_space["state"].shape[-1]
    assert "pool_A" not in mod.PlaceStateEncoder.param_lr_scales
    agent = make_sac_state_agent(0, env.observation_space.sample(), env.action_space.sample(), discount=0.97, ensemble_size=2, encoder_cls=mod.PlaceStateEncoder)
    assert {"vision", "ContactStateEncoder_0"} <= set(agent.state.params["modules_actor"]["encoder"])
    FLAGS(["pytest", "--replay_buffer_capacity=10"])                      # the buffer factory reads the training script's flags
    assert type(_new_buffer(env)).__name__ == "ReplayBufferDataStore"


def test_default_setup_is_the_joint_arm_and_stage_1_is_still_available():
    cfg = importlib.import_module(CFG)
    d = cfg.POLICY_INPUT_DEFAULT
    assert d == cfg.POLICY_INPUT_JOINT and d.joint and cfg.ENCODER_DEFAULT.frozen is True          # 2026-11-19: the next run uses the frozen joint F/T + vision TCN
    s1 = dataclasses.replace(cfg.POLICY_INPUT_RESNET_TCN, use_vision=False)                        # stage 1 (tag place_middle_cam_ftfrozen) = this replace
    assert not s1.joint and s1.use_ft and not s1.use_vision and s1.pool == "resnet_tcn" and (s1.n_cameras, s1.camera_feat_dim) == (2, 512)
    j = cfg.POLICY_INPUT_JOINT
    assert j.joint and j.use_ft and j.use_vision and j.pool == "resnet_tcn" and j.joint_frozen and (j.joint_embed_dim, j.joint_channels, j.vision_window) == (60, 64, 5)
    for bad in (dict(use_ft=False), dict(use_vision=False), dict(pool="attention", camera_feat_dim=256), dict(joint_warmstart=None), dict(vision_window=4)):
        with pytest.raises(ValueError):
            dataclasses.replace(j, **bad)                                          # the joint arm needs both inputs, ResNet features, 5 ticks and a trained encoder


@needs_data
def test_joint_encoder_is_frozen_loads_the_trained_weights_and_equals_the_direct_model(token_env):
    """The policy's PlaceStateEncoder in joint mode: only a 'joint' param subtree; warm-started with the saved weights; its first 60 outputs = the JointEncoder applied by hand to the z-scored
    contact window + the camera window; the pose block is normalized (normalize_pose_block); zero gradient (frozen)."""
    import flax.serialization
    from src.ptr.training.mmt_online_rl import make_sac_state_agent
    cfg = importlib.import_module(CFG)
    j = Path(cfg.POLICY_INPUT_JOINT.joint_warmstart)
    if not (j / "joint_encoder.msgpack").exists():
        pytest.skip("trained joint encoder not in data/")
    mod, env = token_env("resnet_tcn", preset=cfg.POLICY_INPUT_JOINT)
    assert mod.POLICY_INPUT.joint and mod.PlaceStateEncoder.frozen is True and mod.PlaceStateEncoder.warmstart_checkpoint == str(j)
    assert set(env.observation_space.spaces) == {"state"} and not mod.TOKEN_MODE
    agent = make_sac_state_agent(0, env.observation_space.sample(), env.action_space.sample(), discount=0.97, ensemble_size=2, encoder_cls=mod.PlaceStateEncoder)
    enc = agent.state.params["modules_actor"]["encoder"]
    assert list(enc) == ["joint"]
    saved = flax.serialization.msgpack_restore((j / "joint_encoder.msgpack").read_bytes())
    for a, b in zip(jax.tree_util.tree_leaves(enc["joint"]), jax.tree_util.tree_leaves(saved)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-6)               # warm-started with exactly the trained weights
    layout = mod.state_layout(mod.place_config.ACTION_DEFAULT.mode)
    s = np.random.default_rng(0).normal(size=(3, 1, layout["size"][1])).astype(np.float32)
    s[..., layout["contact"][0]:layout["contact"][1]] *= 5.0
    out = np.asarray(mod.PlaceStateEncoder().apply({"params": enc}, {"state": jnp.asarray(s)}))
    n_pose = layout["pose"][1] - layout["pose"][0]
    assert out.shape == (3, 60 + n_pose)
    np.testing.assert_allclose(out[:, 60:], np.asarray(mod.normalize_pose_block(jnp.asarray(s[:, 0, layout["pose"][0]:layout["pose"][1]]), mod.place_config.ACTION_DEFAULT.mode)), rtol=1e-6, atol=1e-6)   # the pose block is scaled
    mean, std, clip = mod._load_input_scaler(str(j))
    contact = np.clip((s[:, 0, layout["contact"][0]:layout["contact"][1]].reshape(3, 5, mod.WINDOWED_TICK_DIM) - mean) / std, -clip, clip)
    vision = s[:, 0, layout["vision"][0]:layout["vision"][1]].reshape(3, 5, mod.VISION_TICK_DIM)
    direct = np.asarray(mod.make_joint_encoder().apply({"params": saved}, jnp.asarray(np.concatenate([contact, vision], -1))))
    np.testing.assert_allclose(out[:, :60], direct, rtol=1e-4, atol=1e-4)
    grads = jax.grad(lambda p: mod.PlaceStateEncoder().apply({"params": p}, {"state": jnp.asarray(s)}).sum())(enc)
    assert max(float(jnp.abs(g).max()) for g in jax.tree_util.tree_leaves(grads)) == 0.0               # frozen: no gradient reaches the encoder


@needs_data
def test_resnet_tcn_mode_is_the_plain_buffer_2_camera_setup(token_env):
    """pool="resnet_tcn": the original vision encoder. 2 cameras x 512 global-average ResNet18 features x 5 ticks in the flat state, no token keys, no pooler, plain buffer; the head fits the pretrained one."""
    import flax.serialization
    from src.ptr.training.mmt_online_rl import FLAGS, _new_buffer, make_sac_state_agent
    from src.ptr.training.token_replay_buffer import token_obs_keys
    cfg = importlib.import_module(CFG)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg.POLICY_INPUT_ATTENTION, use_vision=True, pool="resnet_tcn")        # needs 2 x 512
    mod, env = token_env("resnet_tcn", n_cameras=2, camera_feat_dim=512, vision_warmstart=cfg.POLICY_INPUT_RESNET_TCN.vision_warmstart)
    assert mod.TOKEN_MODE is False and set(env.observation_space.spaces) == {"state"} and token_obs_keys(env.observation_space) == ()
    layout = mod.state_layout(mod.place_config.ACTION_DEFAULT.mode)
    assert layout["vision"][1] - layout["vision"][0] == 5 * 2 * 512
    agent = make_sac_state_agent(0, env.observation_space.sample(), env.action_space.sample(), discount=0.97, ensemble_size=2, encoder_cls=mod.PlaceStateEncoder)
    enc = agent.state.params["modules_actor"]["encoder"]
    assert "vision" in enc and not any(k.startswith("pool_") for k in enc)
    head = Path(cfg.POLICY_INPUT_RESNET_TCN.vision_warmstart) / "vision_encoder.msgpack"
    if head.exists():
        mod._vision_encoder_params(str(head.parent), enc["vision"])                              # raises if the pretrained head does not fit
    FLAGS(["pytest", "--replay_buffer_capacity=10"])
    assert type(_new_buffer(env)).__name__ == "ReplayBufferDataStore"


def test_out_of_state_range_step_gets_the_penalty_but_a_success_step_keeps_its_reward():
    from src.ptr.config import place_middle_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as env
    assert cfg.STATE_RANGE_DEFAULT.out_of_range_reward == -0.1
    assert cfg.FUSION_REWARD_DEFAULT.reward_mode == "sparse"
    f = env._apply_out_of_range_reward
    assert f(0.0, False, True) == 0.0      # in range, no success: sparse 0
    assert f(1.0, True, True) == 1.0       # success
    assert f(0.0, False, False) == -0.1    # out of the state-range box
    assert f(1.0, True, False) == 1.0      # the success step is not penalized


def test_alignment_band_reward_levels_edges_and_config_guard():
    """+0.01 while |x|,|y| <= 2 cm and |yaw| <= 5 deg in the jig frame (z and roll/pitch ignored); success 1.0 and the -0.1 hold penalty keep priority; the config refuses a bonus >= 1 - gamma."""
    from src.ptr.config import place_middle_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as env
    b = cfg.ALIGNMENT_BAND_DEFAULT
    assert (b.position_xy, b.reward) == (0.02, 0.01) and abs(b.yaw - np.radians(5.0)) < 1e-12
    pose = lambda x=0.0, y=0.0, z=0.0, rx=0.0, ry=0.0, yaw=0.0: np.array([x, y, z, rx, ry, yaw])
    band = env._in_alignment_band
    assert band(pose()) and band(pose(0.0199, -0.0199, yaw=np.radians(4.99)))             # inside, close to the limits
    assert not band(pose(x=0.0201)) and not band(pose(y=-0.0201)) and not band(pose(yaw=np.radians(5.1)))
    assert band(pose(z=0.04, rx=0.4, ry=-0.4))                                           # z and roll/pitch are not part of the band
    assert band(pose(yaw=2 * np.pi - np.radians(3.0))) and not band(pose(yaw=np.pi))       # yaw wraps around
    f = env._apply_alignment_bonus
    assert f(0.0, False, True, True) == 0.01       # aligned, no success: the small positive reward
    assert f(0.0, False, True, False) == 0.0       # not aligned: 0
    assert f(1.0, True, True, True) == 1.0         # the success step is 1.0, no bonus on top
    assert f(-0.1, False, False, True) == -0.1     # a held (out of the state-range box) step keeps the penalty
    assert f(0.5, False, True, True) == 0.5        # a bigger (dense-mode) reward is never lowered: the bonus is a floor
    both = lambda r, term, in_range, aligned: env._apply_alignment_bonus(env._apply_out_of_range_reward(r, term, in_range), term, in_range, aligned)
    assert [both(1.0, True, True, True), both(0.0, False, True, True), both(0.0, False, True, False), both(0.0, False, False, True)] == [1.0, 0.01, 0.0, -0.1]
    for bad in (0.03, 0.05, -0.01):
        with pytest.raises(ValueError):
            cfg.AlignmentBandConfig(reward=bad)
    for bad in (dict(position_xy=0.0), dict(yaw=0.0)):
        with pytest.raises(ValueError):
            cfg.AlignmentBandConfig(**bad)


@needs_data
def test_alignment_band_uses_the_jig_frame_pose_of_the_current_status(token_env, monkeypatch):
    """_in_alignment_band_now composes the tip pose through _eef_target_T_chassis (like the range check) and is False when the calibration is not valid."""
    cfg = importlib.import_module(CFG)
    mod, env = token_env("resnet_tcn", n_cameras=2, camera_feat_dim=512, vision_warmstart=cfg.POLICY_INPUT_RESNET_TCN.vision_warmstart)
    shift = np.array([-0.5, 0.2, 0.0, 0.0, 0.0, 0.0])                                    # jig target at chassis (0.5, -0.2, 0): the jig frame is the chassis frame moved by this
    monkeypatch.setattr(mod, "_eef_target_T_chassis", lambda status: shift)
    for tip, expected in ((np.array([0.5, -0.19, 0.1, 0, 0, 0]), True),                   # 1 cm sideways, 10 cm above: in the band
                          (np.array([0.5, -0.17, 0.0, 0, 0, 0]), False),                  # 3 cm sideways
                          (np.array([0.5, -0.2, 0.0, 0, 0, np.radians(7.0)]), False)):    # 7 deg yaw
        monkeypatch.setattr(env, "current_ee_pose", lambda tip=tip: tip.astype(np.float32))
        assert env._in_alignment_band_now() is expected
    monkeypatch.setattr(mod, "_eef_target_T_chassis", lambda status: None)               # calibration not valid
    assert env._in_alignment_band_now() is False


def test_first_hole_bonus_is_paid_once_per_episode_by_the_success_rule_and_the_config_is_guarded():
    from src.ptr.config import place_middle_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as env
    c = cfg.FIRST_HOLE_REWARD_DEFAULT
    assert (c.reward, c.threshold, c.window) == (0.5, 0.85, 5)
    f = cfg.FUSION_REWARD_DEFAULT
    assert (c.threshold, c.window) == (f.success_prob_threshold, f.success_window)                    # the same hold rule as the success
    b = env.FirstHoleBonus(c, n_holes=2)
    assert [b.update((0.2, 0.3)) for _ in range(6)] == [0.0] * 6                                       # nothing in: no bonus
    assert [b.update((0.9, 0.3)) for _ in range(4)] == [0.0] * 4                                       # hole A high for only 4 steps: not yet
    assert b.update((0.9, 0.3)) == 0.5                                                                 # 5th step in a row: paid
    assert [b.update((0.99, 0.99)) for _ in range(10)] == [0.0] * 10                                   # once per episode, also when the second hole follows
    b.reset()
    assert [b.update((0.3, 0.9)) for _ in range(4)] == [0.0] * 4 and b.update((0.3, 0.9)) == 0.5     # hole B alone counts too, and reset() allows a new payment
    b.reset()
    seq = [(0.9, 0.3)] * 4 + [(0.2, 0.3)] + [(0.9, 0.3)] * 4                                           # a dip resets the hold
    assert [b.update(p) for p in seq] == [0.0] * len(seq)
    b.reset()
    assert sum(b.update((0.95, 0.95)) for _ in range(20)) == 0.5                                       # both in at once: still one payment (+ the 1.0 success = 1.5)
    assert env.FirstHoleBonus(dataclasses.replace(c, reward=0.0), 2).update((1.0, 1.0)) == 0.0         # reward 0 = off
    for bad in (dict(reward=-0.1), dict(threshold=0.0), dict(threshold=1.5), dict(window=0)):
        with pytest.raises(ValueError):
            dataclasses.replace(c, **bad)


def test_pose_normalization_puts_the_box_wall_at_one_and_keeps_the_shape():
    from src.ptr.config import place_middle_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as env
    assert cfg.POLICY_INPUT_DEFAULT.pose_normalize is True and cfg.POLICY_INPUT_RESNET_TCN.pose_normalize is True
    box, f = cfg.STATE_RANGE_DEFAULT, env.normalize_pose_block
    w = box.orientation_range
    def pose(x, y, z, yaw): return np.array([x, y, z, np.sin(yaw), np.cos(yaw)], np.float32)
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(pose(0, 0, 0, 0)), "4D")), 0.0, atol=1e-6)                            # box centre / aligned = 0
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(pose(0.05, -0.05, 0.05, w)), "4D")), [1, -1, 1, 1, -1], atol=1e-5)     # the walls = +-1 (cos goes to -1)
    np.testing.assert_allclose(np.asarray(f(jnp.asarray(pose(0.05, -0.05, 0.0, -w)), "4D"))[:3], [1, -1, 0], atol=1e-5)
    batch = jnp.asarray(np.random.default_rng(0).normal(size=(4, 3, 5)).astype(np.float32) * 0.01)
    assert f(batch, "4D").shape == batch.shape                                                                                    # leading axes and the block size are kept
    p3 = np.array([0.025, -0.05, np.sin(w / 2), np.cos(w / 2)], np.float32)
    out3 = np.asarray(f(jnp.asarray(p3), "3D"))
    assert out3.shape == (4,) and out3[0] == pytest.approx(0.5, abs=1e-6) and out3[1] == pytest.approx(-1.0, abs=1e-6)
    p6 = np.array([0.05, 0.0, -0.05, 0.1, 0.2, 0.3, 0.9], np.float32)
    out6 = np.asarray(f(jnp.asarray(p6), "6D"))
    np.testing.assert_allclose(out6[:3], [1, 0, -1], atol=1e-6); np.testing.assert_allclose(out6[3:], p6[3:])                   # 6D: the quaternion is not touched
    with pytest.raises(KeyError):
        f(jnp.asarray(p6), "5D")


def test_pose_offset_augment_shifts_state_and_next_state_equally_and_leaves_the_rest_alone():
    from flax.core import freeze
    from src.ptr.config import place_middle_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as env
    assert not cfg.POSE_CALIBRATION_NOISE_DEFAULT.enabled and env.PlaceMiddleCamEnv.batch_augment_fn is None     # off by default since 2026-11-27 (sigma 0); the augment itself is tested with the old 1 cm / 2.5 deg
    n = cfg.PoseCalibrationNoiseConfig(sigma_xy=0.01, sigma_yaw_deg=2.5)
    assert n.enabled
    assert not cfg.PoseCalibrationNoiseConfig(sigma_xy=0.0, sigma_yaw_deg=0.0).enabled
    with pytest.raises(ValueError):
        cfg.PoseCalibrationNoiseConfig(sigma_xy=-0.01)
    mode = cfg.ACTION_DEFAULT.mode
    lo, hi = env.state_layout(mode)["pose"]
    B, D = 4096, env.state_layout(mode)["size"][1]
    rng = np.random.default_rng(0)
    def poses(yaw):
        return np.stack([rng.uniform(-.03, .03, B), rng.uniform(-.03, .03, B), rng.uniform(-.03, .03, B), np.sin(yaw), np.cos(yaw)], -1).astype(np.float32)
    s = rng.normal(size=(B, 1, D)).astype(np.float32); s2 = rng.normal(size=(B, 1, D)).astype(np.float32)
    yaw = rng.uniform(-.3, .3, B); s[:, 0, lo:hi] = poses(yaw); s2[:, 0, lo:hi] = poses(yaw + rng.normal(0, .05, B))
    batch = freeze({"observations": {"state": s}, "next_observations": {"state": s2}, "actions": np.zeros((B, 4), np.float32), "rewards": np.ones(B, np.float32)})
    aug = env.PoseOffsetAugment(n, mode, seed=1)
    out = aug(batch); out2 = aug(batch)
    a, a2 = np.asarray(out["observations"]["state"]), np.asarray(out["next_observations"]["state"])
    keep = np.ones(D, bool); keep[lo:hi] = False
    np.testing.assert_array_equal(a[..., keep], s[..., keep]); np.testing.assert_array_equal(a2[..., keep], s2[..., keep])        # only the pose block changes
    np.testing.assert_array_equal(np.asarray(out["actions"]), np.zeros((B, 4))); np.testing.assert_array_equal(np.asarray(out["rewards"]), np.ones(B))
    dx, dy = a[:, 0, lo] - s[:, 0, lo], a[:, 0, lo + 1] - s[:, 0, lo + 1]
    np.testing.assert_allclose(a[:, 0, lo + 2], s[:, 0, lo + 2], atol=1e-7)                                                        # z untouched
    assert dx.std() == pytest.approx(0.01, rel=0.1) and dy.std() == pytest.approx(0.01, rel=0.1) and abs(dx.mean()) < 0.001
    np.testing.assert_allclose(a2[:, 0, lo:lo + 2] - s2[:, 0, lo:lo + 2], a[:, 0, lo:lo + 2] - s[:, 0, lo:lo + 2], atol=1e-6)    # the SAME offset on the next state
    dyaw = np.arctan2(a[:, 0, lo + 3], a[:, 0, lo + 4]) - np.arctan2(s[:, 0, lo + 3], s[:, 0, lo + 4])
    dyaw2 = np.arctan2(a2[:, 0, lo + 3], a2[:, 0, lo + 4]) - np.arctan2(s2[:, 0, lo + 3], s2[:, 0, lo + 4])
    np.testing.assert_allclose(dyaw2, dyaw, atol=2e-5)                                                                             # same yaw offset too
    assert dyaw.std() == pytest.approx(np.radians(2.5), rel=0.1)
    np.testing.assert_allclose(a[:, 0, lo + 3] ** 2 + a[:, 0, lo + 4] ** 2, 1.0, atol=1e-5)                                        # sin/cos stay a rotation
    np.testing.assert_allclose((a2 - a)[:, 0, lo:lo + 2], (s2 - s)[:, 0, lo:lo + 2], atol=1e-6)                                    # the move between the two states is exact
    assert np.abs(np.asarray(out2["observations"]["state"])[:, 0, lo] - a[:, 0, lo]).max() > 0                                     # a fresh draw on every call
    assert env.PoseOffsetAugment(cfg.PoseCalibrationNoiseConfig(sigma_xy=0.0, sigma_yaw_deg=0.0), mode)(batch) is batch           # off = the batch itself
    with pytest.raises(ValueError):
        env.PoseOffsetAugment(n, "6D")


def test_sample_rlpd_applies_the_task_batch_hook():
    import types
    from src.ptr.training import mmt_online_rl as train
    class Buf:
        def __init__(self, n): self.n = n
        def __len__(self): return 10_000
        def get_iterator(self, sample_args):
            from flax.core import freeze
            b = sample_args["batch_size"]
            while True:
                yield freeze({"observations": {"state": np.zeros((b, 1, 3), np.float32)}, "next_observations": {"state": np.zeros((b, 1, 3), np.float32)}})
    train._BATCH_AUGMENT_FN = lambda batch: batch.copy({"tag": np.ones(1)})
    try:
        assert "tag" in train.sample_rlpd(Buf(0), Buf(1), 8)
    finally:
        train._BATCH_AUGMENT_FN = None
    assert "tag" not in train.sample_rlpd(Buf(0), Buf(1), 8)


def test_progress_reward_telescopes_is_held_off_out_of_range_and_the_config_is_guarded(monkeypatch):
    from src.ptr.config import place_middle_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as env
    assert cfg.PROGRESS_REWARD_DEFAULT.scale == 0.0 and env._progress_reward(0.2, 0.6, False, True) == 0.0   # off by default since 2026-11-27
    monkeypatch.setattr(cfg, "PROGRESS_REWARD_DEFAULT", dataclasses.replace(cfg.PROGRESS_REWARD_DEFAULT, scale=0.5))
    c, g = cfg.PROGRESS_REWARD_DEFAULT.scale, cfg.PROGRESS_REWARD_DEFAULT.gamma
    assert (c, g) == (0.5, 0.97)
    f = env._progress_reward
    assert f(None, 0.3, False, True) == 0.0 and f(0.3, None, False, True) == 0.0                   # no potential yet: no term
    assert f(0.2, 0.6, False, False) == 0.0                                                         # held step (left the box): no progress term
    assert f(0.2, 0.6, False, True) == pytest.approx(c * (g * 0.6 - 0.2))
    assert f(0.9, 0.9, True, True) == pytest.approx(c * (g * 1.0 - 0.9))                            # success step: phi(s') = 1
    phis = [0.0, 0.1, 0.3, 0.3, 0.7, 0.95]                                                          # discounted sum of the terms = c * (g^T * phi_T - phi_0)
    total = sum(g ** t * f(phis[t], phis[t + 1], False, True) for t in range(len(phis) - 1))
    assert total == pytest.approx(c * (g ** (len(phis) - 1) * phis[-1] - phis[0]))
    stay = f(0.9, 0.9, False, True)                                                                 # staying put at high phi costs a little: no hover reward
    assert stay == pytest.approx(-c * (1 - g) * 0.9) and stay < 0
    for bad in (dict(scale=-1.0), dict(smooth_steps=0), dict(gamma=0.0), dict(gamma=1.5)):
        with pytest.raises(ValueError):
            dataclasses.replace(cfg.PROGRESS_REWARD_DEFAULT, **bad)
