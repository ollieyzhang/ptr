"""place_large_cam: the joint F/T + vision policy input (JointEncoder, its pretrained weights, PlaceStateEncoder joint branch) and the first-hole bonus. No robot needed; the trained folder
data/place_large_cam/rl_models/joint_tcn_w5_20261121_relabel must exist locally."""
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
JOINT_DIR = _REPO_ROOT / "data/place_large_cam/rl_models/joint_tcn_w5_20261121_relabel"


def test_default_policy_input_is_the_joint_arm_and_the_config_checks_hold():
    from src.ptr.config import place_large_cam_config as cfg
    p = cfg.POLICY_INPUT_DEFAULT
    assert (p.joint, p.use_ft, p.use_vision, p.pool, p.n_cameras, p.camera_feat_dim, p.vision_window) == (True, True, True, "resnet_tcn", 2, 512, 5)
    assert p.joint_warmstart.endswith("joint_tcn_w5_20261121_relabel")
    assert cfg.POLICY_INPUT_FT_ONLY.use_vision is False and cfg.POLICY_INPUT_FT_ONLY.joint is False
    for bad in (dict(use_ft=False), dict(use_vision=False), dict(pool="legacy"), dict(vision_window=3), dict(joint_warmstart=None), dict(n_cameras=3)):
        with pytest.raises(ValueError):
            dataclasses.replace(p, **bad)


def test_saved_joint_weights_fit_the_large_joint_encoder_and_match_the_training_class():
    """The large env's JointEncoder has the saved parameter tree, and gives the same output as the class the training script used (the middle env's)."""
    import flax.serialization
    from src.ptr.envs import mmt_online_rl_place_large_cam_env as large
    from src.ptr.envs import mmt_online_rl_place_middle_cam_env as middle
    enc = large.make_joint_encoder()
    x = jnp.asarray(np.random.RandomState(0).randn(3, large.OBS_WINDOW_LEN, large.WINDOWED_TICK_DIM + large.VISION_TICK_DIM), jnp.float32)
    fresh = enc.init(jax.random.PRNGKey(0), x)["params"]
    saved = flax.serialization.msgpack_restore((JOINT_DIR / "joint_encoder.msgpack").read_bytes())
    new = large._joint_encoder_params(str(JOINT_DIR), fresh)["joint"]           # raises if the structure or any shape differs
    out_large = np.asarray(enc.apply({"params": new}, x))
    assert out_large.shape == (3, 60) and np.isfinite(out_large).all()
    ref = middle.JointEncoder(embed_dim=60, num_channels=enc.num_channels,
                              kernel_size=enc.kernel_size, dilation_base=enc.dilation_base)
    out_train = np.asarray(ref.apply({"params": jax.tree_util.tree_map(jnp.asarray, saved)}, x))
    np.testing.assert_allclose(out_large, out_train, atol=1e-5)


def test_state_encoder_joint_branch_runs_on_a_full_state_and_ignores_the_unused_inputs():
    from src.ptr.config import place_large_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_large_cam_env as env
    layout = env.state_layout(cfg.ACTION_DEFAULT.mode)
    size = layout["size"][1]
    assert size == 6355                                                           # contact 5 x 246 + pose 5 + vision 5 x 1024
    rng = np.random.RandomState(1)
    state = jnp.asarray(rng.randn(4, 1, size), jnp.float32)
    enc = env.PlaceStateEncoder()
    assert enc.frozen and enc.warmstart_checkpoint.endswith("joint_tcn_w5_20261121_relabel")
    obs = {"state": state}
    params = enc.init(jax.random.PRNGKey(0), obs)
    assert "joint" in params["params"] and "vision" not in params["params"] and "ContactStateEncoder_0" not in params["params"]
    out = np.asarray(enc.apply(params, obs))
    assert out.shape == (4, 60 + 5 + 0) and np.isfinite(out).all()                # joint embedding + 5 pose entries
    assert enc.param_lr_scales == {"joint": cfg.POLICY_INPUT_DEFAULT.encoder_lr_scale}


def test_first_hole_bonus_pays_once_per_episode_after_a_window_hold():
    from src.ptr.config import place_large_cam_config as cfg
    from src.ptr.envs import mmt_online_rl_place_large_cam_env as env
    c = cfg.FIRST_HOLE_REWARD_DEFAULT
    assert (c.reward, c.threshold, c.window) == (0.5, 0.85, 5)
    b = env.FirstHoleBonus(c, n_holes=2)
    assert [b.update((0.9, 0.1)) for _ in range(4)] == [0.0] * 4                   # 4 steps are not enough
    assert b.update((0.9, 0.1)) == 0.5                                            # the 5th consecutive step pays
    assert [b.update((0.9, 0.9)) for _ in range(6)] == [0.0] * 6                   # never twice in one episode
    b.reset()
    assert [b.update((0.1, 0.9)) for _ in range(4)] == [0.0] * 4 and b.update((0.1, 0.9)) == 0.5   # hole B alone also counts, and reset allows a new payment
    b.reset()
    assert [b.update(p) for p in [(0.9, 0.0)] * 3 + [(0.5, 0.0)] + [(0.9, 0.0)] * 4] == [0.0] * 8   # a dip resets the hold
    assert env.FirstHoleBonus(dataclasses.replace(c, reward=0.0), 2).update((1.0, 1.0)) == 0.0   # reward 0 = off


def _real_classifier():
    """The fusion classifier built from the large config the way PlaceLargeCamEnv builds it (real large_newjig model), with the per-hole scores scripted."""
    from src.ptr.config import place_large_cam_config as cfg
    from src.ptr.rewards.place.place_fusion_success_classifier import PlaceFusionSuccessClassifier
    f = cfg.FUSION_REWARD_DEFAULT
    c = PlaceFusionSuccessClassifier(run_dir=str(_REPO_ROOT / f.run_dir), arm="right_arm", device=f.device, num_threads=f.num_threads, success_prob_threshold=f.success_prob_threshold,
                                     success_window=f.success_window, grace_period_seconds=f.grace_period_seconds, reward_mode=f.reward_mode, target_pose_fn=None,
                                     policy_vision_run_dir=None, policy_pool="resnet_gap")
    scripted = {}
    c.hole_probabilities = lambda obs: np.asarray(scripted[obs["timestamp"]], np.float32)
    return c, scripted


def test_success_needs_the_configured_hold_of_min_a_b_and_a_dip_restarts_it():
    from src.ptr.config import place_large_cam_config as cfg
    w = cfg.FUSION_REWARD_DEFAULT.success_window
    assert w >= 2 and cfg.FUSION_REWARD_DEFAULT.reward_mode == "sparse" and cfg.FUSION_REWARD_DEFAULT.success_prob_threshold == 0.85
    c, scripted = _real_classifier()
    assert c.success_window == w and c._prob_history.maxlen == w

    def run(seq):
        c.reset(); out = []
        for i, p in enumerate(seq):
            scripted[i + 1] = p; obs = {"timestamp": i + 1}
            out.append((c.is_success(obs), c.reward(obs)))
        return out
    both, one, dip = (0.95, 0.95), (0.95, 0.5), (0.95, 0.8)
    r = run([both] * (w + 2))
    assert [s for s, _ in r] == [False] * (w - 1) + [True] * 3                  # trips on exactly the w-th step
    assert [x for _, x in r][:w] == [0.0] * (w - 1) + [1.0]                     # sparse reward 1.0 on that step
    r = run([both] * (w - 1) + [dip] + [both] * (w - 1))
    assert not any(s for s, _ in r)                                             # a dip of min(A,B) below 0.85 restarts the count: w-1 good, 1 dip, w-1 good is still no success
    r = run([both] * (w - 1) + [dip] + [both] * w)
    assert [s for s, _ in r].index(True) == 2 * w - 1                           # w good steps after the dip: trips on the w-th of them
    assert not any(s for s, _ in run([one] * (3 * w)))                          # one hole alone never trips success, however long
