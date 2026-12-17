"""Unit tests of the pose / action-chunk math in src/ptr/training/mmt_online_il.py (no GPU, no demo data needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.training.mmt_online_il import (Normalizer, R_from_rot6d, chunk_metrics, inv_T, mean_rotation, pose10, pose10_to_T,  # noqa: E402
                                            rot6d_from_R, tip_to_T)


def _tips(n=6, seed=0):
    rng = np.random.default_rng(seed)
    tip = np.zeros((n, 7))
    tip[:, 0] = rng.uniform(0, 1.5, n)
    tip[:, 1:4] = rng.uniform(-1, 1, (n, 3))
    tip[:, 4:7] = rng.uniform(-3, 3, (n, 3))
    return tip


def test_rot6d_roundtrip_and_orthonormal():
    R = tip_to_T(_tips())[:, :3, :3]
    assert np.allclose(R_from_rot6d(rot6d_from_R(R)), R, atol=1e-12)
    assert np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-12)


def test_inverse_and_relative_pose_compose_back():
    T = tip_to_T(_tips())
    assert np.allclose(inv_T(T) @ T, np.eye(4), atol=1e-12)
    rel = inv_T(T[:1]) @ T                      # T_0^-1 T_k
    assert np.allclose(T[:1] @ rel, T, atol=1e-12)
    assert np.allclose(rel[0], np.eye(4), atol=1e-12)


def test_pose10_roundtrip():
    T = tip_to_T(_tips())
    assert np.allclose(pose10_to_T(pose10(T, np.zeros(len(T)))), T, atol=1e-12)


def test_normalizer_roundtrip_and_range():
    x = np.random.default_rng(1).normal(size=(50, 4, 10)).astype(np.float32)
    n = Normalizer.fit(x)
    z = n.norm(x)
    assert z.min() >= -1 - 1e-6 and z.max() <= 1 + 1e-6
    assert np.allclose(n.denorm(z), x, atol=1e-5)


def test_mean_rotation_of_identical_rotations():
    R = tip_to_T(_tips(1))[0, :3, :3]
    assert np.allclose(mean_rotation(np.stack([R, R, R])), R, atol=1e-12)


def test_chunk_metrics_zero_for_identical_and_known_error():
    rng = np.random.default_rng(2)
    xyz = rng.uniform(-0.05, 0.05, (8, 16, 3))
    rot = rot6d_from_R(tip_to_T(np.concatenate([np.zeros((8 * 16, 4)), rng.uniform(-0.3, 0.3, (8 * 16, 3))], 1))[:, :3, :3]).reshape(8, 16, 6)
    raw = np.concatenate([xyz, rot, rng.uniform(0, 1.5, (8, 16, 1))], -1).astype(np.float32)
    norm = Normalizer.fit(raw)
    m = chunk_metrics(norm.norm(raw), norm.norm(raw), norm)
    assert max(m.values()) < 1e-3
    shifted = raw.copy(); shifted[..., 0] += 0.002                         # 2 mm along x
    m = chunk_metrics(norm.norm(shifted), norm.norm(raw), norm)
    assert abs(m["pos_mm"] - 2.0) < 1e-2 and m["rot_deg"] < 1e-2


def test_vision_only_and_reward_attention_init(tmp_path):
    """--no_state: the conditioning is the camera features only; --attn_init: the pooler is the reward model's (frozen or warm start), the position embedding stays zero."""
    import torch
    from src.ptr.training.mmt_online_il import ObsEncoder, Pool, RESNET_WEIGHTS
    if not RESNET_WEIGHTS.exists():
        pytest.skip("ImageNet ResNet18 weights not available")
    crops = {"left": {"hw": [64, 64]}}
    reward_pool = Pool(256, 128, 2)
    torch.save({**{f"pool.{k}": v for k, v in reward_pool.state_dict().items()}, "gru.weight": torch.zeros(1)}, tmp_path / "hole.pt")
    for freeze in (True, False):
        enc = ObsEncoder("frozen", ["left"], crops, obs_steps=3, state_dim=0)
        enc.init_attention({"left": tmp_path / "hole.pt"}, freeze)
        cam = enc.cams["left"]
        assert all(torch.equal(a, b) for a, b in zip(cam.pool.state_dict().values(), reward_pool.state_dict().values()))
        assert not cam.pos.abs().any()
        assert all(p.requires_grad != freeze for p in cam.pool.parameters()) and cam.pos.requires_grad != freeze
        x = torch.randn(2, 3, 3, 64, 64)
        out = enc.cond(enc.vision({"left": x}), torch.randn(2, 3, 10))
        assert out.shape == (2, 3 * 256)                                # no state in the conditioning
        f = cam.stem.eval()(x.flatten(0, 1))
        expected = reward_pool(f.flatten(2).transpose(1, 2))[0]          # the reward model's own attention on the same tokens
        assert torch.allclose(cam(x.flatten(0, 1)), expected, atol=1e-5)
    with pytest.raises(ValueError):
        ObsEncoder("frozen", ["left"], crops, obs_steps=3, state_dim=0).init_attention({}, True)


def test_pooler_controls_same_output_size_and_known_behavior():
    """avg / spatial_softmax give 256 numbers per camera like the attention pooler; avg ignores token order; spatial softmax returns the keypoint position (a one-hot score map -> its coordinates)."""
    import torch
    from src.ptr.training.mmt_online_il import AvgPool, ObsEncoder, SpatialSoftmax, RESNET_WEIGHTS
    if not RESNET_WEIGHTS.exists():
        pytest.skip("ImageNet ResNet18 weights not available")
    crops = {"left": {"hw": [64, 64]}}
    x = torch.randn(2, 2, 3, 64, 64)
    for kind in ("attention", "avg", "spatial_softmax"):
        enc = ObsEncoder("frozen", ["left"], crops, obs_steps=2, state_dim=0, pool=kind)
        out = enc.vision({"left": x})
        assert out.shape == (2, 2, 256), kind
        trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
        assert trainable > 0
    pool = AvgPool(8, 16).eval()
    t = torch.randn(1, 6, 8)
    assert torch.allclose(pool(t)[0], pool(t[:, torch.randperm(6)])[0], atol=1e-6)
    ss = SpatialSoftmax((3, 4), 8, 2).eval()
    with torch.no_grad():
        ss.kp.weight.zero_(); ss.kp.bias.zero_(); ss.log_temp.fill_(0.0)
        att = torch.zeros(1, 12, 8)
        feat, a = ss(att)
        assert torch.allclose(feat, torch.zeros_like(feat), atol=1e-6)    # uniform scores -> centroid of the grid = (0, 0)
        ss.kp.bias[0] = 50.0                                               # keypoint 0 scores high everywhere; make it peak at one token through the weight instead
    ss.kp.bias.data.zero_()
    ss.kp.weight.data[0, 0] = 100.0
    t = torch.zeros(1, 12, 8); t[0, 5, 0] = 1.0                            # token 5 = row 1, col 1 of the 3 x 4 grid; LayerNorm keeps it the largest on channel 0
    feat, _ = ss(t)
    assert torch.allclose(feat[0, :2], torch.tensor([-1 / 3, 0.0]), atol=1e-2)


def test_attn_init_rejected_for_other_poolers(tmp_path):
    import torch
    from src.ptr.training.mmt_online_il import ObsEncoder, RESNET_WEIGHTS
    if not RESNET_WEIGHTS.exists():
        pytest.skip("ImageNet ResNet18 weights not available")
    enc = ObsEncoder("frozen", ["left"], {"left": {"hw": [64, 64]}}, obs_steps=2, state_dim=0, pool="avg")
    torch.save({"pool.norm.weight": torch.zeros(1)}, tmp_path / "x.pt")
    with pytest.raises(Exception):
        enc.init_attention({"left": tmp_path / "x.pt"}, True)


def test_spatial_learned_embeddings_matches_formula_and_size():
    """z[c,k] = sum F[i,j,c] W[i,j,c,k]; with dropout off and the dense layer set to identity-like weights the output is tanh(LayerNorm(z)); output is 256 numbers per camera like the other poolers."""
    import torch
    from src.ptr.training.mmt_online_il import ObsEncoder, SpatialLearnedEmbeddings, RESNET_WEIGHTS
    m = SpatialLearnedEmbeddings((3, 4), d_in=5, n_feat=2, d_out=10).eval()
    x = torch.randn(2, 12, 5)
    z = torch.einsum("bnc,nck->bck", x, m.kernel).flatten(1)
    with torch.no_grad():
        m.dense.weight.copy_(torch.eye(10)); m.dense.bias.zero_()
    out, att = m(x)
    assert out.shape == (2, 10) and att.shape == (2, 1, 12)
    assert torch.allclose(out, torch.tanh(m.norm(z)), atol=1e-6)
    assert m.kernel.shape == (12, 5, 2)
    if RESNET_WEIGHTS.exists():
        enc = ObsEncoder("frozen", ["left"], {"left": {"hw": [64, 64]}}, obs_steps=2, state_dim=0, pool="spatial_embed")
        assert enc.vision({"left": torch.randn(2, 2, 3, 64, 64)}).shape == (2, 2, 256)
