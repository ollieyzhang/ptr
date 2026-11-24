#!/usr/bin/env python3
"""Shared pieces of the imitation-learning scripts (mmt_online_il_dp.py: diffusion head, mmt_online_il_reg.py: regression head).

Data: the sim demos of one part, ``<npz_dir>/ep0000_t0000.npz ...`` (genesis_gs_sim collector, 5 Hz, right arm = row 1 of the 2 x 7 pose arrays). ``build-cache`` reads only the keys it needs, crops
the two wrist cameras and writes flat arrays (one row per frame) so training never touches the NAS again:

    python src/ptr/training/mmt_online_il.py build-cache --npz_dir ~/mmt-nas-1/yan/tzkmc_metal_part_b_place_cam_mid/npz --out_dir data/il/part_b

Sample at frame t of an episode (held-out split: episodes 400-449 validation, 450-499 test; training uses the first ``--n_train_eps`` of 0-399; Push-T: 186 / 10 / 10):
    observation  5 steps t-4..t (the first frame is repeated before the episode start):
                 left/right wrist crop (default crops = the place_middle_cam reward crops), tip pose in the SUCCESSFUL-INSERTION frame (xyz + rot6d) and the measured gripper
    action       16 steps t+1..t+16 (the last frame is held after the episode end), each the tip pose RELATIVE TO THE CURRENT TIP POSE (chunk-relative, UMI style: T_t^-1 @ T_{t+k})
                 as xyz (3) + rot6d (6, first two ROWS of the rotation matrix, as in vla_foundry) + the commanded gripper (1) = 10 numbers
    To execute: tip target = T_t @ relative pose (chassis frame).
The insertion frame is the mean final tip pose of all demos (std about 0.2 mm), so in sim it is only a shift of coordinates.

Vision: per camera a ResNet18 up to layer3 (256-d tokens, stride 16) + learned position embedding + learned-attention pooler (K queries, same layout as the reward model's ``Pool``).
    backbone "scratch"  : random init, GroupNorm instead of BatchNorm, trained
    backbone "frozen"   : ImageNet weights, BatchNorm in eval mode, not trained (only the position embedding and the pooler learn)
Run with a CUDA torch (the repo's .venv is CPU-only): libs/genesis_gs_sim/.venv/bin/python.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RESNET_WEIGHTS = Path(os.environ.get("IL_RESNET18_WEIGHTS", Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))   # ImageNet ResNet18; the AWS image bakes it in
CAMERAS = ("rgb_left_wrist", "rgb_right_wrist")
# Reference crops: place_middle_cam reward (data/vision_color_cue/fused_frozen_attn/resnet18/middle/config.json). roi = (x0, y0, x1, y1) of the 512 x 640 wrist frame, hw = (H, W) after resizing.
DEFAULT_CROPS = {"rgb_left_wrist": {"roi": [272, 134, 464, 326], "hw": [224, 224]},
                 "rgb_right_wrist": {"roi": [420, 220, 640, 512], "hw": [288, 224]}}
OBS_STEPS, HORIZON, ACTION_DIM, STATE_DIM = 5, 16, 10, 10
N_VAL, N_TEST, MAX_TRAIN = 50, 50, 400
SPLITS = {"tzkmc": (400, 50, 50), "pusht": (186, 10, 10)}          # (train pool, validation, test) episodes per dataset kind
PUSHT_SITE = _REPO_ROOT / "data/pusht_il/site"                      # extra packages for the Push-T converter / simulator (see convert-pusht)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- poses
def tip_to_T(tip: np.ndarray) -> np.ndarray:
    """(..., 7) [gripper, x, y, z, roll, pitch, yaw] -> (..., 4, 4). rpy = extrinsic xyz (scipy 'xyz'), as the sim's recorder."""
    tip = np.asarray(tip, np.float64)
    lead = tip.shape[:-1]
    T = np.tile(np.eye(4), lead + (1, 1))
    T[..., :3, :3] = Rotation.from_euler("xyz", tip[..., 4:7].reshape(-1, 3)).as_matrix().reshape(lead + (3, 3))
    T[..., :3, 3] = tip[..., 1:4]
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[..., :3, :3]
    out = np.tile(np.eye(4), T.shape[:-2] + (1, 1))
    out[..., :3, :3] = R.swapaxes(-1, -2)
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", R.swapaxes(-1, -2), T[..., :3, 3])
    return out


def rot6d_from_R(R: np.ndarray) -> np.ndarray:
    """First two ROWS of the rotation matrix, flattened (vla_foundry matrix_to_rot_6d)."""
    return R[..., :2, :].reshape(R.shape[:-2] + (6,))


def R_from_rot6d(x: np.ndarray) -> np.ndarray:
    """Gram-Schmidt on the two rows, third row = cross product (vla_foundry rot_6d_to_matrix)."""
    a1, a2 = x[..., :3], x[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - (a2 * b1).sum(-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


def pose10(T: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """(..., 4, 4) + (...) -> (..., 10) xyz, rot6d, gripper."""
    return np.concatenate([T[..., :3, 3], rot6d_from_R(T[..., :3, :3]), np.asarray(gripper)[..., None]], -1)


def pose10_to_T(p: np.ndarray) -> np.ndarray:
    T = np.tile(np.eye(4), p.shape[:-1] + (1, 1))
    T[..., :3, :3] = R_from_rot6d(p[..., 3:9])
    T[..., :3, 3] = p[..., :3]
    return T


def mean_rotation(Rs: np.ndarray) -> np.ndarray:
    """Chordal mean of rotation matrices (N, 3, 3) projected back to SO(3)."""
    U, _, Vt = np.linalg.svd(Rs.mean(0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


# ----------------------------------------------------------------------------- cache
def crop_resize(frame: np.ndarray, roi, hw) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in roi]
    H, W = hw
    crop = np.asarray(frame)[y0:y1, x0:x1]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC if max(H, W) > max(crop.shape[:2]) else cv2.INTER_AREA)


def build_cache(npz_dir: str | Path, out_dir: str | Path, crops: dict | None = None, max_episodes: int | None = None, workers: int = 24, ft_key: str | None = None) -> None:
    crops = crops or DEFAULT_CROPS
    files = sorted(Path(npz_dir).expanduser().glob("ep*_t*.npz"))
    if max_episodes is not None:
        keep = sorted({f.name[:6] for f in files})[:max_episodes]
        files = [f for f in files if f.name[:6] in keep]
    if not files:
        raise FileNotFoundError(f"no ep*_t*.npz under {npz_dir}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    eps = [f.name[:6] for f in files]
    names = sorted(set(eps))
    ep_len = np.array([eps.count(n) for n in names])
    ep_start = np.concatenate([[0], np.cumsum(ep_len)[:-1]])
    N = len(files)
    tip = np.zeros((N, 7)); gtarget = np.zeros(N); ft = np.zeros((N, 6)) if ft_key else None
    imgs = {c: np.lib.format.open_memmap(out / f"{c}.npy", mode="w+", dtype=np.uint8, shape=(N, *crops[c]["hw"], 3)) for c in CAMERAS}

    def work(i: int) -> None:
        with np.load(files[i]) as z:
            tip[i] = z["chassis_T_gripper_tip_pose"][1]
            gtarget[i] = z["right_gripper_position_target"][0]
            if ft is not None:
                ft[i] = np.asarray(z[ft_key]).reshape(2, 6)[1]                         # right arm row of the (2, 6) wrench array
            for c in CAMERAS:
                imgs[c][i] = crop_resize(z[c], crops[c]["roi"], crops[c]["hw"])

    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(work, range(N))):
            if k % 1000 == 0:
                print(f"cache {k}/{N}", flush=True)
    for c in CAMERAS:
        imgs[c].flush()
    last = tip[ep_start + ep_len - 1]
    goal_R = mean_rotation(tip_to_T(last)[:, :3, :3])
    np.save(out / "tip.npy", tip); np.save(out / "grip_target.npy", gtarget)
    if ft is not None:
        np.save(out / "ft.npy", ft)
    meta = {"npz_dir": str(Path(npz_dir).expanduser()), "episodes": names, "ep_start": ep_start.tolist(), "ep_len": ep_len.tolist(), "crops": crops,
            "goal_xyz": last[:, 1:4].mean(0).tolist(), "goal_R": goal_R.tolist(), "goal_xyz_std_mm": (last[:, 1:4].std(0) * 1000).tolist(), "ft_key": ft_key}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"cache done: {len(names)} episodes, {N} frames, goal xyz {np.round(meta['goal_xyz'], 4)}, std mm {np.round(meta['goal_xyz_std_mm'], 2)}")


# ----------------------------------------------------------------------------- data
def split_episodes(split: str, n_train: int = MAX_TRAIN, kind: str = "tzkmc") -> list[int]:
    n_tr, n_va, n_te = SPLITS[kind]
    if split == "train":
        return list(range(min(n_train, n_tr)))
    if split == "val":
        return list(range(n_tr, n_tr + n_va))
    if split == "test":
        return list(range(n_tr + n_va, n_tr + n_va + n_te))
    raise ValueError(split)


class Normalizer:
    """Per-dimension min/max to [-1, 1] (Diffusion Policy's default normalizer)."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo, self.hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        self.scale = np.maximum(self.hi - self.lo, 1e-4)

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normalizer":
        x = x.reshape(-1, x.shape[-1])
        return cls(x.min(0), x.max(0))

    def norm(self, x):
        return (2 * (x - self.lo) / self.scale - 1).astype(np.float32)

    def denorm(self, x):
        return (x + 1) / 2 * self.scale + self.lo

    def state_dict(self) -> dict:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def from_state(cls, d: dict) -> "Normalizer":
        return cls(np.array(d["lo"]), np.array(d["hi"]))


class DemoData:
    """All frames of the cache with the precomputed states, observation indices and relative action chunks (raw units)."""

    def __init__(self, cache_dir: str | Path, obs_steps: int = OBS_STEPS, horizon: int = HORIZON, load_images: bool = True, use_ft: bool = False):
        d = Path(cache_dir)
        self.dir, self.meta = d, json.loads((d / "meta.json").read_text())
        tip, gt = np.load(d / "tip.npy"), np.load(d / "grip_target.npy")
        self.ep_start, self.ep_len = np.array(self.meta["ep_start"]), np.array(self.meta["ep_len"])
        self.N, self.obs_steps, self.horizon = len(tip), obs_steps, horizon
        self.ep_of = np.repeat(np.arange(len(self.ep_len)), self.ep_len)
        self.t_of = np.arange(self.N) - self.ep_start[self.ep_of]
        T = tip_to_T(tip)
        goal = np.eye(4); goal[:3, :3], goal[:3, 3] = np.array(self.meta["goal_R"]), np.array(self.meta["goal_xyz"])
        self.state = pose10(inv_T(goal) @ T, tip[:, 0]).astype(np.float32)            # tip pose in the insertion frame + measured gripper
        self.use_ft = use_ft
        if use_ft:                                                                      # F/T: the 6-d wrench of the right arm (cache built with --ft_key) appended to the low-dim state
            if not (d / "ft.npy").exists():
                raise FileNotFoundError(f"{d}/ft.npy missing: rebuild the cache with build-cache --ft_key <npz wrench key>")
            self.state = np.concatenate([self.state, np.load(d / "ft.npy").astype(np.float32)], 1)
        start = self.ep_start[self.ep_of][:, None]
        self.obs_idx = start + np.maximum(self.t_of[:, None] + np.arange(-obs_steps + 1, 1)[None], 0)
        self.fut_idx = start + np.minimum(self.t_of[:, None] + np.arange(1, horizon + 1)[None], self.ep_len[self.ep_of][:, None] - 1)
        rel = inv_T(T)[:, None] @ T[self.fut_idx]                                      # (N, H, 4, 4): T_t^-1 T_{t+k}
        self.actions = pose10(rel, gt[self.fut_idx]).astype(np.float32)
        self.images = {c: np.load(d / f"{c}.npy", mmap_mode="r") for c in CAMERAS} if load_images else {}
        self.kind, self.cameras, self.state_dim, self.action_dim = "tzkmc", CAMERAS, self.state.shape[1], ACTION_DIM

    def hold_still(self, frames: np.ndarray) -> np.ndarray:
        """Raw action chunks of 'do not move': identity relative pose, the current gripper."""
        hold = np.zeros((len(frames), self.horizon, ACTION_DIM), np.float32)
        hold[..., 3:9] = [1, 0, 0, 0, 1, 0]
        hold[..., 9] = self.state[frames, 9][:, None]
        return hold

    def frames(self, episodes: list[int]) -> np.ndarray:
        return np.concatenate([np.arange(self.ep_start[e], self.ep_start[e] + self.ep_len[e]) for e in episodes])

    def fit_normalizers(self, frames: np.ndarray) -> tuple[Normalizer, Normalizer]:
        return Normalizer.fit(self.state[frames]), Normalizer.fit(self.actions[frames])


def convert_pusht(zarr_path: str | Path, out_dir: str | Path) -> None:
    """Diffusion Policy's image Push-T dataset (pusht_cchi_v7_replay.zarr) -> flat arrays: rgb (N, 96, 96, 3) uint8, state = agent xy (N, 2), action = absolute target xy (N, 2)."""
    try:
        import zarr
    except ImportError:
        sys.path.insert(0, str(PUSHT_SITE))
        import zarr
    z = zarr.open(str(zarr_path), "r")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    img = z["data"]["img"][:]
    np.save(out / "rgb.npy", np.clip(np.round(img * (255 if img.max() <= 1.0 else 1)), 0, 255).astype(np.uint8))
    np.save(out / "state.npy", z["data"]["state"][:, :2].astype(np.float32)); np.save(out / "action.npy", z["data"]["action"][:].astype(np.float32))
    ends = z["meta"]["episode_ends"][:]
    ep_len = np.diff(np.concatenate([[0], ends]))
    (out / "meta.json").write_text(json.dumps({"kind": "pusht", "ep_start": np.concatenate([[0], ends[:-1]]).tolist(), "ep_len": ep_len.tolist(), "crops": {"rgb": {"hw": list(img.shape[1:3])}}}, indent=1))
    print(f"push-t converted: {len(ends)} episodes, {len(img)} frames, image {img.shape[1:]}")


class PushTData:
    """Push-T with the DemoData interface. State = agent xy; action = the absolute target xy commanded at each step, chunk = steps t..t+H-1 (Diffusion Policy's alignment)."""

    def __init__(self, cache_dir: str | Path, obs_steps: int = 2, horizon: int = HORIZON, load_images: bool = True):
        d = Path(cache_dir)
        self.dir, self.meta = d, json.loads((d / "meta.json").read_text())
        self.ep_start, self.ep_len = np.array(self.meta["ep_start"]), np.array(self.meta["ep_len"])
        self.state, act = np.load(d / "state.npy"), np.load(d / "action.npy")
        self.N, self.obs_steps, self.horizon = len(self.state), obs_steps, horizon
        self.ep_of = np.repeat(np.arange(len(self.ep_len)), self.ep_len)
        self.t_of = np.arange(self.N) - self.ep_start[self.ep_of]
        start = self.ep_start[self.ep_of][:, None]
        self.obs_idx = start + np.maximum(self.t_of[:, None] + np.arange(-obs_steps + 1, 1)[None], 0)
        self.fut_idx = start + np.minimum(self.t_of[:, None] + np.arange(0, horizon)[None], self.ep_len[self.ep_of][:, None] - 1)
        self.actions = act[self.fut_idx].astype(np.float32)
        self.images = {"rgb": np.load(d / "rgb.npy", mmap_mode="r")} if load_images else {}
        self.kind, self.cameras, self.state_dim, self.action_dim = "pusht", ("rgb",), 2, 2

    def hold_still(self, frames: np.ndarray) -> np.ndarray:
        return np.repeat(self.state[frames][:, None], self.horizon, axis=1).astype(np.float32)

    frames, fit_normalizers = DemoData.frames, DemoData.fit_normalizers


def load_data(cache_dir: str | Path, obs_steps: int, horizon: int, load_images: bool = True, use_ft: bool = False):
    kind = json.loads((Path(cache_dir) / "meta.json").read_text()).get("kind", "tzkmc")
    if kind == "pusht":
        if use_ft:
            raise ValueError("Push-T has no force/torque")
        return PushTData(cache_dir, obs_steps, horizon, load_images)
    return DemoData(cache_dir, obs_steps, horizon, load_images, use_ft)


class DemoSet(torch.utils.data.Dataset):
    def __init__(self, data, frames: np.ndarray, state_norm: Normalizer, action_norm: Normalizer, cameras=CAMERAS):
        self.data, self.frames, self.cameras = data, frames, tuple(cameras)
        self.state_n, self.action_n = state_norm.norm(data.state), action_norm.norm(data.actions)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, k: int) -> dict:
        i = int(self.frames[k]); oi = self.data.obs_idx[i]
        item = {"state": torch.from_numpy(self.state_n[oi]), "action": torch.from_numpy(self.action_n[i]), "frame": i}
        for c in self.cameras:
            item[c] = torch.from_numpy(np.ascontiguousarray(self.data.images[c][oi]))      # (T, H, W, 3) uint8
        return item


# ----------------------------------------------------------------------------- images
def augment(x: torch.Tensor, pad: int = 8) -> torch.Tensor:
    """x (B, T, 3, H, W) in [0, 1]: random shift (same for the T steps of a sample) and small brightness/contrast jitter."""
    B, T, C, H, W = x.shape
    xp = F.pad(x.flatten(0, 1), (pad,) * 4, mode="replicate").view(B, T, C, H + 2 * pad, W + 2 * pad)
    dy, dx = torch.randint(0, 2 * pad + 1, (B,)), torch.randint(0, 2 * pad + 1, (B,))
    x = torch.stack([xp[b, :, :, dy[b]:dy[b] + H, dx[b]:dx[b] + W] for b in range(B)])
    m = x.mean(dim=(2, 3, 4), keepdim=True)
    contrast = 1 + 0.2 * (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5)
    bright = 1 + 0.2 * (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5)
    return ((x - m) * contrast + m).mul(bright).clamp(0, 1)


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    """x (B, T, 3, H, W) in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 1, 3, 1, 1)
    return (x - mean) / std


def prepare_images(batch: dict, cameras, device, train: bool, pad: int = 8) -> dict:
    out = {}
    for c in cameras:
        x = batch[c].to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255.
        out[c] = imagenet_normalize(augment(x, pad) if train else x)
    return out


# ----------------------------------------------------------------------------- model
class Pool(nn.Module):
    """Learned-attention pooling (K queries softmax over the tokens), same parameter layout as the reward model's Pool; position comes from the token embedding added before it."""

    def __init__(self, d_in: int = 256, d: int = 128, K: int = 2):
        super().__init__()
        self.norm, self.proj, self.key = nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.Linear(d, d)
        self.q = nn.Parameter(torch.randn(K, d) * 0.1)
        self.d = d

    def forward(self, x: torch.Tensor):                       # (B, N, d_in) -> (B, K*d), attention (B, K, N)
        h = self.proj(self.norm(x))
        att = torch.softmax(torch.einsum("bnd,kd->bkn", self.key(h), self.q) / self.d ** .5, dim=-1)
        return torch.einsum("bkn,bnd->bkd", att, h).flatten(1), att


class AvgPool(nn.Module):
    """Control pooler: LayerNorm -> Linear -> mean over all tokens (no spatial selection). Output size K*d like the attention pooler. ``att`` is the uniform weight, only so that the plotting code works."""

    def __init__(self, d_in: int = 256, d_out: int = 256):
        super().__init__()
        self.norm, self.proj = nn.LayerNorm(d_in), nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor):                       # (B, N, d_in) -> (B, d_out), uniform attention (B, 1, N)
        return self.proj(self.norm(x)).mean(1), torch.full((x.shape[0], 1, x.shape[1]), 1.0 / x.shape[1], device=x.device, dtype=x.dtype)


class SpatialSoftmax(nn.Module):
    """Control pooler: spatial softmax (Levine et al. 2016; the robomimic / Diffusion Policy image encoder). A linear map gives ``n_kp`` keypoint score maps over the token grid, each map goes through a softmax over
    the positions (learned temperature), and the feature is the expected (x, y) of every keypoint in [-1, 1] -> 2 * n_kp numbers (K*d = 256 with n_kp = 128, same size as the attention pooler)."""

    def __init__(self, grid: tuple[int, int], d_in: int = 256, n_kp: int = 128):
        super().__init__()
        self.norm, self.kp = nn.LayerNorm(d_in), nn.Linear(d_in, n_kp)
        self.log_temp = nn.Parameter(torch.zeros(()))
        gh, gw = grid
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, gh), torch.linspace(-1, 1, gw), indexing="ij")
        self.register_buffer("coords", torch.stack([xs.flatten(), ys.flatten()], -1), persistent=False)       # (N, 2)

    def forward(self, x: torch.Tensor):                       # (B, N, d_in) -> (B, 2*n_kp), attention (B, n_kp, N)
        att = torch.softmax(self.kp(self.norm(x)).transpose(1, 2) * self.log_temp.exp(), dim=-1)
        return torch.einsum("bkn,nc->bkc", att, self.coords.to(att.dtype)).flatten(1), att


class SpatialLearnedEmbeddings(nn.Module):
    """Control pooler of the SERL / HIL-SERL image encoder (rail-berkeley/serl, vision/resnet_v1.py ``SpatialLearnedEmbeddings``): a fixed learned weight for every position, channel and feature,
    z[c, k] = sum_(i, j) F[i, j, c] * W[i, j, c, k]  (n_feat = 8, no softmax, no bias, lecun-normal init), then dropout 0.1 and, to give the same 256 numbers per camera as the other poolers,
    Dense(256) -> LayerNorm -> tanh (the optional bottleneck of that encoder; its size here is our choice). The weights do not depend on the image. ``att`` is the mean |W| per position (a static map, only so that the plotting code works)."""

    def __init__(self, grid: tuple[int, int], d_in: int = 256, n_feat: int = 8, d_out: int = 256, dropout: float = 0.1):
        super().__init__()
        n = grid[0] * grid[1]
        self.kernel = nn.Parameter(torch.randn(n, d_in, n_feat) * (1.0 / (n * d_in)) ** 0.5)                 # lecun_normal: std = sqrt(1 / fan_in), fan_in = H * W * C
        self.drop, self.dense, self.norm = nn.Dropout(dropout), nn.Linear(d_in * n_feat, d_out), nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor):                       # (B, N, d_in) -> (B, d_out), static map (B, 1, N)
        z = torch.einsum("bnc,nck->bck", x, self.kernel).flatten(1)
        out = torch.tanh(self.norm(self.dense(self.drop(z))))
        return out, self.kernel.detach().abs().mean((1, 2)).expand(x.shape[0], 1, -1)


class CamEncoder(nn.Module):
    def __init__(self, hw, backbone: str, K: int = 2, d: int = 128, pool: str = "attention"):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=None)
        self.frozen = backbone == "frozen"
        if self.frozen:
            if not RESNET_WEIGHTS.exists():
                raise FileNotFoundError(f"ImageNet ResNet18 weights not found: {RESNET_WEIGHTS}")
            r.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu"))
        elif backbone != "scratch":
            raise ValueError(backbone)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        if self.frozen:
            for p in self.stem.parameters():
                p.requires_grad_(False)
        else:
            _bn_to_gn(self.stem)
        with torch.no_grad():
            grid = tuple(self.stem.eval()(torch.zeros(1, 3, *hw)).shape[-2:])
        n_tok = grid[0] * grid[1]
        self.pos = nn.Parameter(torch.zeros(1, n_tok, 256))
        self.pool_kind = pool
        if pool == "attention":
            self.pool = Pool(256, d, K)
        elif pool == "avg":
            self.pool = AvgPool(256, K * d)
        elif pool == "spatial_softmax":
            self.pool = SpatialSoftmax(grid, 256, K * d // 2)
        elif pool == "spatial_embed":
            self.pool = SpatialLearnedEmbeddings(grid, 256, 8, K * d)
        else:
            raise ValueError(f"pool {pool!r} not in attention / avg / spatial_softmax / spatial_embed")
        if pool != "attention":
            self.pos.requires_grad_(False)                    # the controls get no learned position embedding (it would give the average pooler a way to see position)
        self.out_dim = K * d

    def load_attention(self, path: str | Path, freeze: bool) -> None:
        """Take the attention pooler (``pool.*``) of a reward model (vision-only hole head, d_in 256 / d 128 / 2 queries); its tokens come from the same frozen ImageNet ResNet18 layer3 and it has no
        position embedding, so ``pos`` stays zero. freeze=True keeps pooler and ``pos`` fixed (the reward model's attention is used as is); freeze=False only warm-starts them."""
        sd = torch.load(path, map_location="cpu")
        sd = {k[len("pool."):]: v for k, v in sd.items() if k.startswith("pool.")}
        if not sd:
            raise ValueError(f"{path} has no 'pool.*' weights (expected a reward-model checkpoint)")
        self.pool.load_state_dict(sd)
        nn.init.zeros_(self.pos)
        if freeze:
            for p in [*self.pool.parameters(), self.pos]:
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.stem.eval()                                    # BatchNorm statistics stay at their ImageNet values
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # (B, 3, H, W) ImageNet-normalized
        if self.frozen:
            with torch.no_grad():
                f = self.stem(x)
        else:
            f = self.stem(x)
        return self.pool(f.flatten(2).transpose(1, 2) + self.pos)[0]


def _bn_to_gn(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(max(child.num_features // 16, 1), child.num_features))
        else:
            _bn_to_gn(child)


class ObsEncoder(nn.Module):
    """Images (per camera) + state history -> one flat conditioning vector. ``cameras=()`` gives the state-only baseline."""

    def __init__(self, backbone: str, cameras, crops: dict, obs_steps: int = OBS_STEPS, K: int = 2, d: int = 128, state_dim: int = STATE_DIM, pool: str = "attention"):
        super().__init__()
        self.cameras, self.obs_steps, self.state_dim = tuple(cameras), obs_steps, state_dim
        self.cams = nn.ModuleDict({c: CamEncoder(crops[c]["hw"], backbone, K, d, pool) for c in self.cameras})
        self.vision_dim = sum(m.out_dim for m in self.cams.values())
        self.cond_dim = obs_steps * (self.vision_dim + state_dim)

    def vision(self, images: dict) -> torch.Tensor | None:     # {cam: (B, T, 3, H, W)} -> (B, T, vision_dim)
        if not self.cameras:
            return None
        feats = []
        for c in self.cameras:
            x = images[c]; B, T = x.shape[:2]
            feats.append(self.cams[c](x.flatten(0, 1)).view(B, T, -1))
        return torch.cat(feats, -1)

    def init_attention(self, paths: dict, freeze: bool) -> None:
        """paths: {camera: reward-model checkpoint}; every camera of the policy needs one."""
        missing = [c for c in self.cameras if c not in paths]
        if missing:
            raise ValueError(f"--attn_init has no checkpoint for {missing}")
        for c in self.cameras:
            self.cams[c].load_attention(paths[c], freeze)

    def cond(self, vision: torch.Tensor | None, state: torch.Tensor) -> torch.Tensor:   # state (B, T, 10); ignored when state_dim == 0 (vision-only policy)
        if self.state_dim == 0:
            if vision is None:
                raise ValueError("no cameras and no state: nothing to condition on")
            return vision.flatten(1)
        x = state if vision is None else torch.cat([vision, state], -1)
        return x.flatten(1)


# ----------------------------------------------------------------------------- metrics
def chunk_metrics(pred_n: np.ndarray, gt_n: np.ndarray, action_norm: Normalizer) -> dict:
    """Errors of normalized action chunks (M, H, 10) in physical units: tip position (mm), rotation (deg, geodesic), gripper (abs)."""
    p, g = action_norm.denorm(pred_n), action_norm.denorm(gt_n)
    if p.shape[-1] == 2:                                       # Push-T: pos_mm is the xy error in workspace pixels (0-512); there is no rotation or gripper
        pos = np.linalg.norm(p - g, axis=-1)
        H = pos.shape[1]
        return {"pos_mm": float(pos.mean()), "pos_mm_k1": float(pos[:, 0].mean()), "pos_mm_k8": float(pos[:, min(7, H - 1)].mean()), "pos_mm_k16": float(pos[:, -1].mean()),
                "rot_deg": 0.0, "rot_deg_k8": 0.0, "grip": 0.0}
    pos = np.linalg.norm(p[..., :3] - g[..., :3], axis=-1) * 1000
    Rd = np.einsum("...ji,...jk->...ik", R_from_rot6d(p[..., 3:9]), R_from_rot6d(g[..., 3:9]))
    rot = np.degrees(np.arccos(np.clip((np.trace(Rd, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    grip = np.abs(p[..., 9] - g[..., 9])
    H = pos.shape[1]
    return {"pos_mm": float(pos.mean()), "pos_mm_k1": float(pos[:, 0].mean()), "pos_mm_k8": float(pos[:, min(7, H - 1)].mean()), "pos_mm_k16": float(pos[:, -1].mean()),
            "rot_deg": float(rot.mean()), "rot_deg_k8": float(rot[:, min(7, H - 1)].mean()), "grip": float(grip.mean())}


def baseline_metrics(data, frames: np.ndarray, action_norm: Normalizer) -> dict:
    """Reference numbers for 'do not move' (TZKMC: identity motion and current gripper; Push-T: stay at the current agent position)."""
    gt = action_norm.norm(data.actions[frames])
    return {"hold_still": chunk_metrics(action_norm.norm(data.hold_still(frames)), gt, action_norm)}


def count_params(m: nn.Module) -> tuple[int, int]:
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cache_dir", default=str(_REPO_ROOT / "data/il/part_b"))
    ap.add_argument("--backbone", choices=["scratch", "frozen"], default="scratch")
    ap.add_argument("--n_train_eps", type=int, default=400, help="training episodes (the first N of episodes 0-399); validation and test are always 400-449 and 450-499")
    ap.add_argument("--cameras", nargs="*", default=None, help="default: all cameras of the dataset; empty (just --cameras) = state-only baseline")
    ap.add_argument("--obs_steps", type=int, default=OBS_STEPS, help="Push-T: use 2 as Diffusion Policy")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--aug_pad", type=int, default=8, help="random-shift augmentation in pixels")
    ap.add_argument("--use_ft", action="store_true", help="add the force/torque (6-d wrench stored in the cache) to the low-dim state; vision off = --cameras with no value")
    ap.add_argument("--pool", choices=["attention", "avg", "spatial_softmax", "spatial_embed"], default="attention", help="how the feature map of each camera is reduced to a vector: learned attention (default, 2 queries), plain average, spatial softmax with 128 keypoints, spatial_embed = the fixed learned position map of SERL / HIL-SERL (8 features per channel + Dense/LayerNorm/tanh); all give 256 numbers per camera")
    ap.add_argument("--no_state", action="store_true", help="vision-only policy: the low-dim state (tip pose and gripper) is NOT given to the network, only the camera features of the observation steps")
    ap.add_argument("--attn_init", nargs="*", default=[], metavar="CAMERA=CKPT", help="initialize each camera's attention pooler from a reward-model checkpoint, e.g. rgb_left_wrist=.../holeA.pt rgb_right_wrist=.../holeB.pt (needs --backbone frozen)")
    ap.add_argument("--attn_freeze", action="store_true", help="with --attn_init: keep the reward-model attention fixed instead of fine-tuning it")
    ap.add_argument("--out_dir", required=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-cache"); b.add_argument("--npz_dir", required=True); b.add_argument("--out_dir", required=True)
    b.add_argument("--max_episodes", type=int); b.add_argument("--workers", type=int, default=24)
    b.add_argument("--ft_key", help="npz key of a (2, 6) wrench array to store as force/torque, e.g. wrench_at_gripper_tip_in_chassis (right arm = row 1)")
    b.add_argument("--crops_json", help="JSON file with {camera: {roi, hw}}; default = place_middle_cam crops")
    c = sub.add_parser("convert-pusht", help="Push-T zarr -> flat arrays"); c.add_argument("--zarr", required=True); c.add_argument("--out_dir", required=True)
    i = sub.add_parser("inspect"); i.add_argument("--cache_dir", required=True)
    a = ap.parse_args()
    if a.cmd == "build-cache":
        crops = json.loads(Path(a.crops_json).read_text()) if a.crops_json else None
        build_cache(a.npz_dir, a.out_dir, crops, a.max_episodes, a.workers, a.ft_key)
    elif a.cmd == "convert-pusht":
        convert_pusht(a.zarr, a.out_dir)
    else:
        d = DemoData(a.cache_dir)
        np.set_printoptions(precision=4, suppress=True)
        print(f"{len(d.ep_len)} episodes, {d.N} frames; goal xyz {d.meta['goal_xyz']}; state min {d.state.min(0)} max {d.state.max(0)}")
        print("action chunk step 16 xyz range (mm):", d.actions[:, -1, :3].min(0) * 1000, d.actions[:, -1, :3].max(0) * 1000)


if __name__ == "__main__":
    main()
