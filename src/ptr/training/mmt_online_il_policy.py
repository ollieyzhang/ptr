#!/usr/bin/env python3
"""Load a trained visuomotor policy (diffusion run of mmt_online_il_dp.py, or regression run of mmt_online_il_reg.py) and predict one action chunk from an observation history.

    policy = VisuomotorPolicy("data/il/runs/tzkmc_dp_frozen_30/best.pt", device="cuda")
    raw_chunk = policy.chunk(images, state)          # (horizon, action_dim) in raw units

``images``: {camera: (T, 3, H, W) float32 in [0, 1]} already cropped/resized like the training cache (see ``crop_for_policy``), T = obs_steps, oldest first.
``state``: (T, state_dim) raw state as in ``DemoData.state`` (TZKMC: tip pose in the insertion frame as xyz + rot6d, then the measured gripper).
The returned chunk is raw: for TZKMC, row k = relative pose of the tip at step t+k+1 with respect to the tip at t (xyz, rot6d) and the commanded gripper.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.training.mmt_online_il import Normalizer, ObsEncoder, crop_resize, imagenet_normalize  # noqa: E402
from src.ptr.training.mmt_online_il_dp import DPModel, Schedule, predict_chunks  # noqa: E402
from src.ptr.training.mmt_online_il_reg import RegHead  # noqa: E402


def crop_for_policy(frame_rgb_uint8: np.ndarray, crop: dict) -> np.ndarray:
    """Full camera frame -> the crop the policy was trained on, (3, H, W) float32 in [0, 1]."""
    return (crop_resize(frame_rgb_uint8, crop["roi"], crop["hw"]).astype(np.float32) / 255.0).transpose(2, 0, 1)


class VisuomotorPolicy:
    def __init__(self, ckpt: str | Path, device: str = "cuda", ddim_steps: int = 16, seed: int = 0):
        self.dev, self.ddim_steps = torch.device(device), ddim_steps
        ck = torch.load(ckpt, map_location="cpu")
        self.is_reg = "head" in ck
        dp_ck = torch.load(ck["dp_ckpt"], map_location="cpu") if self.is_reg else ck
        cfg = self.cfg = dp_ck["config"]
        self.state_norm, self.action_norm = Normalizer.from_state(cfg["state_norm"]), Normalizer.from_state(cfg["action_norm"])
        self.cams, self.crops = tuple(cfg["cameras"]), cfg["crops"]
        self.obs_steps, self.horizon = int(cfg["obs_steps"]), int(cfg["horizon"])
        if self.is_reg:
            self.enc = ObsEncoder(cfg["backbone"], self.cams, cfg["crops"], self.obs_steps, state_dim=cfg["state_dim"], pool=cfg.get("pool", "attention"))
            self.enc.load_state_dict({k[len("encoder."):]: v for k, v in dp_ck["ema"].items() if k.startswith("encoder.")})
            self.enc = self.enc.to(self.dev).eval()
            self.head = RegHead(self.enc.cond_dim, self.horizon, cfg["action_dim"], ck["hidden"])
            self.head.load_state_dict(ck["head"]); self.head = self.head.to(self.dev).eval()
        else:
            self.model = DPModel(cfg["backbone"], self.cams, cfg["crops"], self.obs_steps, self.horizon, cfg["action_dim"], cfg["state_dim"], cfg["down_dims"], cfg.get("pool", "attention"))
            self.model.load_state_dict(ck["ema"]); self.model = self.model.to(self.dev).eval()
            self.sched = Schedule(100, self.dev)
            self.gen = torch.Generator(device=self.dev).manual_seed(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None and not self.is_reg:
            self.gen.manual_seed(seed)

    @torch.no_grad()
    def chunk(self, images: dict, state: np.ndarray) -> np.ndarray:
        imgs = {c: imagenet_normalize(torch.from_numpy(np.ascontiguousarray(images[c], dtype=np.float32))[None].to(self.dev)) for c in self.cams}
        st = torch.from_numpy(self.state_norm.norm(np.asarray(state, np.float32)))[None].to(self.dev)
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            if self.is_reg:
                out = self.head(self.enc.cond(self.enc.vision(imgs), st).float())
            else:
                out = predict_chunks(self.model, self.sched, imgs, st, self.dev, self.ddim_steps, self.gen)
        return self.action_norm.denorm(out[0].float().cpu().numpy())
