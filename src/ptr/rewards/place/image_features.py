#!/usr/bin/env python3
"""Frozen pretrained image encoders for the image-based success classifier.

One encoder turns a camera frame into one feature vector; a small head
(image_head.py) is trained on top. The encoder is NEVER fine-tuned -- with only
tens of demos that overfits -- so features are computed once per clip and cached
next to the clip (see :func:`feature_path`). This module is the single source of
truth for preprocessing, shared by offline training and live inference, so the two
see identical features.

Encoders (``name``):
    resnet18 / resnet50   torchvision ImageNet weights, global-average-pooled
                          (512 / 2048-d).
    dinov2_small / _base  HF ``facebook/dinov2-*``; feature = [CLS | mean patch
                          token] (768 / 1536-d). Input H and W must be multiples
                          of 14.

Frames are resized (INTER_AREA) to ``size=(H, W)`` with the aspect ratio of the
1024x1280 head camera roughly preserved -- no center crop, which would cut off the
insertion region. An optional per-camera pixel ROI ``(x0, y0, x1, y1)`` in the
SOURCE frame is cropped first; this is the hook for fixture / per-hole crops.

Install: ``uv sync --extra gpu --group perception`` (torchvision + transformers).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DEFAULT_SIZE = (224, 280)   # (H, W); 16x20 patches for DINOv2, ~1024x1280's aspect

ENCODER_NAMES = ("resnet18", "resnet50", "dinov2_small", "dinov2_base")
_DINOV2_HF_ID = {"dinov2_small": "facebook/dinov2-small", "dinov2_base": "facebook/dinov2-base"}

ROI = tuple[int, int, int, int]   # x0, y0, x1, y1 in source-frame pixels


class FrozenImageEncoder:
    """Frozen encoder: ``encoder(frames)`` -> ``(N, output_dim)`` float32 array.

    Args:
        name: one of :data:`ENCODER_NAMES`.
        size: ``(H, W)`` the (cropped) frame is resized to.
        device: torch device string ("cpu" by default -- ptr's torch is the CPU
            wheel; GPU stays JAX's).
    """

    def __init__(self, name: str, size: tuple[int, int] = DEFAULT_SIZE, device: str = "cpu"):
        if name not in ENCODER_NAMES:
            raise ValueError(f"unknown encoder {name!r}; choose from {ENCODER_NAMES}")
        self.name = name
        self.size = (int(size[0]), int(size[1]))
        self.device = torch.device(device)
        if name.startswith("dinov2") and (self.size[0] % 14 or self.size[1] % 14):
            raise ValueError(f"DINOv2 needs H and W divisible by 14, got {self.size}")
        self._model, self.output_dim = self._build(name)
        self._model.eval().to(self.device)
        for p in self._model.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _build(name: str):
        if name.startswith("resnet"):
            import torchvision
            tv = torchvision.models
            if name == "resnet18":
                net, dim = tv.resnet18(weights=tv.ResNet18_Weights.IMAGENET1K_V1), 512
            else:
                net, dim = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2), 2048
            net.fc = torch.nn.Identity()   # keep the global-average-pooled feature
            return net, dim
        from transformers import AutoModel
        net = AutoModel.from_pretrained(_DINOV2_HF_ID[name])
        return _Dinov2Feature(net), 2 * net.config.hidden_size

    @property
    def tag(self) -> str:
        """Cache-key fragment: encoder + input size (ROI is added by feature_path)."""
        return f"{self.name}_{self.size[0]}x{self.size[1]}"

    def prepare(self, frames: np.ndarray, roi: Optional[ROI] = None) -> torch.Tensor:
        """uint8 ``(N, H0, W0, 3)`` RGB -> normalized float ``(N, 3, H, W)``."""
        h, w = self.size
        out = np.empty((len(frames), h, w, 3), np.float32)
        for i, f in enumerate(frames):
            if roi is not None:
                x0, y0, x1, y1 = roi
                f = f[y0:y1, x0:x1]
            out[i] = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        out = (out / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(out).permute(0, 3, 1, 2).contiguous()

    @torch.no_grad()
    def __call__(self, frames: np.ndarray, roi: Optional[ROI] = None,
                 batch_size: int = 32) -> np.ndarray:
        if frames.ndim == 3:
            frames = frames[None]
        feats = []
        for s in range(0, len(frames), batch_size):
            x = self.prepare(frames[s:s + batch_size], roi).to(self.device)
            feats.append(self._model(x).float().cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


class _Dinov2Feature(torch.nn.Module):
    """[CLS | mean patch token] of a HF DINOv2 model."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=-1)


# --- Feature cache -----------------------------------------------------------

def feature_path(clip_path: Path, camera: str, encoder: FrozenImageEncoder,
                 roi: Optional[ROI] = None) -> Path:
    """Cache file for one clip/camera/encoder(/ROI). The tag includes the input
    size and ROI so a changed setting never silently reuses stale features."""
    tag = encoder.tag + (f"_roi{roi[0]}-{roi[1]}-{roi[2]}-{roi[3]}" if roi else "")
    clip_path = Path(clip_path)
    return clip_path.with_name(f"{clip_path.stem}.feat_{camera}_{tag}.npy")


# --- Mobile-base-docking jitter augmentation ---------------------------------

def stable_seed(*parts: str) -> int:
    """Deterministic 32-bit seed from string parts. NOT Python's built-in hash():
    that's randomized per-process (PYTHONHASHSEED), which would pick a different
    jittered ROI -- and therefore a different cache filename -- every time
    `extract`/`cv`/`train-final` run, silently missing the cache every time."""
    return int.from_bytes(hashlib.sha256("|".join(parts).encode()).digest()[:4], "big")


def jittered_roi(roi: ROI, frame_hw: tuple[int, int], max_dx: int, max_dy: int,
                 seed: int) -> ROI:
    """`roi` shifted by a reproducible random ``(dx, dy)`` in
    ``[-max_dx,max_dx] x [-max_dy,max_dy]``, clipped so the (same-size) box stays
    inside ``frame_hw = (H, W)``. Models one episode's mobile-base docking offset
    from the demonstrated chassis pose: call this ONCE per (episode, camera,
    augmentation replica) and reuse the same box for every frame of that clip --
    the chassis doesn't move mid-episode, so a per-frame jitter would model the
    wrong physical thing."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = roi
    h, w = frame_hw
    bw, bh = x1 - x0, y1 - y0
    dx, dy = int(rng.integers(-max_dx, max_dx + 1)), int(rng.integers(-max_dy, max_dy + 1))
    nx0 = min(max(x0 + dx, 0), max(w - bw, 0))
    ny0 = min(max(y0 + dy, 0), max(h - bh, 0))
    return (nx0, ny0, nx0 + bw, ny0 + bh)


def extract_clip_features(clip_path: Path, camera: str, encoder: FrozenImageEncoder,
                          roi: Optional[ROI] = None, force: bool = False,
                          batch_size: int = 32) -> np.ndarray:
    """Return ``(T, D)`` features for ``clip_path[camera]``, computing and caching
    them on first use. Raises if the clip lacks ``camera`` or the cached length
    does not match the clip's labels."""
    out = feature_path(clip_path, camera, encoder, roi)
    data = np.load(clip_path, allow_pickle=True)
    if camera not in data.files:
        raise KeyError(f"{Path(clip_path).name}: no camera key {camera!r} "
                       f"(has {[k for k in data.files if k.startswith('rgb')]})")
    n_frames = len(data["success"])
    if out.exists() and not force:
        feats = np.load(out)
        if len(feats) == n_frames:
            return feats
    frames = data[camera]
    if len(frames) != n_frames:
        raise ValueError(f"{Path(clip_path).name}: {camera} has {len(frames)} frames "
                         f"but {n_frames} labels")
    feats = encoder(frames, roi=roi, batch_size=batch_size)
    np.save(out, feats)
    return feats
