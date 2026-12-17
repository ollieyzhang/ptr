#!/usr/bin/env python3
"""Vision + F/T success classifier with a frozen SigLIP2 encoder and a learned-attention pooler, one model per hole -- the online reward predictor.

Per hole (A, B):
    camera crop (the hole's own camera and box) -> frozen SigLIP2 patch tokens (N x 768)
        -> attention pooler (2 learned queries over the tokens, 128-d projections)      -> 256-d vision vector
    twist (6) + high-passed wrench window (40 x 6) -> scaler -> the F/T wrench encoder  -> LayerNorm -> Linear 64
    concat (320) -> stateful GRU(128) -> Linear -> sigmoid                              -> P(hole inserted)

Trained on one object's pooled demos (task_transfer/reward_model/place_middle_cam|place_large_cam: base + gains + grasping pose); one run folder per object:
    <run_dir>/config.json   crops (camera, box, input size) per hole, encoder id, F/T settings
    <run_dir>/holeA.pt, holeB.pt   state dicts of VisionFtModel
    <run_dir>/scaler.pkl    F/T feature scaler (fitted on that object's training episodes)
Written by exps/robustness/task_transfer/reward_model/vision_color_cue/train_export_vision_ft.py (data/vision_color_cue/deploy/<object>/).

Streaming use (mirrors VisionFtGruPredictor):
    pred = VisionAttnFtPredictor(run_dir)
    pred.reset()                                              # once per episode
    tokens = pred.encode_frames({"rgb_left_wrist": img, ...})  # None until every needed camera has been seen once
    probs  = pred.update(twist, wrench, tokens)               # (2,) P(A), P(B); twist (6,), wrench (40, 6) raw TCP-frame window
    feats  = pred.policy_features()                           # per-hole attended vectors for a policy (see below)
Offline: ``score_episode(raw_npz)`` -> (T, 2), the full-sequence forward (the streaming outputs match it to fp16 precision).

policy_features() returns, per hole, the quantities measured for use as policy input: ``attended`` (2 x 768 attention-weighted raw SigLIP2 vector), ``pooled`` (2 x 128 attention
output), ``mean_tokens`` (768) and ``prob``. The GRU hidden state / probability carry no approach geometry (probe_approach.py), so use them only as a stage signal.
Latency (RTX 5090, both holes, batch 1): about 6 ms per step including the crops.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (CausalWrenchHighpass, FeatureScaler, causal_highpass_wrench,  # noqa: E402
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import (TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, WRENCH_SAMPLES_PER_STEP,  # noqa: E402
                                                 _build_model)

FT_INPUT_DIM = 6 + WRENCH_SAMPLES_PER_STEP * 6          # twist + wrench window
HOLES = ("A", "B")


class Pool(nn.Module):
    """Learned-attention pooling: K queries softmax over the patch tokens (content only, no position input)."""

    def __init__(self, d_in: int = 768, d: int = 128, K: int = 2, p_tok: float = 0.2):
        super().__init__()
        self.norm, self.proj, self.key = nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.Linear(d, d)
        self.q = nn.Parameter(torch.randn(K, d) * 0.1)
        self.d, self.p_tok = d, p_tok

    def forward(self, x: torch.Tensor):                  # x (T, N, 768) -> pooled (T, K*d), attention (T, K, N)
        h = self.proj(self.norm(x))
        lg = torch.einsum("tnd,kd->tkn", self.key(h), self.q) / self.d ** .5
        if self.training and self.p_tok > 0:
            lg = lg.masked_fill(torch.rand(x.shape[0], 1, x.shape[1], device=x.device) < self.p_tok, -1e4)
        att = torch.softmax(lg, dim=-1)
        return torch.einsum("tkn,tnd->tkd", att, h).reshape(x.shape[0], -1), att


class VisionFtModel(nn.Module):
    """One hole's Vision + F/T classifier (same parameter names as the trained checkpoints)."""

    def __init__(self, d: int = 128, d_ft: int = 64, d_in: int = 768, use_ft: bool = True):
        super().__init__()
        self.d, self.use_ft = d, use_ft
        self.pool = Pool(d_in=d_in, d=d, K=2)              # d_in: token size of the frozen encoder (768 SigLIP2, 256 ResNet18 layer3)
        if use_ft:
            self.enc = _build_model(FT_INPUT_DIM, 1)       # only its wrench encoder (+ twist passthrough) is used
            self.ft = nn.Sequential(nn.LayerNorm(36), nn.Linear(36, d_ft), nn.ReLU())
            for p in list(self.enc.gru.parameters()) + list(self.enc.output_fc.parameters()) + list(self.enc.input_proj.parameters()):
                p.requires_grad_(False)
        self.gru, self.out = nn.GRU(2 * d + (d_ft if use_ft else 0), d, batch_first=True), nn.Linear(d, 1)
        self.hidden_size = d

    def _inputs(self, x_ft, v):
        return torch.cat([v, self.ft(self.enc._encode_wrench(x_ft))], 1) if self.use_ft else v

    def forward(self, x_ft: torch.Tensor | None, tok: torch.Tensor | None = None):
        """Full sequence: x_ft (T, 246) scaled F/T features (ignored when use_ft=False), tok (T, N, 768) or None (vision off) -> logits (T,), attention or None."""
        if tok is None:
            v, att = torch.zeros(x_ft.shape[0], 2 * self.d, device=x_ft.device), None
        else:
            v, att = self.pool(tok)
        o, _ = self.gru(self._inputs(x_ft, v)[None])
        return self.out(o[0]).squeeze(-1), att

    def step(self, x_ft: torch.Tensor | None, tok: torch.Tensor, h: torch.Tensor | None):
        """One streaming step: x_ft (1, 246), tok (1, N, 768) -> logit (1,), hidden, attention (1, K, N), pooled (1, 2d)."""
        v, att = self.pool(tok)
        o, h = self.gru(self._inputs(x_ft, v)[None], h)
        return self.out(o[0]).squeeze(-1), h, att, v


def siglip_preprocess(crop: np.ndarray, size: int) -> torch.Tensor:
    """crop (H, W, 3) uint8 RGB -> (1, 3, size, size) float32 in [-1, 1] (identical to the training caches)."""
    interp = cv2.INTER_CUBIC if size > max(crop.shape[:2]) else cv2.INTER_AREA
    img = (cv2.resize(crop, (size, size), interpolation=interp).astype(np.float32) / 255. - .5) / .5
    return torch.from_numpy(img).permute(2, 0, 1)[None]


class VisionAttnFtPredictor:
    """Loads one object's run folder (see the module docstring) and predicts P(A), P(B) per tick."""

    def __init__(self, run_dir: str | Path, device: str = "cuda", local_files_only: bool = True):
        from transformers import AutoModel
        run_dir = Path(run_dir)
        self.config = json.loads((run_dir / "config.json").read_text())
        self.device = torch.device(device)
        self.holes = {h: self.config["holes"][h] for h in HOLES}
        self.cameras = sorted({c["camera"] for c in self.holes.values()})
        self.threshold = float(self.config.get("threshold", 0.85))
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype
        siglip = AutoModel.from_pretrained(self.config["encoder"], local_files_only=local_files_only, dtype=dtype)
        self.encoder = siglip.vision_model.to(self.device).eval()
        self.models = {}
        for h in HOLES:
            m = VisionFtModel().to(self.device)
            m.load_state_dict(torch.load(run_dir / self.holes[h]["weights"], map_location=self.device))
            self.models[h] = m.eval()
        self.scaler = FeatureScaler.load(run_dir / "scaler.pkl")
        self.wrench_highpass = CausalWrenchHighpass(WRENCH_HIGHPASS_ALPHA)
        self._hidden: dict[str, torch.Tensor | None] = {}
        self._tokens: dict[str, torch.Tensor] = {}
        self._last: dict[str, dict] = {}
        self.reset()

    def reset(self) -> None:
        """Clear the per-episode state: both GRU hidden states, the wrench high-pass baseline and the held tokens. Call once per episode."""
        self._hidden = {h: None for h in HOLES}
        self.wrench_highpass.reset()
        self._tokens = {}
        self._last = {}

    @torch.no_grad()
    def _tokens_of(self, crop: np.ndarray, size: int) -> torch.Tensor:
        px = siglip_preprocess(crop, size).to(self.device, self.dtype)
        return self.encoder(pixel_values=px, interpolate_pos_encoding=size != 224).last_hidden_state.float()

    @torch.no_grad()
    def encode_frames(self, frames: dict[str, np.ndarray]) -> dict[str, torch.Tensor] | None:
        """One tick's SigLIP2 tokens per hole, cropped with the run's own boxes. A camera missing this tick keeps its last tokens;
        returns None until every needed camera has been seen once. Frames are (H, W, 3) uint8 RGB images of the full camera view."""
        for h in HOLES:
            spec = self.holes[h]
            frame = frames.get(spec["camera"])
            if frame is not None and getattr(frame, "size", 0) > 0:
                x0, y0, x1, y1 = spec["roi"]
                self._tokens[h] = self._tokens_of(np.asarray(frame)[y0:y1, x0:x1], spec["size"])
        return dict(self._tokens) if all(h in self._tokens for h in HOLES) else None

    @torch.no_grad()
    def update(self, twist: np.ndarray, wrench: np.ndarray, tokens: dict[str, torch.Tensor]) -> np.ndarray:
        """One streaming step -> (2,) P(A), P(B). ``twist`` (6,) and ``wrench`` (40, 6): the raw TCP-frame measurements of this tick (the causal wrench
        high-pass is applied here). ``tokens`` is encode_frames()'s output."""
        wrench_f = self.wrench_highpass.step(np.asarray(wrench, np.float32))
        x = np.concatenate([np.asarray(twist, np.float32).reshape(-1), wrench_f.reshape(-1)]).reshape(1, -1)
        x_ft = torch.from_numpy(self.scaler.transform(x).astype(np.float32)).to(self.device)
        probs = []
        for h in HOLES:
            logit, self._hidden[h], att, pooled = self.models[h].step(x_ft, tokens[h], self._hidden[h])
            p = torch.sigmoid(logit)
            self._last[h] = {"prob": float(p), "pooled": pooled[0], "attention": att[0],
                             "attended": torch.einsum("kn,nd->kd", att[0], tokens[h][0]).reshape(-1), "mean_tokens": tokens[h][0].mean(0)}
            probs.append(float(p))
        return np.array(probs, np.float32)

    def policy_features(self) -> dict[str, dict[str, np.ndarray]]:
        """Per hole, after update(): attended (1536,), pooled (256,), mean_tokens (768,), prob (1,) as numpy arrays (see the module docstring)."""
        return {h: {"attended": d["attended"].cpu().numpy(), "pooled": d["pooled"].cpu().numpy(), "mean_tokens": d["mean_tokens"].cpu().numpy(),
                    "prob": np.array([d["prob"]], np.float32)} for h, d in self._last.items()}

    @torch.no_grad()
    def score_episode(self, path: str | Path) -> np.ndarray:
        """(T, 2) P(A), P(B) for one RAW episode npz, full-sequence forward (the offline counterpart of reset() + update())."""
        path = Path(path)
        ep = load_twist_wrench_episode(path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
        x_ft = torch.from_numpy(self.scaler.transform(ep["features"]).astype(np.float32)).to(self.device)
        z = np.load(path, allow_pickle=True)
        out = []
        for h in HOLES:
            spec = self.holes[h]; x0, y0, x1, y1 = spec["roi"]
            toks = torch.cat([self._tokens_of(f[y0:y1, x0:x1], spec["size"]) for f in z[spec["camera"]]])
            out.append(torch.sigmoid(self.models[h](x_ft, toks)[0]).cpu().numpy())
        return np.stack(out, axis=1)
