#!/usr/bin/env python3
"""Hole A / hole B success predictor with a frozen ResNet18 + frozen vision-only attention + F/T, for the online reward (CPU-friendly).

Drop-in for ``VisionFtGruPredictor`` inside ``PlaceFusionSuccessClassifier`` (same attributes and methods: hole_names, cameras, rois, use_pose, encoder.output_dim, reset,
encode_frames, update, score_episode), so the fusion rule stays as before: success = min(A, B) held for ``success_window`` steps, reward = mean(A, B).
Only the checkpoint, the crop box and the camera of each hole differ, and they come from ``<run_dir>/config.json``:

    holes: {A: {camera, roi, input_hw, token_grid, weights}, B: {...}}     e.g. large: A = left wrist (tight box), B = head; middle: A = left wrist, B = right wrist

Per hole: crop the camera frame -> resize -> frozen ImageNet ResNet18 up to layer3 (256-d tokens) -> frozen attention pooler (2 queries, taken from the vision-only model, so it attends the hole)
-> 256-d; the twist + high-passed 40 x 6 wrench window -> scaler -> wrench encoder -> Linear 64; concatenated -> stateful GRU(128) -> sigmoid.
Trained by exps/robustness/task_transfer/reward_model/vision_color_cue/train_fused_frozen_attention.py (data/vision_color_cue/fused_frozen_attn/resnet18/<object>/).
About 20 ms per step for both holes on 4 CPU threads (resnet_cpu_latency.py).

policy_vision_run_dir: the policy of place_large_cam reads its vision input from the reward classifier (3 cameras x 512 ResNet18 global-pooled features, a pretrained warm start; see
PolicyInputConfig). If given, a legacy ``vision_ft_gru.py`` run folder supplies exactly those features through ``encode_frames`` (same crops, same encoder), so the policy input does not
change when the reward model changes; the probabilities always come from the new model. Without it, ``encode_frames`` returns the two 256-d attended vectors (512 numbers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (CausalWrenchHighpass, FeatureScaler, causal_highpass_wrench,  # noqa: E402
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel  # noqa: E402

ENCODER_NAME = "resnet18-layer3"
RESNET_WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
HOLES = ("A", "B")


def crop_resize(frame: np.ndarray, roi, hw) -> np.ndarray:
    """Crop box (x0, y0, x1, y1) of an RGB frame, resized to (H, W) like the training token caches."""
    x0, y0, x1, y1 = [int(v) for v in roi]; H, W = hw
    crop = np.asarray(frame)[y0:y1, x0:x1]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC if max(H, W) > max(crop.shape[:2]) else cv2.INTER_AREA)


class AttnFtResnetPredictor:
    def __init__(self, run_dir: str | Path, device: str = "cpu", policy_vision_run_dir: str | Path | None = None, policy_pool: str = "torch"):
        if policy_pool not in ("torch", "jax", "resnet_gap"):
            raise ValueError(f"policy_pool must be torch|jax|resnet_gap, got {policy_pool!r}")
        self.policy_pool = policy_pool          # which implementation of the frozen attention makes the POLICY's attended vectors (the reward GRU always uses the torch one)
        import torchvision
        run_dir = Path(run_dir)
        self.config = json.loads((run_dir / "config.json").read_text())
        if self.config.get("encoder") != ENCODER_NAME:
            raise ValueError(f"{run_dir}: encoder {self.config.get('encoder')!r}, expected {ENCODER_NAME!r}")
        self.device = torch.device(device)
        self.hole_names = list(HOLES)
        self.holes = {h: self.config["holes"][h] for h in HOLES}
        self.use_pose, self.use_ft, self.vision_window_len = False, True, 1
        self.demonstrated_chassis_t_eef_target = None
        if not RESNET_WEIGHTS.exists():
            raise FileNotFoundError(f"ImageNet ResNet18 weights not found: {RESNET_WEIGHTS} (copy them there if the machine is offline)")
        self.resnet = torchvision.models.resnet18(); self.resnet.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu"))
        self.resnet = self.resnet.to(self.device).eval()
        self.models = {}
        for h in HOLES:
            m = VisionFtModel(d_in=int(self.config["token_dim"]), use_ft=True).to(self.device)
            m.load_state_dict(torch.load(run_dir / self.holes[h]["weights"], map_location=self.device)); self.models[h] = m.eval()
        self._jax_pool = {}
        if policy_pool == "jax":
            import jax
            from src.ptr.rewards.place.jax_attention_pool import load_pool
            for h in HOLES:
                mod, params, _ = load_pool(run_dir / self.holes[h]["weights"])
                self._jax_pool[h] = jax.jit(lambda x, m=mod, p=params: m.apply(p, x)[0])        # same weights as the torch pool (checked to ~1e-6 in float32)
        self.scaler = FeatureScaler.load(run_dir / "scaler.pkl")
        self.wrench_highpass = CausalWrenchHighpass(WRENCH_HIGHPASS_ALPHA)
        # cameras / crop boxes of this reward (for the live viewers and the camera sanity check)
        own = [self.holes[h]["camera"] for h in HOLES]
        self.rois = {self.holes[h]["camera"]: tuple(self.holes[h]["roi"]) for h in HOLES}
        self._legacy = None
        if policy_vision_run_dir is not None:
            from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor
            self._legacy = VisionFtGruPredictor(policy_vision_run_dir, device=str(device))
            self.cameras = list(self._legacy.cameras) + [c for c in own if c not in self._legacy.cameras]
            self.rois = {**{c: tuple(b) for c, b in self._legacy.rois.items()}, **self.rois}      # legacy boxes for the cameras only the policy uses
            self.encoder = SimpleNamespace(output_dim=self._legacy.encoder.output_dim)             # vision_dim = len(cameras) x 512, as the policy expects
        elif policy_pool == "resnet_gap":
            self.cameras = own
            self.encoder = SimpleNamespace(output_dim=512)                                         # per camera: ResNet18 global-average feature (layer4 on the same crop), no attention
        else:
            self.cameras = own
            self.encoder = SimpleNamespace(output_dim=2 * 128)                                     # two cameras x 256 = the two attended vectors
        self._hidden: dict = {}
        self._pooled: dict = {}
        self.reset()

    def reset(self) -> None:
        """Clear the per-episode state: GRU hidden states, wrench high-pass baseline, held attended vectors (and the legacy encoder's held features)."""
        self._hidden = {h: None for h in HOLES}
        self._pooled = {}
        self._policy_pooled = {}
        self._gap = {}
        self._last_tokens = {}
        self.wrench_highpass.reset()
        if self._legacy is not None:
            self._legacy.reset()

    @torch.no_grad()
    def _tokens(self, imgs: list[np.ndarray]) -> torch.Tensor:
        x = torch.from_numpy(((np.stack(imgs).astype(np.float32) / 255. - MEAN) / STD)).permute(0, 3, 1, 2).to(self.device)
        r = self.resnet
        x = r.layer3(r.layer2(r.layer1(r.maxpool(r.relu(r.bn1(r.conv1(x)))))))
        return x.flatten(2).transpose(1, 2)

    @torch.no_grad()
    def encode_frames(self, frames: dict[str, np.ndarray]) -> np.ndarray | None:
        """Crop each hole's camera, attend it (frozen pooler) and keep the 256-d vector for update(). Returns the vision feature of this tick for the caller: the legacy 3-camera ResNet18
        feature when ``policy_vision_run_dir`` is set (what the policy consumes), else the two attended vectors; None until every camera has been seen once."""
        for h in HOLES:
            spec = self.holes[h]; frame = frames.get(spec["camera"])
            if frame is not None and getattr(frame, "size", 0) > 0:
                tok = self._tokens([crop_resize(frame, spec["roi"], spec["input_hw"])])
                self._pooled[h] = self.models[h].pool(tok)[0]
                self._last_tokens[h] = tok[0].cpu().numpy().astype(np.float16)         # (N, 256): what a trainable policy pooler reads
                if self.policy_pool == "resnet_gap":
                    gh, gw = self.holes[h]["token_grid"]
                    self._gap[h] = self.resnet.layer4(tok.transpose(1, 2).reshape(1, -1, gh, gw)).mean((2, 3))[0].cpu().numpy().astype(np.float32)   # (512,)
                if self._jax_pool:
                    self._policy_pooled[h] = np.asarray(self._jax_pool[h](tok.cpu().numpy()), np.float32).ravel()
        legacy = self._legacy.encode_frames(frames) if self._legacy is not None else None
        if any(h not in self._pooled for h in HOLES):
            return None
        if self._legacy is not None:
            return legacy
        if self.policy_pool == "resnet_gap":
            return np.concatenate([self._gap[h] for h in HOLES]).astype(np.float32)               # ResNet18 global-average feature of each hole's crop (the resnet_tcn policy input)
        if self._jax_pool:
            return np.concatenate([self._policy_pooled[h] for h in HOLES]).astype(np.float32)      # attended vectors from the JAX attention layer
        return np.concatenate([self._pooled[h].cpu().numpy().ravel() for h in HOLES]).astype(np.float32)

    def last_tokens(self) -> dict | None:
        """{hole: (N, 256) float16} ResNet18 layer3 tokens of the last encode_frames() call (None until every hole has been seen)."""
        return dict(self._last_tokens) if all(h in self._last_tokens for h in HOLES) else None

    @torch.no_grad()
    def update(self, twist: np.ndarray, wrench: np.ndarray, pose: np.ndarray | None, vision: np.ndarray | None) -> np.ndarray:
        """One streaming step -> (2,) P(A), P(B). ``twist`` (6,) and ``wrench`` (40, 6): raw TCP-frame measurements (the causal high-pass is applied here). ``pose`` and ``vision`` are
        accepted for the VisionFtGruPredictor interface and ignored: the attended vectors of this tick were stored by encode_frames()."""
        wrench_f = self.wrench_highpass.step(np.asarray(wrench, np.float32))
        x = np.concatenate([np.asarray(twist, np.float32).reshape(-1), wrench_f.reshape(-1)]).reshape(1, -1)
        x_ft = torch.from_numpy(self.scaler.transform(x).astype(np.float32)).to(self.device)
        probs = []
        for h in HOLES:
            m = self.models[h]
            f = m.ft(m.enc._encode_wrench(x_ft))
            o, self._hidden[h] = m.gru(torch.cat([self._pooled[h], f], 1)[None], self._hidden[h])
            probs.append(float(torch.sigmoid(m.out(o[0]))))
        return np.array(probs, np.float32)

    @torch.no_grad()
    def score_episode(self, path: str | Path) -> np.ndarray:
        """(T, 2) P(A), P(B) for one RAW episode npz, full-sequence forward (the offline counterpart of reset() + encode_frames() + update())."""
        path = Path(path)
        ep = load_twist_wrench_episode(path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
        x_ft = torch.from_numpy(self.scaler.transform(ep["features"]).astype(np.float32)).to(self.device)
        z = np.load(path, allow_pickle=True); out = []
        for h in HOLES:
            spec = self.holes[h]
            tok = torch.cat([self._tokens([crop_resize(f, spec["roi"], spec["input_hw"]) for f in z[spec["camera"]][i:i + 64]]) for i in range(0, len(z[spec["camera"]]), 64)])
            out.append(torch.sigmoid(self.models[h](x_ft, tok)[0]).cpu().numpy())
        return np.stack(out, axis=1)
