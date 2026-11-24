#!/usr/bin/env python3
"""Live predictor of the F/T-only PER-HOLE StatefulGRU (twist + wrench, no pose, no camera): the model trained by ``insertion_gru.py --train-final --per-hole-labels`` (config.json has data.per_hole_labels, two
outputs A, B). Has the interface of ``AttnFtResnetPredictor`` that ``PlaceFusionSuccessClassifier`` drives, so the same live reward (min over holes held 5 steps, mean as reward) and the fusion dashboard of
tests/1test_success_reward.py work with it. The cameras are only DISPLAYED (full frames); the model never reads them, so lighting and camera position cannot change its output.

Per step: wrench high-pass (causal EMA, alpha from the run's config), z-scored [twist(6), wrench(40 x 6)] with the run's scaler, one GRU step, sigmoid of the two logits (no smoothing, like the offline scoring).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.ptr.rewards.place.classifier_common import CausalWrenchHighpass, FeatureScaler, WrenchEncoder
from src.ptr.rewards.place.insertion_gru import StatefulGRU

DISPLAY_CAMERAS = ("rgb_left_wrist", "rgb", "rgb_right_wrist")
FRAME_BOX = {"rgb": (0, 0, 1280, 1024), "rgb_left_wrist": (0, 0, 640, 512), "rgb_right_wrist": (0, 0, 640, 512)}   # whole frame: no crop


def is_ft_hole_run(run_dir: str | Path) -> bool:
    """True for a per-hole F/T-only run folder (config.json data.per_hole_labels, no vision encoder)."""
    path = Path(run_dir) / "config.json"
    if not path.exists() or not (Path(run_dir) / "model_final.pt").exists():
        return False
    cfg = json.loads(path.read_text())
    return bool(cfg.get("data", {}).get("per_hole_labels")) and "encoder" not in cfg and "encoder" not in cfg.get("data", {})


class FtHoleGruPredictor:
    def __init__(self, run_dir: str | Path, device: str = "cpu"):
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        data, feats = cfg["data"], cfg["data"]["features"]
        assert data.get("per_hole_labels"), f"{run_dir}: not a per-hole run"
        assert not feats.get("use_pose", False) and feats.get("use_wrench", True) and not feats.get("use_arm_action", True) and feats.get("use_arm_action_wo_compliance", True)
        assert data.get("velocity_frame") == "tcp" and data.get("wrench_subsample") is None and data.get("twist_source") == "pose_diff"
        we = cfg["model"]["wrench_encoder"]
        assert we.get("enabled", False)
        self.hole_names = [str(n) for n in data["hole_names"]]
        self.use_pose, self.use_ft, self.vision_window_len = False, True, 1
        self.demonstrated_chassis_t_eef_target = None
        self.device = torch.device(device)
        samples, axes = data.get("wrench_samples_per_step", 40), 6
        encoder = WrenchEncoder(samples_per_step=samples, n_axes=axes, embed_dim=we.get("embed_dim", 48), hidden_channels=we.get("hidden_channels", [32, 64]),
                                kernel_size=we.get("kernel_size", 5), pool=we.get("pool", "adaptive_avg"))
        gru = cfg["model"]["stateful_gru"]
        ckpt = torch.load(run_dir / "model_final.pt", map_location=self.device, weights_only=False)
        assert ckpt.get("output_dim", 1) == len(self.hole_names), (ckpt.get("output_dim"), self.hole_names)
        self.model = StatefulGRU(input_dim=ckpt["input_dim"], hidden_size=gru.get("hidden_size", 64), num_layers=gru.get("num_layers", 2), dropout=gru.get("dropout", 0.2),
                                 wrench_encoder=encoder, wrench_start_idx=6, wrench_raw_dim=samples * axes, n_wrench_axes=axes, wrench_samples_per_step=samples,
                                 output_dim=len(self.hole_names))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model = self.model.to(self.device).eval()
        self.scaler = FeatureScaler.load(run_dir / "scaler.pkl")
        self.wrench_highpass = CausalWrenchHighpass(cfg["preprocess"]["wrench_highpass"].get("ema_alpha", 0.1))
        self.cameras = list(DISPLAY_CAMERAS)           # shown by the live dashboard only
        self.rois = dict(FRAME_BOX)
        self.encoder = SimpleNamespace(output_dim=0)   # no vision feature: vision_dim = 0
        self._hidden = None
        self.reset()

    def reset(self) -> None:
        self._hidden = self.model.init_hidden(batch_size=1, device=self.device)
        self.wrench_highpass.reset()

    def encode_frames(self, frames: dict) -> np.ndarray:
        return np.zeros(0, np.float32)                 # nothing to compute: the cameras are not an input

    def last_tokens(self):
        return None

    @torch.no_grad()
    def update(self, twist: np.ndarray, wrench: np.ndarray, pose=None, vision=None) -> np.ndarray:
        """One streaming step -> ``(K,)`` P(placed) per hole. ``twist`` (6,), ``wrench`` (40, 6): raw TCP-frame measurements (the causal high-pass is applied here)."""
        wrench_f = self.wrench_highpass.step(np.asarray(wrench, np.float32))
        x = np.concatenate([np.asarray(twist, np.float32).reshape(-1), wrench_f.reshape(-1)]).reshape(1, -1)
        x_t = torch.from_numpy(self.scaler.transform(x).astype(np.float32)).unsqueeze(0).to(self.device)
        logits, self._hidden = self.model.step(x_t, self._hidden)
        return torch.sigmoid(logits).reshape(-1).cpu().numpy().astype(np.float32)
