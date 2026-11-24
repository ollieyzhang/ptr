#!/usr/bin/env python3
"""Pure-pose success classifier: the baseline of the pose / pose + F/T / vision comparisons.

Input = ONLY the gripper-tip pose in the EEF-target (jig) frame (6 values per tick, the third feature block of
classifier_common.py's use_pose: the LAST 6 columns of load_twist_wrench_episode's features). No twist, no wrench, no
vision. Everything else is insertion_gru.py's recipe, so it differs from the pose + F/T model (insertion_gru.py
--use-pose --per-hole) only in the missing twist + F/T inputs: the same contact clips, per-hole labels, loss
(pos-weight BCE, label smoothing), AdamW + cosine, 80 epochs, lr 2e-3, hidden 256, dropout 0.2, seed 42, and the same
output head, but a plain Linear -> GRU -> MLP (no wrench encoder).

Subcommands (repo root, car_assembly env):
  train-final   python src/ptr/rewards/place/pose_gru.py train-final --task place_large_cam \\
                    -d data/place_large_cam/episodes/training2/dataset -o data/place_large_cam/runs_training2_nopose
  (scoring: PoseGruPredictor.score_episode(raw_or_clip_npz) -> (T, K) per-hole P, any episode length.)
Writes <output_dir>/pose_gru_<timestamp>/{model_final.pt, scaler.pkl, config.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import (FeatureScaler, causal_highpass_wrench, fit_scaler,
                                                     load_all_episodes, load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import (DEFAULT_EPOCHS, DEFAULT_GRAD_CLIP, DEFAULT_LABEL_SMOOTHING,
                                                 DEFAULT_LR, DEFAULT_SEED, DEFAULT_WEIGHT_DECAY, TWIST_SOURCE,
                                                 WRENCH_HIGHPASS_ALPHA, _TASK_CONFIGS, _bce_loss,
                                                 _demonstrated_target, _pos_weight)

POSE_DIM = 6
HIDDEN, DROPOUT = 256, 0.2


class PoseGRU(nn.Module):
    """Linear -> GRU -> MLP, the StatefulGRU layout without the wrench encoder."""

    def __init__(self, input_dim: int = POSE_DIM, output_dim: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, HIDDEN)
        self.gru = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.output_fc = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
                                       nn.Linear(HIDDEN, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (B, T, D) -> (B, T, K) logits
        return self.output_fc(self.gru(self.input_proj(x))[0])


def _pose_features(path: Path, target, per_hole: bool = False) -> dict:
    ep = load_twist_wrench_episode(
        path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=True, demonstrated_chassis_t_eef_target=target,
        per_hole_labels=per_hole)
    ep["features"] = ep["features"][:, -POSE_DIM:]
    return ep


class PoseGruPredictor:
    def __init__(self, run_dir: str, task: str = "place_large_cam"):
        run = Path(run_dir)
        ckpt = torch.load(run / "model_final.pt", map_location="cpu", weights_only=False)
        self.model = PoseGRU(ckpt["input_dim"], ckpt["output_dim"])
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.scaler = FeatureScaler.load(run / "scaler.pkl")
        self.target = _demonstrated_target(task)

    def score_episode(self, path: Path) -> np.ndarray:
        z = self.scaler.transform(_pose_features(Path(path), self.target)["features"]).astype(np.float32)
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()


def train_final(data_dir: str, output_dir: str, task: str, seg_glob: str = "*_clean_contact.npz",
                epochs: int = DEFAULT_EPOCHS, lr: float = DEFAULT_LR, seed: int = DEFAULT_SEED) -> Path:
    target = _demonstrated_target(task)
    episodes = [_pose_features(p, target, per_hole=True)
                for p in sorted(Path(data_dir).glob(seg_glob))]
    hole_names = episodes[0]["hole_names"]
    scaler = fit_scaler([ep["features"] for ep in episodes], clip_value=10.0)
    data = [(torch.from_numpy(scaler.transform(ep["features"])), torch.from_numpy(ep["labels"])) for ep in episodes]
    print(f"Training FINAL PoseGRU on {len(data)} clip(s), pose only ({POSE_DIM} inputs), per-hole {hole_names}")
    torch.manual_seed(seed)
    model = PoseGRU(POSE_DIM, len(hole_names))
    pos_weight = _pos_weight(data, torch.device("cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=DEFAULT_WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        model.train()
        for i in rng.permutation(len(data)):
            x, y = data[i]
            opt.zero_grad()
            loss = _bce_loss(model(x.unsqueeze(0)).squeeze(0), y, pos_weight, DEFAULT_LABEL_SMOOTHING)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), DEFAULT_GRAD_CLIP)
            opt.step()
        sched.step()
    run_dir = Path(output_dir) / f"pose_gru_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True)
    torch.save({"model_state_dict": model.state_dict(), "input_dim": POSE_DIM, "output_dim": len(hole_names),
                "hole_names": hole_names}, run_dir / "model_final.pt")
    scaler.save(run_dir / "scaler.pkl")
    (run_dir / "config.json").write_text(json.dumps(
        {"inputs": "pose in the EEF-target frame only (6)", "task": task, "epochs": epochs, "lr": lr, "seed": seed,
         "hole_names": hole_names, "num_clips": len(data),
         "clips": [str(ep["path"].name) for ep in episodes]}, indent=2))
    print(f"Saved {run_dir}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train-final"])
    ap.add_argument("-d", "--data_dir", required=True)
    ap.add_argument("-o", "--output_dir", required=True)
    ap.add_argument("--task", required=True, choices=sorted(_TASK_CONFIGS))
    ap.add_argument("--seg-glob", default="*_clean_contact.npz")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = ap.parse_args()
    train_final(a.data_dir, a.output_dir, a.task, a.seg_glob, a.epochs, a.lr, a.seed)


if __name__ == "__main__":
    main()
