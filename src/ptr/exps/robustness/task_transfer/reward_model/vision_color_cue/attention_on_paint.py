#!/usr/bin/env python3
"""How much of the attention of the deployed Vision + F/T models lies on the painted patch? (measurement only: the paint color mask is not used by any model)
Every 3rd frame of evaluation episodes 000+001 of each object; attention = mean of the 2 queries (and each query alone) summed over the tokens that cover the paint mask
(closed, token covered >= 30%). Masks: red (hole B, both objects) and blue (hole A, large object only; the middle object's dark blue-purple paint is not reliably detected, so it is skipped).
Reference rows from the earlier vision-only heads (no F/T), measured with the same kind of mask: middle right wrist 96%, large head crop 200x133 69%.
Usage (repo root, car_assembly env): python <this file>
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.classifier_common import FeatureScaler
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import EVAL
from train_export_vision_ft import ft_features
from attention_gallery import DEPLOY, EVT, GRID

dev = "cuda"


def mask(crop, color):
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if color == "red":
        m = (((h <= 10) | (h >= 170)) & (s >= 55) & (v >= 28)).astype(np.uint8)
    else:
        m = ((h >= 100) & (h <= 130) & (s >= 110) & (v >= 40)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))


def main():
    print("encoder   object hole | attention on paint: mean of queries (median) | query 1 / query 2 | paint tokens = share of crop | frames")
    for enc, (dep, d_in) in DEPLOY.items():
        for obj in ("large", "middle"):
            root, eps = EVAL[obj]
            cfg = json.loads((dep / obj / "config.json").read_text()); scaler = FeatureScaler.load(dep / obj / "scaler.pkl")
            for hole, color in (("A", "blue"), ("B", "red")):
                if obj == "middle" and hole == "A":
                    continue
                spec = cfg["holes"][hole]; x0, y0, x1, y1 = spec["roi"]; gh, gw = GRID[enc][(obj, hole)]
                model = VisionFtModel(d_in=d_in).to(dev).eval(); model.load_state_dict(torch.load(dep / obj / spec["weights"]))
                tot, q1, q2, base = [], [], [], []
                for ep in eps:
                    x_ft = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{ep}.npz")).astype(np.float32)).to(dev)
                    tok = torch.from_numpy(np.load(EVT[enc][(obj, hole)] / f"{ep}.npy")).to(dev).float()
                    with torch.no_grad():
                        att = model(x_ft, tok)[1].cpu().numpy()
                    cam = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)[spec["camera"]]
                    for t in range(0, len(cam), 3):
                        m = mask(cam[t][y0:y1, x0:x1], color).astype(np.float32)
                        rt = (cv2.resize(m, (gw, gh), interpolation=cv2.INTER_AREA) >= 0.3).reshape(-1)
                        if rt.sum() == 0:
                            continue
                        a = att[t]; tot.append(a.mean(0)[rt].sum()); q1.append(a[0][rt].sum()); q2.append(a[1][rt].sum()); base.append(rt.mean())
                print(f"{enc:8s}  {obj:6s} {hole} ({color:4s}) | {100 * np.mean(tot):3.0f}% ({100 * np.median(tot):3.0f}%) | {100 * np.mean(q1):3.0f}% / {100 * np.mean(q2):3.0f}% | {100 * np.mean(base):2.0f}% | {len(tot)}")


if __name__ == "__main__":
    main()
