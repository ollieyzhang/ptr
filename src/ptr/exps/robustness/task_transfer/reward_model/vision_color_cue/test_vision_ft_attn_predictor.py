#!/usr/bin/env python3
"""Replay test of VisionAttnFtPredictor (src/ptr/rewards/place/vision_ft_attn_gru.py) with the deployed folders data/vision_color_cue/deploy/<object>.
Each evaluation episode (000, 001) is streamed tick by tick: raw camera frames -> encode_frames(), raw twist + raw 40x6 wrench window (from the loader with an identity wrench
transform) -> update(). The streaming P(A), P(B) are compared with score_episode() (full-sequence forward) and with the hole labels; per-tick latency and the policy_features shapes
are reported. Usage (repo root, car_assembly env): python <this file>
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.classifier_common import load_twist_wrench_episode
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE
from src.ptr.rewards.place.vision_ft_attn_gru import VisionAttnFtPredictor
from attn_head import EVAL


def main():
    for obj in ("middle", "large"):
        pred = VisionAttnFtPredictor(REPO / "data/vision_color_cue/deploy" / obj)
        root, eps = EVAL[obj]
        for ep in eps:
            raw = root / "raw" / f"{ep}.npz"
            ft = load_twist_wrench_episode(raw, wrench_transform=lambda w: w, twist_source=TWIST_SOURCE, use_pose=False)["features"].astype(np.float32)
            twist, wrench = ft[:, :6], ft[:, 6:].reshape(len(ft), 40, 6)
            z = np.load(raw, allow_pickle=True)
            cams = {c: z[c] for c in pred.cameras}
            lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
            pred.reset(); P, lat = [], []
            for t in range(len(ft)):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                tok = pred.encode_frames({c: cams[c][t] for c in cams})
                P.append(pred.update(twist[t], wrench[t], tok))
                torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1e3)
            P = np.stack(P); off = pred.score_episode(raw); feats = pred.policy_features()
            acc = [((P[:, i] >= pred.threshold) == lab[:, i]).mean() for i in range(2)]
            print(f"{obj} {ep}: {len(P)} ticks | streaming vs offline max |dP| A {np.abs(P[:, 0] - off[:, 0]).max():.4f} B {np.abs(P[:, 1] - off[:, 1]).max():.4f} | "
                  f"accuracy@0.85 A {100 * acc[0]:.1f}% B {100 * acc[1]:.1f}% | latency per tick median {np.median(lat[10:]):.1f} ms, p95 {np.percentile(lat[10:], 95):.1f}, max {np.max(lat[10:]):.1f}")
        print(f"  policy_features shapes ({obj}): " + ", ".join(f"{h}: " + "/".join(f"{k}{tuple(v.shape)}" for k, v in d.items()) for h, d in feats.items()))
        del pred; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
