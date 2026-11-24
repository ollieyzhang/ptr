#!/usr/bin/env python3
"""Attention maps of the SigLIP2 attention head (attn_head.py): where does each of the 2 queries look in the hole's camera crop?
Rows = (trained on -> tested on) x 2 queries; columns = 3 frames of episode 001 (10 before, 5 and 40 after the label of the hole turns 1), plus the mean map over all frames.
Titles give P(success) of the model and the label. Usage (repo root, car_assembly env): python <this file> --hole A --cam rgb_left_wrist --roi 272 134 464 326 --tag siglip2_A
"""
import argparse
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
EVAL = {"middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2", "large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hole", default="A"); ap.add_argument("--cam", default="rgb_left_wrist")
    ap.add_argument("--roi", nargs=4, type=int, default=[272, 134, 464, 326]); ap.add_argument("--tag", default="siglip2_A")
    ap.add_argument("--grid", type=int, default=14); ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    x0, y0, x1, y1 = a.roi
    runs = REPO / "data/vision_color_cue/runs"
    frames = {obj: np.load(EVAL[obj] / "raw" / "episode_001.npz", allow_pickle=True)[a.cam] for obj in EVAL}
    pairs = [(tr, te) for tr in ("middle", "large") for te in ("middle", "large")]
    fig, ax = plt.subplots(len(pairs) * 2, 4, figsize=(13, 3.3 * len(pairs) * 2))
    for pi, (tr, te) in enumerate(pairs):
        d = np.load(runs / f"attn_{a.tag}{a.suffix}_hole{a.hole}_train_{tr}_test_{te}_episode_001.npz")
        p, att, y = d["p"], d["att"].astype(np.float32), d["y"]
        t0 = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 1
        for k in range(att.shape[1]):
            r = pi * 2 + k
            for c, t in enumerate([t0 - 10, t0 + 5, t0 + 40, None]):
                crop = frames[te][min(max(t, 0), len(y) - 1) if t is not None else t0 + 5][y0:y1, x0:x1]
                m = att[min(max(t, 0), len(y) - 1), k] if t is not None else att[:, k].mean(0)
                m = cv2.resize(m.reshape(a.grid, a.grid), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
                ax[r, c].imshow(crop); ax[r, c].imshow(m, cmap="jet", alpha=.5); ax[r, c].axis("off")
                ttl = f"train {tr} -> test {te}, query {k + 1}, " + (f"f{t}: P={p[t]:.2f}, label={int(y[t])}" if t is not None else "mean over frames")
                ax[r, c].set_title(ttl, fontsize=7)
    fig.tight_layout(); out = HERE / "images" / f"attention_{a.tag}{a.suffix}_hole{a.hole}.png"; fig.savefig(out, dpi=55); plt.close(fig); print("wrote", out)


if __name__ == "__main__":
    main()
