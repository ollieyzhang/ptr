#!/usr/bin/env python3
"""Hole B attention, both objects, one frame before the insertion (label 0) and one after (label 1), evaluation episode 001.
Large: head-camera model on the arm-free crop x 1060-1260, y 590-790 (200x200, resized to 448x448, 28x28 tokens; attn_head.py --tag siglip2_Bc --suffix _crop200).
Middle: right wrist camera only (crop 420,220,640,512, 14x14 tokens; attn_head_mv.py, first run). Writes <repo>/images/attention_holeB_both_objects_crop200.png.
Usage (repo root, car_assembly env): python <this file> [--before 10 --after 10]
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
RUNS = REPO / "data/vision_color_cue/runs"
ROOTS = {"large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", "middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--before", type=int, default=10); ap.add_argument("--after", type=int, default=10)
    a = ap.parse_args()
    ml = np.load(RUNS / "attn_siglip2_Bc_crop200_holeB_train_large_test_large_episode_001.npz")
    mm = np.load(RUNS / "attn_mv_holeB_right_wrist_only_test_middle_rw_episode_001.npz")
    rows = [("large", "head camera, arm-free centered crop 200x200 (28x28 tokens)", "rgb", (1060, 590, 1260, 790), ml["att"], ml["p"], ml["y"], 28),
            ("middle", "right wrist camera only (14x14 tokens)", "rgb_right_wrist", (420, 220, 640, 512), mm["att"], mm["p"], mm["y"], 14)]
    fig, ax = plt.subplots(2, 4, figsize=(15, 9.5))
    for r, (obj, view, cam, (x0, y0, x1, y1), att, p, y, g) in enumerate(rows):
        fr = np.load(ROOTS[obj] / "raw" / "episode_001.npz", allow_pickle=True)[cam]
        t0 = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 1
        for c, (t, name) in enumerate([(t0 - a.before, "NOT inserted"), (t0 + a.after, "inserted")]):
            crop = fr[t][y0:y1, x0:x1]
            m = cv2.resize(att[t].astype(np.float32).mean(0).reshape(g, g), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            ax[r, 2 * c].imshow(crop); ax[r, 2 * c].axis("off")
            ax[r, 2 * c].set_title(f"{obj} hole B, {view}\nframe {t}: {name} (label {int(y[t])}), model P = {p[t]:.2f}", fontsize=9)
            ax[r, 2 * c + 1].imshow(crop); ax[r, 2 * c + 1].imshow(m, cmap="jet", alpha=.5); ax[r, 2 * c + 1].axis("off")
            ax[r, 2 * c + 1].set_title(f"attention, mean of 2 queries (peak {att[t].astype(np.float32).mean(0).max():.2f})", fontsize=9)
    fig.tight_layout(); out = REPO / "images" / "attention_holeB_both_objects_crop200.png"; fig.savefig(out, dpi=75); print("wrote", out)


if __name__ == "__main__":
    main()
