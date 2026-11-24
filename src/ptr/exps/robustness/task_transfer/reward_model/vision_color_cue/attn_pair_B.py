#!/usr/bin/env python3
"""Hole B attention, both objects, one frame before the insertion (label 0) and one after (label 1), evaluation episode 001.
Large: the head-camera model trained on the large object (attn_head.py, hole B, 448 px, 28x28 tokens). Middle: the right wrist + head model trained on the middle
object (attn_head_mv.py, one attention pooler per view): its right wrist (14x14) and head (28x28) attention. Per frame: plain crop and attention (mean of the 2 queries).
Writes <repo>/images/attention_holeB_both_objects.png. Usage (repo root, car_assembly env): python <this file> [--before 10 --after 10]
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
ROI = {"rgb": (512, 320, 1280, 1024), "rgb_right_wrist": (420, 220, 640, 512)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--before", type=int, default=10); ap.add_argument("--after", type=int, default=10)
    a = ap.parse_args()
    ml = np.load(RUNS / "attn_siglip2_B_aug_holeB_train_large_test_large_episode_001.npz")
    mm = np.load(RUNS / "attn_mv_holeB_right_wrist_plus_head_perview_test_middle_rw-head_episode_001.npz")
    rows = [("large", "head camera (28x28 tokens)", "rgb", ml["att"], ml["p"], ml["y"], 28),
            ("middle", "right wrist camera (14x14 tokens)", "rgb_right_wrist", mm["att_rw"], mm["p"], mm["y"], 14),
            ("middle", "head camera (28x28 tokens)", "rgb", mm["att_head"], mm["p"], mm["y"], 28)]
    fig, ax = plt.subplots(3, 4, figsize=(17, 12.5))
    frames = {o: {} for o in ROOTS}
    for r, (obj, view, cam, att, p, y, g) in enumerate(rows):
        if cam not in frames[obj]:
            frames[obj][cam] = np.load(ROOTS[obj] / "raw" / "episode_001.npz", allow_pickle=True)[cam]
        t0 = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 1
        x0, y0, x1, y1 = ROI[cam]
        for c, (t, name) in enumerate([(t0 - a.before, "NOT inserted"), (t0 + a.after, "inserted")]):
            crop = frames[obj][cam][t][y0:y1, x0:x1]
            m = cv2.resize(att[t].astype(np.float32).mean(0).reshape(g, g), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            ax[r, 2 * c].imshow(crop); ax[r, 2 * c].axis("off")
            ax[r, 2 * c].set_title(f"{obj} hole B, {view}\nframe {t}: {name} (label {int(y[t])}), model P = {p[t]:.2f}", fontsize=9)
            ax[r, 2 * c + 1].imshow(crop); ax[r, 2 * c + 1].imshow(m, cmap="jet", alpha=.5); ax[r, 2 * c + 1].axis("off")
            ax[r, 2 * c + 1].set_title(f"attention, mean of 2 queries (peak {att[t].astype(np.float32).mean(0).max():.2f})", fontsize=9)
    (REPO / "images").mkdir(exist_ok=True)
    fig.tight_layout(); out = REPO / "images" / "attention_holeB_both_objects.png"; fig.savefig(out, dpi=75); print("wrote", out)


if __name__ == "__main__":
    main()
