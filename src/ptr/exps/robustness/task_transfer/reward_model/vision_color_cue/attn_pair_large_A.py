#!/usr/bin/env python3
"""Attention of the hole-A head (trained on the same object, augmented run) on two frames of evaluation episode 001 of one object:
one before the insertion (label 0) and one after hole A is filled (label 1). Top row: the ROI crop; bottom row: attention (mean of the 2 queries) over the crop.
Writes <repo>/images/attention_<object>_holeA_before_after.png.
Usage (repo root, car_assembly env): python <this file> [--obj large|middle --ep episode_001 --before 10 --after 10]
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
ROOTS = {"large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", "middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2"}
ROI = (272, 134, 464, 326)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--obj", default="large", choices=list(ROOTS)); ap.add_argument("--ep", default="episode_001")
    ap.add_argument("--before", type=int, default=10); ap.add_argument("--after", type=int, default=10)
    a = ap.parse_args()
    d = np.load(REPO / f"data/vision_color_cue/runs/attn_siglip2_A_aug_holeA_train_{a.obj}_test_{a.obj}_{a.ep}.npz")
    p, att, y = d["p"], d["att"].astype(np.float32), d["y"]
    t0 = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 1
    fr = np.load(ROOTS[a.obj] / "raw" / f"{a.ep}.npz", allow_pickle=True)["rgb_left_wrist"]
    x0, y0, x1, y1 = ROI
    fig, ax = plt.subplots(2, 2, figsize=(10, 10))
    for c, (t, name) in enumerate([(t0 - a.before, "NOT inserted (label 0)"), (t0 + a.after, "inserted (label 1)")]):
        crop = fr[t][y0:y1, x0:x1]
        m = cv2.resize(att[t].mean(0).reshape(14, 14), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        ax[0, c].imshow(crop); ax[0, c].set_title(f"{a.obj} {a.ep} hole A, frame {t}: {name}\nmodel P(inserted) = {p[t]:.2f}, label = {int(y[t])}", fontsize=10); ax[0, c].axis("off")
        ax[1, c].imshow(crop); ax[1, c].imshow(m, cmap="jet", alpha=.5); ax[1, c].set_title(f"attention (mean of 2 queries), peak weight {att[t].mean(0).max():.2f}", fontsize=10); ax[1, c].axis("off")
    (REPO / "images").mkdir(exist_ok=True)
    fig.tight_layout(); out = REPO / "images" / f"attention_{a.obj}_holeA_before_after.png"; fig.savefig(out, dpi=80); print("wrote", out, "frames", t0 - a.before, t0 + a.after)


if __name__ == "__main__":
    main()
