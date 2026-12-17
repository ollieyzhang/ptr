#!/usr/bin/env python3
"""More hole-B attention pictures for the large object (head camera, centered 200x200 crop, model attn_head.py --tag siglip2_Bc --suffix _crop200).
For each evaluation episode (000, 001): 6 frames from before the label turns 1 to after it turns 0. Rows per episode: the crop, and the attention (mean of the 2 queries).
Writes <repo>/images/attention_holeB_large_more.png. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
ROOT = REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"
ROI = (1060, 590, 1260, 790)


def main():
    x0, y0, x1, y1 = ROI
    fig, ax = plt.subplots(4, 6, figsize=(21, 14.5))
    for e, ep in enumerate(("episode_000", "episode_001")):
        d = np.load(REPO / f"data/vision_color_cue/runs/attn_siglip2_Bc_crop200_holeB_train_large_test_large_{ep}.npz")
        p, att, y = d["p"], d["att"].astype(np.float32), d["y"]
        fr = np.load(ROOT / "raw" / f"{ep}.npz", allow_pickle=True)["rgb"]
        dy = np.diff(y.astype(int)); t0, t1 = int(np.where(dy == 1)[0][0]) + 1, int(np.where(dy == -1)[0][0]) + 1
        ts = [max(t0 - 20, 0), t0 - 5, t0 + 5, (t0 + t1) // 2, t1 - 3, min(t1 + 10, len(y) - 1)]
        for c, t in enumerate(ts):
            crop = fr[t][y0:y1, x0:x1]
            m = cv2.resize(att[t].mean(0).reshape(28, 28), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            ax[2 * e, c].imshow(crop); ax[2 * e, c].axis("off")
            ax[2 * e, c].set_title(f"large {ep} hole B, frame {t}\nlabel {int(y[t])} ({'inserted' if y[t] else 'not inserted'}), P = {p[t]:.2f}", fontsize=10)
            ax[2 * e + 1, c].imshow(crop); ax[2 * e + 1, c].imshow(m, cmap="jet", alpha=.5); ax[2 * e + 1, c].axis("off")
            ax[2 * e + 1, c].set_title(f"attention, mean of 2 queries (peak {att[t].mean(0).max():.2f})", fontsize=10)
    fig.tight_layout(); out = REPO / "images" / "attention_holeB_large_more.png"; fig.savefig(out, dpi=60); print("wrote", out)


if __name__ == "__main__":
    main()
