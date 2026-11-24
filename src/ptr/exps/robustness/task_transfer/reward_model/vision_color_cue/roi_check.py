#!/usr/bin/env python3
"""Full-resolution ROI crops (the split-vision model's own regions) around the labeled insertion, middle vs large.
Hole A: left wrist ROI 272,134,464,326 and right wrist ROI 420,220,640,512. Hole B: head ROI 512,320,1280,1024 and right wrist ROI.
Rows = object x camera; columns = 20 frames before, 2 and 15 frames after the label turns 1. Read-only; PNGs in ./images.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
CASES = [("middle", REPO / "data/place_middle_cam/episodes/evaluation_teleop2", "episode_001", {"A": 144, "B": 190}),
         ("large", REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", "episode_000", {"A": 85, "B": 123})]
ROI = {"rgb": (512, 320, 1280, 1024), "rgb_left_wrist": (272, 134, 464, 326), "rgb_right_wrist": (420, 220, 640, 512)}
CAMS = {"A": ["rgb_left_wrist", "rgb_right_wrist"], "B": ["rgb", "rgb_right_wrist"]}
OFFS = [-20, 2, 15]


def main():
    data = {}
    for obj, root, ep, _ in CASES:
        z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
        data[obj] = {k: z[k] for k in ROI}
    for hole in "AB":
        fig, ax = plt.subplots(4, 3, figsize=(13, 17))
        r = 0
        for obj, _, ep, onset in CASES:
            for k in CAMS[hole]:
                x0, y0, x1, y1 = ROI[k]
                for c, off in enumerate(OFFS):
                    i = min(max(onset[hole] + off, 0), len(data[obj][k]) - 1)
                    ax[r, c].imshow(data[obj][k][i][y0:y1, x0:x1]); ax[r, c].axis("off")
                    ax[r, c].set_title(f"{obj} {k} f{i} ({off:+d})", fontsize=9)
                r += 1
        fig.suptitle(f"hole {hole}: ROI crops around labeled insertion")
        fig.tight_layout(); fig.savefig(HERE / "images" / f"roi_hole{hole}.png", dpi=65); plt.close(fig)
        print("wrote", f"roi_hole{hole}.png", flush=True)


if __name__ == "__main__":
    main()
