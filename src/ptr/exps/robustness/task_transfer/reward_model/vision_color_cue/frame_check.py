#!/usr/bin/env python3
"""Look at the camera frames around the labeled insertion of each hole, for the middle and the large object.
Per object and hole: 3 cameras (rows) x 3 moments (columns: 20 frames before the label turns 1, 2 frames after, 15 frames after).
Read-only: writes PNGs to ./images. Usage (repo root, car_assembly env): python <this file>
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
CAMS = [("rgb", "head"), ("rgb_left_wrist", "left wrist"), ("rgb_right_wrist", "right wrist")]
OFFS = [-20, 2, 15]


def main():
    (HERE / "images").mkdir(exist_ok=True)
    for obj, root, ep, onset in CASES:
        z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
        imgs = {k: z[k] for k, _ in CAMS}
        for hole, t0 in onset.items():
            fig, ax = plt.subplots(3, 3, figsize=(15, 12))
            for r, (k, cname) in enumerate(CAMS):
                for c, off in enumerate(OFFS):
                    i = min(max(t0 + off, 0), len(imgs[k]) - 1)
                    im = imgs[k][i]
                    ax[r, c].imshow(im[::2, ::2] if k == "rgb" else im)
                    ax[r, c].set_title(f"{cname}, frame {i} ({off:+d} from label onset)", fontsize=9)
                    ax[r, c].axis("off")
            fig.suptitle(f"{obj} {ep}: hole {hole} labeled filled at frame {t0}")
            fig.tight_layout()
            fig.savefig(HERE / "images" / f"{obj}_hole{hole}.png", dpi=70)
            plt.close(fig)
            print("wrote", f"{obj}_hole{hole}.png", flush=True)


if __name__ == "__main__":
    main()
