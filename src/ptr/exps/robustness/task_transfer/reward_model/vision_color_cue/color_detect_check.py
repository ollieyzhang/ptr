#!/usr/bin/env python3
"""Can plain color detection find the hole paint? Hole A = blue patch in the left wrist camera, hole B = red patch in the head camera
(both objects). For every 3rd frame of the evaluation episodes: HSV threshold, largest connected blob, its area and centre.
Writes ./images/color_detect_<object>_<episode>.png (blob area over time against the hole label) and ./images/crops_<object>.png
(full-resolution crops centred on the blob, before / just after / later after the label turns 1) and prints detection rates.
Read-only. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
SETS = {"middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2",
        "large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"}
EPS = ["episode_000", "episode_001"]
# hole -> (camera key, hole column, color)
HOLES = {"A": ("rgb_left_wrist", 0, "blue"), "B": ("rgb", 1, "red")}
MIN_AREA = {"rgb_left_wrist": 150, "rgb": 20}   # pixels; smaller blobs are treated as noise (e.g. the blue LED)
STEP = 3


def mask(img_rgb, color):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if color == "blue":
        m = (h >= 100) & (h <= 130) & (s >= 110) & (v >= 40)
    else:
        m = ((h <= 8) | (h >= 172)) & (s >= 130) & (v >= 80)
    return m.astype(np.uint8)


def blob(img_rgb, color, min_area):
    m = mask(img_rgb, color)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0, None
    j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    a = int(stats[j, cv2.CC_STAT_AREA])
    return (a, tuple(cen[j])) if a >= min_area else (0, None)


def main():
    (HERE / "images").mkdir(exist_ok=True)
    for obj, root in SETS.items():
        crops = {}
        for ep in EPS:
            z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
            holes = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"]
            fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
            for r, (hole, (cam, col, color)) in enumerate(HOLES.items()):
                frames = z[cam]
                idx = list(range(0, len(frames), STEP))
                res = [blob(frames[i], color, MIN_AREA[cam]) for i in idx]
                area = np.array([a for a, _ in res])
                det = (area > 0).mean()
                print(f"{obj} {ep} hole {hole} ({color}, {cam}): detected {100 * det:.0f}% of frames, median area when found "
                      f"{np.median(area[area > 0]) if (area > 0).any() else 0:.0f} px", flush=True)
                ax[r].plot(idx, area, label=f"{color} blob area ({cam})")
                ax[r].plot(np.arange(len(holes)), holes[:, col] * max(area.max(), 1), "k--", alpha=.5, label=f"label hole {hole}")
                ax[r].set_ylabel("pixels"); ax[r].legend(fontsize=8)
                on = np.where(np.diff(holes[:, col].astype(int)) == 1)[0]
                if ep == EPS[1] and len(on):
                    t0 = int(on[0]) + 1
                    row = []
                    for off in (-20, 2, 15):
                        i = min(max(t0 + off, 0), len(frames) - 1)
                        a, c = blob(frames[i], color, MIN_AREA[cam])
                        half = 48 if cam == "rgb" else 80
                        if c is None:
                            c = (frames.shape[2] / 2, frames.shape[1] / 2)
                        cx, cy = int(c[0]), int(c[1])
                        x0, y0 = min(max(cx - half, 0), frames.shape[2] - 2 * half), min(max(cy - half, 0), frames.shape[1] - 2 * half)
                        row.append((frames[i][y0:y0 + 2 * half, x0:x0 + 2 * half], f"f{i} ({off:+d}) area {a}"))
                    crops[hole] = row
            ax[1].set_xlabel("frame")
            fig.suptitle(f"{obj} {ep}: color blob area vs hole label (top hole A blue / left wrist, bottom hole B red / head)")
            fig.tight_layout(); fig.savefig(HERE / "images" / f"color_detect_{obj}_{ep}.png", dpi=70); plt.close(fig)
        fig, ax = plt.subplots(2, 3, figsize=(10, 7))
        for r, hole in enumerate("AB"):
            for c, (im, t) in enumerate(crops.get(hole, [])):
                ax[r, c].imshow(im); ax[r, c].set_title(f"hole {hole} {t}", fontsize=8); ax[r, c].axis("off")
        fig.suptitle(f"{obj}: full-resolution crops centred on the detected blob (A left wrist, B head)")
        fig.tight_layout(); fig.savefig(HERE / "images" / f"crops_{obj}.png", dpi=75); plt.close(fig)


if __name__ == "__main__":
    main()
