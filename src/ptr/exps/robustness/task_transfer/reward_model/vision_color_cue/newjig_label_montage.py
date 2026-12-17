#!/usr/bin/env python3
"""Look at the labels of the new place_middle_cam episodes: for each episode, the hole-A crop (left wrist) and hole-B crop (right wrist) a few frames
before and after the labelled onset, so a human can see whether 'filled' starts when the peg really goes in. Crop boxes = the reward model's boxes.
Also rows for 'odd' episodes (filled from frame 0): frames 0 / middle / end. No model, no data change. Writes results/new_demo_check/label_montage_<n>.png.
Usage (repo root, car_assembly env): PYTHONPATH=. python <this file> --eps 3 5 6 ...
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
NEW = HERE.parents[6] / "data/place_middle_cam/episodes/2026-11-18/raw"
BOX = {"A": ("rgb_left_wrist", (272, 134, 464, 326)), "B": ("rgb_right_wrist", (420, 220, 640, 512))}


def crop(fr, box, h=200):
    x0, y0, x1, y1 = box
    c = cv2.cvtColor(np.ascontiguousarray(fr[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR)
    return cv2.resize(c, (int(c.shape[1] * h / c.shape[0]), h))


def tag(img, text):
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def row(ep, picks):
    z = np.load(NEW / f"{ep}.npz", allow_pickle=True); h = np.load(NEW / f"holes_{ep}.npz")["hole_filled"]
    cams = {c: z[c] for c in ("rgb_left_wrist", "rgb_right_wrist")}
    tiles = []
    for hole, t in picks:
        t = int(np.clip(t, 0, len(h) - 1)); cam, box = BOX[hole]
        tiles.append(tag(crop(cams[cam][t], box), f"{ep[-3:]} {hole} t={t} label={int(h[t, 0 if hole == 'A' else 1])}"))
    return tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", nargs="+", type=int, required=True)
    ap.add_argument("--odd", action="store_true", help="frames 0 / middle / end instead of onset-based")
    ap.add_argument("--name", default="1")
    a = ap.parse_args()
    rows = []
    for e in a.eps:
        ep = f"episode_{e:03d}"; h = np.load(NEW / f"holes_{ep}.npz")["hole_filled"]; n = len(h)
        if a.odd:
            picks = [("A", 0), ("B", 0), ("A", n // 2), ("B", n // 2), ("A", n - 1), ("B", n - 1)]
        else:
            fa, fb = np.flatnonzero(h[:, 0]), np.flatnonzero(h[:, 1])
            if not len(fa) or not len(fb):
                continue
            picks = [("A", fa[0] - 6), ("A", fa[0]), ("A", fa[0] + 6), ("B", fb[0] - 6), ("B", fb[0]), ("B", fb[0] + 6)]
        rows.append(np.hstack(row(ep, picks)))
        print("done", ep, flush=True)
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0))) for r in rows]
    out = HERE / "results/new_demo_check" / f"label_montage_{a.name}.png"; out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows)); print("wrote", out)


if __name__ == "__main__":
    main()
