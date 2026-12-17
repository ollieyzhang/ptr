#!/usr/bin/env python3
"""
Video of the crop boxes the vision success classifier reads, to check by eye whether the holes are still inside them
(e.g. after the jig table moved).

Top row: the full left-wrist and right-wrist frames with the box of hole A / hole B drawn on them.
Bottom row: the crops exactly as the model gets them (cropped, then resized to the model input size).
The boxes and sizes are read from the reward model's config.json, so they are the boxes the live classifier uses.

Reads one episode npz (only the two wrist cameras are loaded). Writes an mp4 into results/crop_box_videos/.
No model is run and no data is changed.

Usage (repo root):
    PYTHONPATH=. .venv/bin/python src/ptr/exps/robustness/task_transfer/reward_model/vision_color_cue/crop_box_video.py \
        --episode data/place_middle_cam/episodes/2026-11-18/raw/episode_000.npz
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))

from src.ptr.rewards.place.vision_ft_attn_resnet import crop_resize  # noqa: E402
from src.ptr.rewards.video_utils import open_video_writer  # noqa: E402

COLORS = {"A": (0, 200, 255), "B": (255, 120, 0)}      # BGR: A orange-yellow, B blue
DEFAULT_MODEL = "data/vision_color_cue/fused_frozen_attn/resnet18/middle"


def label(img, text, org, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True, help="episode npz (raw/ or dataset/) with rgb_left_wrist, rgb_right_wrist")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="reward model folder; its config.json gives the boxes")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    holes = json.loads((Path(args.model) / "config.json").read_text())["holes"]
    z = np.load(args.episode)
    cams = sorted({h["camera"] for h in holes.values()})
    frames = {c: z[c] for c in cams}
    n = len(next(iter(frames.values())))
    print(f"{args.episode}: {n} frames, cameras {cams}")
    for h, s in holes.items():
        print(f"  hole {h}: {s['camera']} box {s['roi']} -> input {s['input_hw']}")

    out = Path(args.out) if args.out else HERE / "results/crop_box_videos" / f"{Path(args.episode).parent.parent.name}_{Path(args.episode).stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    for t in range(0, n, args.stride):
        tiles = []
        for h, s in holes.items():                     # one column per hole: full frame + crop
            full = cv2.cvtColor(np.ascontiguousarray(frames[s["camera"]][t]), cv2.COLOR_RGB2BGR)
            crop = cv2.cvtColor(crop_resize(frames[s["camera"]][t], s["roi"], s["input_hw"]), cv2.COLOR_RGB2BGR)
            x0, y0, x1, y1 = [int(v) for v in s["roi"]]
            cv2.rectangle(full, (x0, y0), (x1, y1), COLORS[h], 3)
            label(full, f"hole {h}: {s['camera']}  box {x0},{y0},{x1},{y1}", (8, 28), COLORS[h])
            label(crop, f"model input {h}", (6, 22), COLORS[h], 0.55)
            tiles.append((full, crop))
        W = sum(f.shape[1] for f, _ in tiles)
        bottom_h = max(c.shape[0] for _, c in tiles)
        canvas = np.full((tiles[0][0].shape[0] + bottom_h + 36, W, 3), 30, np.uint8)
        x = 0
        for full, crop in tiles:
            canvas[36:36 + full.shape[0], x:x + full.shape[1]] = full
            canvas[36 + full.shape[0]:36 + full.shape[0] + crop.shape[0], x:x + crop.shape[1]] = crop
            x += full.shape[1]
        label(canvas, f"frame {t}/{n - 1}   crop boxes of the vision success classifier", (8, 26))
        if writer is None:
            writer = open_video_writer(out, args.fps, (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        if t == n // 2:
            cv2.imwrite(str(out.with_suffix(".mid.png")), canvas)
    writer.release()
    print("wrote", out)


if __name__ == "__main__":
    main()
