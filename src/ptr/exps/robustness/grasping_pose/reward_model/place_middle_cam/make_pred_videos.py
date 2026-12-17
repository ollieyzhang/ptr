#!/usr/bin/env python3
"""
One video per demo episode of each grasping-pose shift of place_middle_cam, in the layout of
clip_episode_video.py's ground-truth 'any' videos: left wrist | head | right wrist cameras on top; underneath one
time-series panel for hole A, hole B and the whole task (mean of the holes). Each panel shows the GROUND TRUTH (step
line, grey / orange / green as in clip_episode_video.py) AND the PREDICTION of the Vision + F/T reward model without
the relative pose (cyan line, per-hole outputs; whole task = mean of the two), with the 0.85 threshold dashed and a
cursor at the current frame. The banner shows GT and P for each panel; P >= 0.85 is written in green when it agrees
with the ground truth and in red when it does not.

Frames: the contact clip of the episode (dataset/*_clean_contact.npz) +-15 raw frames, as in the fig2 figures. The
predictions are the cached scores of score_grasp_pose_models.py (comparison_nopose/scores/<setup>/), so run that first.

Writes <setup>/demos/videos/<episode>_<seg>_vision_ft_nopose.mp4 (5 fps, H.264 when ffmpeg is there).

Usage (repo root):
    PYTHONPATH=. .venv/bin/python src/ptr/exps/robustness/grasping_pose/reward_model/place_middle_cam/make_pred_videos.py
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.clip_episode_video import (  # noqa: E402
    PANELS, PANEL_H, PLOT_H, PLOT_LEFT, PLOT_RIGHT, WHITE_BGR, _gt_colour, _series_panel, _tile_row)
from src.ptr.rewards.video_utils import open_video_writer  # noqa: E402

THRESHOLD = 0.85
SETUPS = ["x_shift", "y_shift", "z_orn_shift5", "z_orn_shift12"]
MODEL_RUN = "vision_ft_gru_w1_nopose_20261102_132038"
PRED_BGR = (255, 200, 0)      # cyan-ish: model prediction
GREEN_BGR, RED_BGR = (0, 200, 0), (0, 0, 220)
FPS = 5.0
PAD = 15


def panel(width: int, title: str, gt: np.ndarray, pred: np.ndarray, i_now: int, whole: bool) -> np.ndarray:
    """Ground-truth panel of clip_episode_video plus the prediction curve and the threshold line."""
    img = _series_panel(width, title, gt, i_now, whole)
    top, bottom, n = 8, 8, len(gt)

    def xy(i, v):
        return (PLOT_LEFT + round(i * (width - PLOT_LEFT - PLOT_RIGHT) / max(n - 1, 1)),
                top + round((1 - float(np.clip(v, 0, 1))) * (PLOT_H - top - bottom)))

    y_thr = xy(0, THRESHOLD)[1]
    for x in range(PLOT_LEFT, width - PLOT_RIGHT, 8):
        cv2.line(img, (x, y_thr), (x + 4, y_thr), (120, 120, 120), 1)
    pts = np.array([xy(i, pred[i]) for i in range(n)], dtype=np.int32)
    cv2.polylines(img, [pts], False, PRED_BGR, 2, cv2.LINE_AA)
    cv2.line(img, (xy(i_now, 0)[0], 0), (xy(i_now, 0)[0], PLOT_H - 1), WHITE_BGR, 1)
    ok = (pred[i_now] >= THRESHOLD) == (gt[i_now] >= 1)
    cv2.putText(img, f"P={pred[i_now]:.2f}", (8, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                GREEN_BGR if ok else RED_BGR, 1, cv2.LINE_AA)
    return img


def render(data, t, start, end, series, cameras) -> np.ndarray:
    row = _tile_row(data, t, cameras)
    i_now = t - start
    border = _gt_colour(series[-1][1][i_now], True)
    bw, banner_h = 10, 32 + 24 * len(series)
    panels = np.vstack([panel(row.shape[1], title, g, p, i_now, k == len(series) - 1)
                        for k, (title, g, p) in enumerate(series)])
    canvas = np.full((banner_h + row.shape[0] + panels.shape[0] + 2 * bw, row.shape[1] + 2 * bw, 3),
                     border, dtype=np.uint8)
    canvas[:banner_h, :] = (30, 30, 30)
    canvas[banner_h:banner_h + row.shape[0], bw:bw + row.shape[1]] = row
    canvas[banner_h + row.shape[0]:banner_h + row.shape[0] + panels.shape[0], bw:bw + row.shape[1]] = panels
    cv2.putText(canvas, f"frame {t}   [Vision + F/T reward model, no relative pose]", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for i, (title, g, p) in enumerate(series):
        ok = (p[i_now] >= THRESHOLD) == (g[i_now] >= 1)
        cv2.putText(canvas, f"{title}: GT={g[i_now]:.2f}  P={p[i_now]:.2f} "
                    f"({'predicted inserted' if p[i_now] >= THRESHOLD else 'predicted not inserted'})",
                    (12, 48 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, GREEN_BGR if ok else RED_BGR, 2, cv2.LINE_AA)
    return canvas


def main() -> int:
    for setup in SETUPS:
        root = HERE / setup / "demos"
        out_dir = root / "videos"
        out_dir.mkdir(parents=True, exist_ok=True)
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            episode, seg = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name).groups()
            raw_path = root / "raw" / f"{episode}.npz"
            npz = np.load(raw_path, allow_pickle=True)
            raw_ts = npz["timestamp"].reshape(-1)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            idx = [index_of_ts[int(t)] for t in clip_ts]
            start, end = max(0, min(idx) - PAD), min(len(raw_ts) - 1, max(idx) + PAD)
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)
            f = HERE / "comparison_nopose" / "scores" / setup / f"{MODEL_RUN}_{episode}.npz"
            if not f.exists():
                raise SystemExit(f"{f} missing: run score_grasp_pose_models.py first")
            pred = np.load(f)["score"].astype(np.float32)        # (T, 2)
            sl = slice(start, end + 1)
            series = [("hole A", gt[sl, 0], pred[sl, 0]), ("hole B", gt[sl, 1], pred[sl, 1]),
                      ("whole task (mean)", gt[sl].mean(axis=1), pred[sl].mean(axis=1))]
            data = {k: npz[k] for k, _ in PANELS}   # each camera array is read once
            out = out_dir / f"{episode}_{seg}_vision_ft_nopose.mp4"
            writer = None
            for t in range(start, end + 1):
                frame = render(data, t, start, end, series, PANELS)
                if writer is None:
                    writer = open_video_writer(out, FPS, (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            writer.release() if hasattr(writer, "release") else writer.close()
            print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
