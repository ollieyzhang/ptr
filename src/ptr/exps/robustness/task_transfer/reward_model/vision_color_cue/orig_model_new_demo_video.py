#!/usr/bin/env python3
"""The ORIGINAL reward model, trained only on the 8 base demos of episodes/training (before the robustness evaluation: no gains / grasping-pose / OrnWrench2 demos), on the new demo.
Model: data/place_middle_cam/runs_training_nopose/vision_ft_gru_w1_nopose_20261102_132038 (Vision + F/T GRU, ResNet18 global features, no pose, 3 cameras: head, left wrist, right wrist; per-hole A/B).
Writes a prediction video next to the new clip npz (same layout as before; thick = this model, dotted = F/T-only) and results/new_demo_check/orig_model_new_demo.md.
Note: the predictor caches its per-camera features as .feat_*.npy next to the clip (the repo convention). No training.
Usage (repo root): PYTHONPATH=. .venv/bin/python <this file>"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))
from src.ptr.exps.robustness.task_transfer.reward_model.vision_color_cue.new_vs_old_check import FT_RUN, NEW, ft_scores  # noqa: E402
from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor  # noqa: E402
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor  # noqa: E402
from src.ptr.rewards.video_utils import open_video_writer  # noqa: E402

import argparse  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="data/place_middle_cam/runs_training_nopose/vision_ft_gru_w1_nopose_20261102_132038")
ap.add_argument("--label", default="original, trained on `training` (no pose)")
ap.add_argument("--suffix", default="original_model")
args = ap.parse_args()
RUN, LABEL, SUFFIX = args.run, args.label, args.suffix
pred = VisionFtGruPredictor(RUN, device="cuda" if torch.cuda.is_available() else "cpu")
P = pred.score_episode(Path(NEW)); FT = ft_scores(FtHoleGruPredictor(FT_RUN), Path(NEW)); T = len(P); m = P.min(1)
held = np.array([m[max(i - 4, 0):i + 1].min() >= 0.85 and i >= 4 for i in range(T)])
first = lambda v: (f"{np.flatnonzero(v >= .85)[0] / len(v):.2f}" if (v >= .85).any() else "never")  # noqa: E731
md = ["# Original reward model (trained on the 8 base demos of episodes/training only) on the new demo\n", f"Model: `{RUN}` (Vision + F/T, 3 cameras; relative pose as the run was trained).\n",
      "| model | max P (A / B) | first P>=0.85 (A / B) | frames min(A,B)>=0.85 | success-held frames |", "|---|---|---|---|---|",
      f"| {LABEL} | {P[:, 0].max():.2f} / {P[:, 1].max():.2f} | {first(P[:, 0])} / {first(P[:, 1])} | {int((m >= .85).sum())} | {int(held.sum())} |"]
fm = FT.min(1); fh = sum(fm[max(i - 4, 0):i + 1].min() >= 0.85 and i >= 4 for i in range(T))
md.append(f"| F/T-only (reference) | {FT[:, 0].max():.2f} / {FT[:, 1].max():.2f} | {first(FT[:, 0])} / {first(FT[:, 1])} | {int((fm >= .85).sum())} | {int(fh)} |")
(HERE / "results/new_demo_check" / ("orig_model_new_demo.md" if SUFFIX == "original_model" else f"{SUFFIX}_new_demo.md")).write_text("\n".join(md) + "\n"); print("\n".join(md))

z = np.load(NEW, allow_pickle=True)
CAMS = [("rgb", "head", None), ("rgb_left_wrist", "left wrist", "A"), ("rgb_right_wrist", "right wrist", "B")]
COL = {"A": (0, 200, 255), "B": (255, 120, 0)}; PW, PH, L, R, TH = 1440, 230, 60, 10, 360


def txt(img, s, org, col=(255, 255, 255), sc=0.55):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2, cv2.LINE_AA)


def xy(i, v): return L + round(i * (PW - L - R) / max(T - 1, 1)), 10 + round((1 - float(np.clip(v, 0, 1))) * (PH - 30))


def panel(t):
    img = np.full((PH, PW, 3), 25, np.uint8)
    for x in range(L, PW - R, 8): cv2.line(img, (x, xy(0, .85)[1]), (x + 4, xy(0, .85)[1]), (120, 120, 120), 1)
    for j, h in enumerate("AB"):
        for i in range(0, T - 1, 2): cv2.line(img, xy(i, FT[i, j]), xy(i + 1, FT[i + 1, j]), tuple(int(c * .55) for c in COL[h]), 1)
        cv2.polylines(img, [np.array([xy(i, P[i, j]) for i in range(T)], np.int32)], False, COL[h], 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array([xy(i, m[i]) for i in range(T)], np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, (xy(t, 0)[0], 0), (xy(t, 0)[0], PH - 1), (255, 255, 255), 1)
    txt(img, "A", (PW - 330, 22), COL["A"]); txt(img, "B", (PW - 300, 22), COL["B"]); txt(img, "(dim dotted = F/T-only)", (PW - 270, 22), (150, 150, 150), .4)
    return img


out = Path(NEW).with_name(Path(NEW).stem + f"_{SUFFIX}_pred.mp4"); writer = None
for t in range(T):
    tiles = []
    for cam, name, h in CAMS:
        f = cv2.cvtColor(np.ascontiguousarray(z[cam][t]), cv2.COLOR_RGB2BGR); x0, y0, x1, y1 = pred.rois[cam]
        cv2.rectangle(f, (x0, y0), (x1, y1), COL[h] if h else (0, 220, 0), 4)
        f = cv2.resize(f, (round(f.shape[1] * TH / f.shape[0]), TH)); tiles.append((f, name, h))
    W = sum(f.shape[1] for f, _, _ in tiles); sc = PW / W
    row = np.hstack([cv2.resize(f, (round(f.shape[1] * sc), round(TH * sc))) for f, _, _ in tiles]); row = cv2.resize(row, (PW, row.shape[0]))
    x = 0
    for f, name, h in tiles:
        w = round(f.shape[1] * sc); txt(row, f"{name}" + (f"  (hole {h}) P={P[t, 'AB'.index(h)]:.2f}" if h else ""), (x + 8, 24), COL[h] if h else (0, 220, 0)); x += w
    canvas = np.vstack([np.full((44, PW, 3), 30, np.uint8), row, panel(t)])
    txt(canvas, f"new demo, frame {t}/{T - 1}   {LABEL}   min(A,B)={m[t]:.2f}   {'SUCCESS HELD' if held[t] else ''}", (8, 30), (0, 220, 0) if held[t] else (255, 255, 255), .7)
    canvas = cv2.copyMakeBorder(canvas, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(0, 200, 0) if held[t] else (60, 60, 60))
    if writer is None: writer = open_video_writer(out, 5.0, (canvas.shape[1], canvas.shape[0]))
    writer.write(canvas)
writer.release(); print("wrote", out)
