#!/usr/bin/env python3
"""The deployed fused vision+F/T model (data/vision_color_cue/fused_frozen_attn/resnet18/middle) on the ORIGINAL training demos of place_middle_cam
(episodes/training: the base demos, before the gains / grasping-pose conditions of training_all_conditions). No training.
1. Scores every clip against its per-hole labels (P >= 0.85): accuracy, false-positive and false-negative frames per hole, and the success rule (min(A,B) held 5 steps).
2. Writes a prediction video of one clip next to its npz, same layout as prediction_video_new_demo.py plus the ground truth (thin white steps).
Writes results/new_demo_check/fusion_on_training.md. Usage (repo root): PYTHONPATH=. .venv/bin/python <this file> [--video_clip episode_000_seg00_clean_contact]"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))
from src.ptr.exps.robustness.task_transfer.reward_model.vision_color_cue.new_vs_old_check import FT_RUN, VISION_RUN, ft_scores, vision_scores  # noqa: E402
from src.ptr.rewards.place.classifier_common import load_per_hole_labels  # noqa: E402
from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import AttnFtResnetPredictor  # noqa: E402
from src.ptr.rewards.video_utils import open_video_writer  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="data/place_middle_cam/episodes/training/dataset"); ap.add_argument("--video_clip", default="episode_000_seg00_clean_contact")
args = ap.parse_args()
pred = AttnFtResnetPredictor(VISION_RUN, device="cuda" if torch.cuda.is_available() else "cpu"); ftp = FtHoleGruPredictor(FT_RUN)
clips = sorted(Path(args.dir).glob("*_clean_contact.npz"))
BOX = {"A": ([272, 134, 464, 326], "rgb_left_wrist"), "B": ([420, 220, 640, 512], "rgb_right_wrist")}
COL = {"A": (0, 200, 255), "B": (255, 120, 0)}
rows, allp, ally, res = [], [], [], {}
for c in clips:
    z = np.load(c, allow_pickle=True); P = vision_scores(pred, c, z); FT = ft_scores(ftp, c)
    Y, names = load_per_hole_labels(c); assert list(names) == ["A", "B"], names
    Y = Y > 0.5; res[c.stem] = (P, FT, Y)
    m = P.min(1); held = int(sum(m[max(i - 4, 0):i + 1].min() >= 0.85 and i >= 4 for i in range(len(m))))
    f = lambda j: (f"{100 * ((P[:, j] >= .85) == Y[:, j]).mean():.1f}% (FP {int(((P[:, j] >= .85) & ~Y[:, j]).sum())}, FN {int((~(P[:, j] >= .85) & Y[:, j]).sum())})")  # noqa: E731
    rows.append(f"| {c.stem[:18]} | {len(P)} | {int(Y[:, 0].sum())} / {int(Y[:, 1].sum())} | {f(0)} | {f(1)} | {held} |")
    allp.append(P); ally.append(Y)
P_all, Y_all = np.concatenate(allp), np.concatenate(ally)
tot = [f"{100 * ((P_all[:, j] >= .85) == Y_all[:, j]).mean():.1f}% (FP {int(((P_all[:, j] >= .85) & ~Y_all[:, j]).sum())}, FN {int((~(P_all[:, j] >= .85) & Y_all[:, j]).sum())}; always-'no' {100 * (1 - Y_all[:, j].mean()):.1f}%)" for j in (0, 1)]
md = ["# Deployed fused model on the original training demos (episodes/training, no gains / pose conditions)\n",
      "These clips are in the model's training data (it was trained on training_all_conditions, which contains them), so this is a fit check, not a test.\n",
      "| clip | frames | labelled filled A / B | hole A acc | hole B acc | success-held frames |", "|---|---|---|---|---|---|", *rows,
      f"| ALL | {len(P_all)} | {int(Y_all[:, 0].sum())} / {int(Y_all[:, 1].sum())} | {tot[0]} | {tot[1]} | |"]
out = HERE / "results/new_demo_check/fusion_on_training.md"; out.write_text("\n".join(md) + "\n"); print("\n".join(md))

# video of one clip
c = Path(args.dir) / f"{args.video_clip}.npz"; z = np.load(c, allow_pickle=True); P, FT, Y = res[c.stem]; T = len(P); m = P.min(1)
held = np.array([m[max(i - 4, 0):i + 1].min() >= 0.85 and i >= 4 for i in range(T)])
PW, PH, L, R = 1280, 230, 60, 10


def txt(img, s, org, col=(255, 255, 255), sc=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2, cv2.LINE_AA)


def xy(i, v): return L + round(i * (PW - L - R) / max(T - 1, 1)), 10 + round((1 - float(np.clip(v, 0, 1))) * (PH - 30))


def panel(t):
    img = np.full((PH, PW, 3), 25, np.uint8)
    for x in range(L, PW - R, 8): cv2.line(img, (x, xy(0, .85)[1]), (x + 4, xy(0, .85)[1]), (120, 120, 120), 1)
    for j, h in enumerate("AB"):
        cv2.polylines(img, [np.array([xy(i, Y[i, j] * .96) for i in range(T)], np.int32)], False, (235, 235, 235), 1, cv2.LINE_AA)       # ground truth (white steps)
        cv2.polylines(img, [np.array([xy(i, P[i, j]) for i in range(T)], np.int32)], False, COL[h], 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array([xy(i, m[i]) for i in range(T)], np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, (xy(t, 0)[0], 0), (xy(t, 0)[0], PH - 1), (255, 255, 255), 1)
    txt(img, "A", (PW - 330, 22), COL["A"], .5); txt(img, "B", (PW - 300, 22), COL["B"], .5); txt(img, "white steps = ground truth (A and B)", (PW - 270, 22), (190, 190, 190), .4)
    return img


outv = c.with_name(c.stem + "_fused_model_pred.mp4"); writer = None
for t in range(T):
    tiles = []
    for j, h in enumerate("AB"):
        roi, cam = BOX[h]; f = cv2.cvtColor(np.ascontiguousarray(z[cam][t]), cv2.COLOR_RGB2BGR)
        cv2.rectangle(f, tuple(roi[:2]), tuple(roi[2:]), COL[h], 3)
        txt(f, f"hole {h}   P({h})={P[t, j]:.2f}   GT {'FILLED' if Y[t, j] else 'no'}", (8, 28), COL[h]); tiles.append(f)
    canvas = np.vstack([np.full((44, PW, 3), 30, np.uint8), np.hstack(tiles), panel(t)])
    txt(canvas, f"{c.stem[:11]}  frame {t}/{T - 1}   deployed fused vision+F/T model   min(A,B)={m[t]:.2f}   {'SUCCESS HELD' if held[t] else ''}", (8, 30), (0, 220, 0) if held[t] else (255, 255, 255), .7)
    canvas = cv2.copyMakeBorder(canvas, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(0, 200, 0) if held[t] else (60, 60, 60))
    if writer is None: writer = open_video_writer(outv, 5.0, (canvas.shape[1], canvas.shape[0]))
    writer.write(canvas)
writer.release(); print("wrote", outv)
