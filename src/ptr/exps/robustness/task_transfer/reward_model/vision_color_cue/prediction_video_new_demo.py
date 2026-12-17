#!/usr/bin/env python3
"""Prediction video of the Vision+F/T model WITHOUT attention (mean+max pooling, trained on training_all_conditions) on the new demo clip.
Top: left-wrist and right-wrist frames with the crop boxes of hole A / B and the current P. Bottom: P(A), P(B), min(A,B) over time (thick = this model,
dashed = F/T-only model for reference), threshold 0.85, cursor. Green border = min(A,B) >= 0.85 for 5 steps (the live success rule). 5 fps.
Writes the mp4 next to the clip npz. Reuses the scoring of no_attention_new_demo.py (imported, it re-runs that script once)."""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6])); sys.path.insert(0, str(HERE))
from no_attention_new_demo import BOX, NEW, S  # noqa: E402
from src.ptr.rewards.video_utils import open_video_writer  # noqa: E402

FAM = "vft_no_attention"
P, FT = S["NEW"][FAM], S["NEW"]["ft"]
z = np.load(NEW, allow_pickle=True)
T = len(P); m = P.min(1)
held = np.array([m[max(i - 4, 0):i + 1].min() >= 0.85 and i >= 4 for i in range(T)])
COL = {"A": (0, 200, 255), "B": (255, 120, 0), "min": (255, 255, 255)}
PW, PH, L, R = 1280, 230, 60, 10


def txt(img, s, org, col=(255, 255, 255), sc=0.6):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, sc, col, 2, cv2.LINE_AA)


def xy(i, v): return L + round(i * (PW - L - R) / max(T - 1, 1)), 10 + round((1 - float(np.clip(v, 0, 1))) * (PH - 30))


def panel(t):
    img = np.full((PH, PW, 3), 25, np.uint8)
    for x in range(L, PW - R, 8): cv2.line(img, (x, xy(0, .85)[1]), (x + 4, xy(0, .85)[1]), (120, 120, 120), 1)
    for name, series, col, th in (("A", P[:, 0], COL["A"], 2), ("B", P[:, 1], COL["B"], 2), ("min", m, COL["min"], 1)):
        cv2.polylines(img, [np.array([xy(i, series[i]) for i in range(T)], np.int32)], False, col, th, cv2.LINE_AA)
    for series, col in ((FT[:, 0], COL["A"]), (FT[:, 1], COL["B"])):                     # F/T-only reference, thin dotted
        for i in range(0, T - 1, 2): cv2.line(img, xy(i, series[i]), xy(i + 1, series[i + 1]), tuple(int(c * .55) for c in col), 1)
    cv2.line(img, (xy(t, 0)[0], 0), (xy(t, 0)[0], PH - 1), (255, 255, 255), 1)
    txt(img, "P", (8, 24), sc=.5); txt(img, "A", (PW - 300, 22), COL["A"], .5); txt(img, "B", (PW - 270, 22), COL["B"], .5); txt(img, "min", (PW - 240, 22), sc=.5); txt(img, "(dim dotted = F/T-only)", (PW - 190, 22), (150, 150, 150), .4)
    return img


out = Path(NEW).with_name(Path(NEW).stem + "_vision_ft_no_attention_pred.mp4"); writer = None
for t in range(T):
    tiles = []
    for j, h in enumerate("AB"):
        roi, _, cam = BOX[h]; f = cv2.cvtColor(np.ascontiguousarray(z[cam][t]), cv2.COLOR_RGB2BGR)
        cv2.rectangle(f, tuple(roi[:2]), tuple(roi[2:]), COL[h], 3)
        txt(f, f"hole {h} ({cam})   P({h})={P[t, j]:.2f}   F/T-only {FT[t, j]:.2f}", (8, 28), COL[h]); tiles.append(f)
    border = (0, 200, 0) if held[t] else (60, 60, 60)
    canvas = np.vstack([np.full((44, PW, 3), 30, np.uint8), np.hstack(tiles), panel(t)])
    txt(canvas, f"new demo, frame {t}/{T - 1}   Vision+F/T model, NO attention   min(A,B)={m[t]:.2f}   {'SUCCESS HELD' if held[t] else ''}", (8, 30), (0, 220, 0) if held[t] else (255, 255, 255), .7)
    canvas = cv2.copyMakeBorder(canvas, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=border)
    if writer is None: writer = open_video_writer(out, 5.0, (canvas.shape[1], canvas.shape[0]))
    writer.write(canvas)
writer.release(); print("wrote", out, f"({T} frames)")
