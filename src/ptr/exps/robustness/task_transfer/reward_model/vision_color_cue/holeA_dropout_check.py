#!/usr/bin/env python3
"""Why does the vision reward of hole A fire late and drop out on the new demo? No training.
Rows: (1) P(A): vision+F/T model, F/T-only model, vision model with a NEUTRAL F/T input (z-scored F/T = 0, so only the camera speaks);
      (2) TCP height and |wrench| (did the robot back off / push?); (3) hole-A crops at chosen frames (fire, dropout, re-fire).
Also counts dropouts (P(A) falls below 0.5 after it was >= 0.85) in the new clip and the old clips.
Writes results/new_demo_check/holeA_dropout.png and .md. Usage (repo root): PYTHONPATH=. .venv/bin/python <this file>"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))
from src.ptr.exps.robustness.task_transfer.reward_model.vision_color_cue.new_vs_old_check import FT_RUN, NEW, VISION_RUN, ft_scores  # noqa: E402
from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor  # noqa: E402
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import AttnFtResnetPredictor, crop_resize  # noqa: E402

pred = AttnFtResnetPredictor(VISION_RUN, device="cuda" if torch.cuda.is_available() else "cpu")
ftp = FtHoleGruPredictor(FT_RUN)
spec = pred.holes["A"]


@torch.no_grad()
def traces(path):
    z = np.load(path, allow_pickle=True)
    ep = load_twist_wrench_episode(Path(path), wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
    x = torch.from_numpy(pred.scaler.transform(ep["features"]).astype(np.float32)).to(pred.device)
    c = [crop_resize(f, spec["roi"], spec["input_hw"]) for f in z["rgb_left_wrist"]]
    tok = torch.cat([pred._tokens(c[i:i + 64]) for i in range(0, len(c), 64)])
    both = torch.sigmoid(pred.models["A"](x, tok)[0]).cpu().numpy()
    neutral = torch.sigmoid(pred.models["A"](torch.zeros_like(x), tok)[0]).cpu().numpy()
    return z, np.stack(c), both, neutral, ft_scores(ftp, Path(path))[:, 0]


def dropouts(p, hi=0.85, lo=0.5):
    n, up = 0, False
    for v in p:
        if v >= hi: up = True
        elif v < lo and up: n += 1; up = False
    return n


z, crops, both, neutral, ft = traces(NEW)
T = len(both)
md = ["# Hole A: delay and dropouts on the new demo\n", "| clip | first P>=0.85 (vision+F/T) | first P>=0.85 (F/T only) | dropouts vision+F/T | dropouts F/T only | dropouts vision, neutral F/T |", "|---|---|---|---|---|---|"]


def first(p): i = np.flatnonzero(p >= 0.85); return f"{i[0] / len(p):.2f}" if len(i) else "never"


md.append(f"| NEW | {first(both)} | {first(ft)} | {dropouts(both)} | {dropouts(ft)} | {dropouts(neutral)} |")
for p in sorted(Path("data/place_middle_cam/episodes/evaluation_teleop2/dataset").glob("*_clean_contact.npz")):
    if np.load(p)["success"].mean() < 0.1: continue
    _, _, b, nu, f = traces(p); md.append(f"| {p.name[:18]} (old, unseen) | {first(b)} | {first(f)} | {dropouts(b)} | {dropouts(f)} | {dropouts(nu)} |")

pose, w = z["chassis_T_tcp"], np.linalg.norm(z["wrench_at_TCP"][:, -1, :3], axis=1)
fire = int(np.flatnonzero(both >= 0.85)[0]); dip = fire + int(np.argmin(both[fire:fire + 40])); refire = dip + int(np.flatnonzero(both[dip:] >= 0.85)[0])
sel = [("before fire", max(fire - 20, 0)), ("first fire", fire), ("dropout", dip), ("re-fire", refire), ("late", min(refire + 40, T - 1)), ("end", T - 1)]
md.append(f"\nSelected frames: {sel}\n")
(HERE / "results/new_demo_check/holeA_dropout.md").write_text("\n".join(md) + "\n"); print("\n".join(md))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig = plt.figure(figsize=(16, 9)); gs = fig.add_gridspec(3, 6, height_ratios=[2, 1.2, 1.6])
a = fig.add_subplot(gs[0, :]); x = np.arange(T)
a.plot(x, both, "r", lw=2.5, label="vision + F/T (the model)"); a.plot(x, ft, "tab:blue", lw=1.5, label="F/T-only model"); a.plot(x, neutral, "tab:orange", ls="--", lw=1.5, label="vision model, F/T input neutral (camera only)")
a.axhline(0.85, color="k", ls=":", lw=.8); a.set_ylabel("P(A)"); a.legend(loc="upper left", fontsize=9); a.set_title("Hole A on the new demo", fontweight="bold")
for n, t in sel: a.axvline(t, color="grey", lw=.6)
b = fig.add_subplot(gs[1, :], sharex=a); b.plot(x, pose[:, 2], "k", label="TCP z [m]"); b.set_ylabel("TCP z [m]"); b2 = b.twinx(); b2.plot(x, w, "tab:green", lw=1, label="|force| (last sample)"); b2.set_ylabel("|F| [N]"); b.set_xlabel("frame")
for i, (n, t) in enumerate(sel):
    c = fig.add_subplot(gs[2, i]); c.imshow(crops[t]); c.axis("off"); c.set_title(f"{n} (frame {t})\nvision+F/T {both[t]:.2f}  F/T {ft[t]:.2f}  cam-only {neutral[t]:.2f}", fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "results/new_demo_check/holeA_dropout.png", dpi=105); print("done")
