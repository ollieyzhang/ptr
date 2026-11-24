#!/usr/bin/env python3
"""Pooled (large + middle) F/T per-hole model vs the single-object all-conditions models, scored on both evaluation sets.

Models (F/T only, no relative pose, per hole, base + gains + grasping pose demos):
    middle only (31 eps)  data/place_middle_cam/runs_ft_all_conditions/ft_hole
    large only (34 eps)   data/place_large_cam/runs_ft_all_conditions/ft_hole
    pooled (65 eps)       data/pooled_large_middle_ft/runs/ft_hole   (the 31 middle + 34 large episodes)
Test sets (whole raw episodes, per hole at P >= 0.85 against raw/holes_<episode>.npz, same metrics as ../../place_middle_cam/eval_on_large_cam.py):
    large  : data/place_large_cam/episodes/evaluation_teleop_training2, episodes 000, 001   
    middle : data/place_middle_cam/episodes/evaluation_teleop2, episodes 000, 001           
Whole task = both holes labeled filled, compared with the mean of the two outputs. Cell: accuracy, FP frames, FN frames,
onset lag in frames (5 Hz; * = some onsets missed, never = no onset).
Usage (repo root, car_assembly env): python <this file>
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ["PTR_EVAL_SET"] = "markers"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO / "src/ptr/exps/robustness/color_markers/reward_model/place_large_cam"))
sys.path.insert(0, str(REPO))
import score_nopose as sn
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD

L, M = REPO / "data/place_large_cam", REPO / "data/place_middle_cam"
RUNS = {"middle only (31 eps)": sorted((M / "runs_ft_all_conditions/ft_hole").glob("stateful_gru_wrench_enc_*"))[-1],
        "large only (34 eps)": sorted((L / "runs_ft_all_conditions/ft_hole").glob("stateful_gru_wrench_enc_*"))[-1],
        "pooled (65 eps)": sorted((REPO / "data/pooled_large_middle_ft/runs/ft_hole").glob("stateful_gru_wrench_enc_*"))[-1]}
SETS = {"large evaluation": L / "episodes/evaluation_teleop_training2",
        "middle evaluation": M / "episodes/evaluation_teleop2"}
EPS = ["episode_000", "episode_001"]


def check(r):
    c = json.loads((r / "config.json").read_text())
    assert c["data"]["features"]["use_pose"] is False and c["data"].get("per_hole_labels"), f"{r}: pose or not per-hole"


def onsets(y, pos):
    lag, miss = [], 0
    for i in range(1, len(y)):
        if y[i] and not y[i - 1]:
            w = np.where(pos[i:])[0]
            lag.append(int(w[0])) if len(w) else None
            miss += len(w) == 0
    return lag, miss


def new():
    return dict(n=0, ok=0, fp=0, fn=0, lag=[], miss=0)


def main():
    for r in RUNS.values():
        check(r)
    acc, per = {}, {}
    for sname, root in SETS.items():
        for ep in EPS:
            raw = root / "raw" / f"{ep}.npz"
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32) >= 1
            for k, run in RUNS.items():
                p = sn.ft_hole(raw, run, False)
                for c, (yy, pp) in {"whole": (y.all(axis=1), p.mean(axis=1)), "A": (y[:, 0], p[:, 0]), "B": (y[:, 1], p[:, 1])}.items():
                    pos = pp >= THRESHOLD
                    for s in (acc.setdefault((sname, k, c), new()), per.setdefault((sname, ep, k, c), new())):
                        s["n"] += len(yy); s["ok"] += int((yy == pos).sum())
                        s["fp"] += int((pos & ~yy).sum()); s["fn"] += int((~pos & yy).sum())
                        l, m = onsets(yy, pos); s["lag"] += l; s["miss"] += m
    cell = lambda s: (f"{100 * s['ok'] / s['n']:.1f}%, {s['fp']}, {s['fn']}, " + ("never" if not s["lag"] else f"{np.mean(s['lag']):.1f}") + ("*" if s["miss"] and s["lag"] else ""))
    names = list(RUNS)
    md = ["place_large_cam F/T per-hole models (no relative pose). Whole raw episodes, P >= 0.85. Cell: accuracy, FP frames, FN frames, onset lag in frames "
          "(never = no onset, * = some onsets missed).", ""]
    for sname in SETS:
        n = acc[(sname, names[0], "A")]["n"]
        md += [f"**{sname}: {', '.join(EPS)} ({n} frames per hole)**", "| Scope | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for c, lab in (("whole", "whole task"), ("A", "hole A"), ("B", "hole B")):
            md.append(f"| {lab} | " + " | ".join(cell(acc[(sname, k, c)]) for k in names) + " |")
        md += ["", "| Episode / scope | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for ep in EPS:
            for c, lab in (("whole", "whole task"), ("A", "hole A"), ("B", "hole B")):
                md.append(f"| {ep} / {lab} | " + " | ".join(cell(per[(sname, ep, k, c)]) for k in names) + " |")
        md.append("")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "tables_pooled.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print("->", out)


if __name__ == "__main__":
    main()
