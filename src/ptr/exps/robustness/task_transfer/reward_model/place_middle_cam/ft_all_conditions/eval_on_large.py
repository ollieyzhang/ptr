#!/usr/bin/env python3
"""Task transfer, F/T only: place_middle_cam F/T per-hole models scored on the place_large_cam evaluation demos.

Data: data/place_large_cam/episodes/evaluation_teleop_training2, episodes 000 and 001 (the moving ones; same set and same
metrics as ../eval_on_large_cam.py): whole raw episodes, per hole at P >= 0.85 against raw/holes_<episode>.npz.
Models (F/T only, no relative pose, trained on place_middle_cam, never on the large object):
    base (8 eps) | base+OrnWrench2 (11 eps) | all conditions (31 eps: base + gains + grasping pose)
Cells: accuracy, FP frames, FN frames, onset lag in frames (5 Hz; mean over label edges, * = some onsets missed).
Usage (repo root, car_assembly env): python <this file> [--episodes episode_000 episode_001]
"""
import argparse, os, sys
from pathlib import Path
import numpy as np

os.environ["PTR_EVAL_SET"] = "markers"   # score_whole_episodes: DEMOS = the place_large_cam evaluation set
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[7]
sys.path.insert(0, str(REPO / "src/ptr/exps/robustness/color_markers/reward_model/place_large_cam"))
sys.path.insert(0, str(REPO))
import score_nopose as sn
import score_whole_episodes as swe
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD

D = REPO / "data/place_middle_cam"
RUNS = {"base (8 eps)": D / "runs_training_nopose/stateful_gru_wrench_enc_20261102_131654",
        "base+OrnWrench2 (11 eps)": sorted((D / "runs_training_nopose_plusOrnWrench2/ft_hole").glob("stateful_gru_wrench_enc_*"))[-1],
        "all conditions (31 eps)": sorted((D / "runs_ft_all_conditions/ft_hole").glob("stateful_gru_wrench_enc_*"))[-1]}


def onsets(y, pos):
    lag, miss = [], 0
    for i in range(1, len(y)):
        if y[i] and not y[i - 1]:
            w = np.where(pos[i:])[0]
            lag.append(int(w[0])) if len(w) else None
            miss += len(w) == 0
    return lag, miss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", nargs="+", default=["episode_000", "episode_001"])
    a = ap.parse_args()
    acc = {k: {c: dict(n=0, ok=0, fp=0, fn=0, lag=[], miss=0) for c in ("A", "B", "whole")} for k in RUNS}
    per = {}
    for ep in a.episodes:
        raw = swe.DEMOS / "raw" / f"{ep}.npz"
        y = np.load(swe.DEMOS / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32) >= 1
        for k, run in RUNS.items():
            p = sn.ft_hole(raw, run, False)
            for c, (yy, pp) in {"A": (y[:, 0], p[:, 0]), "B": (y[:, 1], p[:, 1]), "whole": (y.all(axis=1), p.mean(axis=1))}.items():
                pos = pp >= THRESHOLD
                for store in (acc[k][c], per.setdefault((ep, k, c), dict(n=0, ok=0, fp=0, fn=0, lag=[], miss=0))):
                    store["n"] += len(yy); store["ok"] += int((yy == pos).sum())
                    store["fp"] += int((pos & ~yy).sum()); store["fn"] += int((~pos & yy).sum())
                    l, m = onsets(yy, pos); store["lag"] += l; store["miss"] += m
    cell = lambda s: (f"{100 * s['ok'] / s['n']:.1f}%, {s['fp']}, {s['fn']}, "
                      + ("never" if not s["lag"] else f"{np.mean(s['lag']):.1f}") + ("*" if s["miss"] and s["lag"] else ""))
    names = list(RUNS)
    n = acc[names[0]]["A"]["n"]
    md = [f"F/T per-hole models trained on place_middle_cam, scored on place_large_cam evaluation_teleop_training2 "
          f"{', '.join(a.episodes)} ({n} frames per hole, whole raw episodes, P >= 0.85). No relative pose. "
          "Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed).", "",
          "| Scope | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for c, label in (("whole", "whole task"), ("A", "hole A"), ("B", "hole B")):
        md.append(f"| {label} | " + " | ".join(cell(acc[k][c]) for k in names) + " |")
    md += ["", "**Per episode**", "| Episode / scope | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for ep in a.episodes:
        for c, label in (("whole", "whole task"), ("A", "hole A"), ("B", "hole B")):
            md.append(f"| {ep} / {label} | " + " | ".join(cell(per[(ep, k, c)]) for k in names) + " |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "tables_transfer_large.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print("->", out)


if __name__ == "__main__":
    main()
