#!/usr/bin/env python3
"""Pooled F/T GRU (trained on medium + large demos together) against each object's own F/T GRU, whole task.
Both single whole-task output, no pose, same recipe. Groups as in score_cross_object.py (unshifted = moving episodes
0 and 1, grasp shifts pooled, no markers). Also reports the mean onset lag at thresholds 0.5 / 0.7 / 0.85 to separate
'slow signal' from 'under-confident output'.
Usage (repo root, car_assembly env): python <this file>     Writes comparison_pooled_ft/tables.md.
"""
import argparse
import importlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_cross_object as sco   # noqa: E402

sg, fusion, OBJ, GROUPS = sco.sg, sco.fusion, sco.OBJ, sco.GROUPS
POOLED = sco.D / "pooled_place_ft/runs"
THRS = (0.5, 0.7, 0.85)


def onset_lags(p, g, thr):
    y = g >= 1
    lags, miss = [], 0
    for i in range(1, len(g)):
        if y[i] and not y[i - 1]:
            w = np.where(p[i:] >= thr)[0]
            lags.append(int(w[0])) if len(w) else None
            miss += 0 if len(w) else 1
    return lags, miss


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "comparison_pooled_ft")
    ap.add_argument("--run", type=Path, default=None, help="pooled F/T run dir (default: newest in data/pooled_place_ft/runs)")
    args = ap.parse_args()
    fusion.cfg = importlib.import_module("src.ptr.config.place_large_cam_config")
    run = args.run or sorted(POOLED.glob("stateful_gru_wrench_enc_*"))[-1]
    nets = {"pooled": sg.load_ft(run)}
    for o, c in OBJ.items():
        nets[o] = sg.load_ft(c["ft"])
    acc, lag = {}, {}
    for do, dc in OBJ.items():
        for g, setups in dc["data"].items():
            for k in ("own", "pooled"):
                acc[(do, g, k)] = sg.new_acc()
                lag[(do, g, k)] = {t: ([], 0) for t in THRS}
            for sname, root in setups:
                for clip in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
                    ep = re.match(r"(episode_\d+)_seg\d+_", clip.name).group(1)
                    if g == "unshifted" and ep not in sco.MOVING:
                        continue
                    ts = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)["timestamp"].reshape(-1)
                    idx_of = {int(t): i for i, t in enumerate(ts)}
                    raw_idx = np.array([idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)])
                    a, b = int(raw_idx.min()), int(raw_idx.max())
                    gt = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32).mean(axis=1)[a:b + 1]
                    n = len(gt)
                    steady = np.array([sg.STEADY <= i < n - sg.STEADY and bool((gt[i - sg.STEADY:i + sg.STEADY + 1] == gt[i]).all())
                                       for i in range(n)])
                    for k, key in (("own", do), ("pooled", "pooled")):
                        p = sg.ft_scores(clip, raw_idx, len(ts), *nets[key])[:, 0][a:b + 1]
                        fusion._accumulate(acc[(do, g, k)], p, gt, steady)
                        for t in THRS:
                            l, m = onset_lags(p, gt, t)
                            lag[(do, g, k)][t] = (lag[(do, g, k)][t][0] + l, lag[(do, g, k)][t][1] + m)
    md = []
    for do in OBJ:
        md += [f"**{do} object, whole task: object's own F/T GRU vs pooled F/T GRU** (accuracy, FP, FN, onset lag at 0.85; "
               "never = no onset detected, * = some onsets missed)",
               "| Model | " + " | ".join(n for _, n in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for k, name in (("own", f"{do}-object F/T GRU"), ("pooled", "Pooled F/T GRU (medium + large)")):
            md.append(f"| {name} | " + " | ".join(sco.cell(sg.metric_row(acc[(do, g, k)])) for g, _ in GROUPS) + " |")
        md += ["", f"Onset lag (mean frames over detected onsets; detected/total) at thresholds {THRS}:",
               "| Model | " + " | ".join(n for _, n in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
        for k, name in (("own", f"{do}-object F/T GRU"), ("pooled", "Pooled F/T GRU")):
            cells = []
            for g, _ in GROUPS:
                parts = []
                for t in THRS:
                    l, m = lag[(do, g, k)][t]
                    parts.append(f"{np.mean(l):.1f} ({len(l)}/{len(l) + m})" if l else f"never (0/{m})")
                cells.append(" / ".join(parts))
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        md.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text("\n".join(md) + "\n")
    print(f"pooled run: {run}")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
