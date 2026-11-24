#!/usr/bin/env python3
"""Result tables of the large-object models retrained on training2 + training2.1 (no re-scoring).

Reads comparison_camera_split_training2.1/{comparison.csv,lag_pooled.md} (written by
place_large_cam/score_camera_split.py --runs-set training2.1) and writes two tables files, one per experiment:
    place_large_cam/results_grasp_shifts_training2.1.md                      unshifted, the 4 grasping-pose shifts, pooled shifts
    ../../color_markers/reward_model/place_large_cam/results_markers_training2.1.md   unshifted, no color markers
Rows: F/T (per-hole outputs), Vision split (A: left wrist, B: head), Vision + F/T split (A: left wrist + F/T, B: head + F/T).
(--with-3cam adds the 3-camera joint Vision + F/T model as a reference row.)
Cell: accuracy, FP frames, FN frames, onset lag in frames (never = success never detected, * = some onsets missed).
Whole task = mean of the hole outputs vs the mean of the hole labels, threshold 0.85.
Usage (repo root): python <this file> [--with-3cam]
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "place_large_cam/comparison_camera_split_training2.1"
OUT_GRASP = HERE / "place_large_cam/results_grasp_shifts_training2.1.md"
OUT_MARK = HERE.parents[1] / "color_markers/reward_model/place_large_cam/results_markers_training2.1.md"
SHIFTS = [("y_shift", "y 25.5 mm"), ("xy_shift", "xy 33.1 mm"), ("z_orn_shift5", "z_orn 7.34 deg"), ("z_orn_shift12", "z_orn 10.23 deg")]
ROWS = [("ft_hole", "F/T (per-hole outputs)", "F/T per-hole outputs"),
        ("split_vision", "Vision, split (A: left wrist, B: head)", "Vision, split (A: left wrist, B: head)"),
        ("split_ft", "Vision + F/T, split (A: left wrist + F/T, B: head + F/T)", "Vision + F/T, split (A: left wrist + F/T, B: head + F/T)"),
        ("vft_3cam", "Vision + F/T, 3 cameras (reference, one model)", "Vision + F/T, 3 cameras (original)")]
SCOPES = ["whole task", "hole A", "hole B"]


def fmt_lag(lag, miss):
    return f"{'never' if np.isnan(lag) else f'{lag:.1f}'}{'*' if miss else ''}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-3cam", action="store_true")
    args = ap.parse_args()
    rows = ROWS if args.with_3cam else ROWS[:3]
    data = {(r["setup"], r["scope"], r["model"]): r for r in csv.DictReader(open(SRC / "comparison.csv"))}
    lag_md = {}
    for line in (SRC / "lag_pooled.md").read_text().splitlines():
        if line.startswith("| ") and " / " in line.split("|")[1]:
            parts = [p.strip() for p in line.strip("|").split("|")]
            lag_md[parts[0]] = parts[1:]          # unshifted, grasp shifts, no markers

    def cell(setup, scope, key):
        r = data[(setup, scope, key)]
        return f"{float(r['accuracy_pct']):.1f}%, {r['fp_frames']}, {r['fn_frames']}, {fmt_lag(float(r['lag_onset']), int(r['onset_missed']))}"

    def pooled(scope, key, label):
        rs = [data[(s, scope, key)] for s, _ in SHIFTS]
        n = sum(int(r["frames"]) for r in rs)
        acc = sum(float(r["accuracy_pct"]) * int(r["frames"]) for r in rs) / n
        fp, fn = sum(int(r["fp_frames"]) for r in rs), sum(int(r["fn_frames"]) for r in rs)
        lag = lag_md[f"{scope} / {label}"][1]      # 'mean (detected/total)'
        mean, frac = lag.split(" (")
        det, tot = frac.rstrip(")").split("/")
        return f"{acc:.1f}%, {fp}, {fn}, {mean}{'*' if det != tot else ''}"

    def table(title, setups, with_pooled):
        md = []
        for scope in SCOPES:
            md += [f"**{title}, {scope}** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, "
                   "* = some onsets missed)",
                   "| Model | " + " | ".join(n for _, n in setups) + (" | All shifts pooled |" if with_pooled else " |"),
                   "|---|" + "---|" * (len(setups) + (1 if with_pooled else 0))]
            for key, name, label in rows:
                cells = [cell(s, scope, key) for s, _ in setups]
                if with_pooled:
                    cells.append(pooled(scope, key, label))
                md.append(f"| {name} | " + " | ".join(cells) + " |")
            md.append("")
        return md

    head = ["Large-object models retrained on training2 + training2.1 (14 episodes), no relative pose, seed 42, "
            "scored with `grasping_pose/reward_model/place_large_cam/score_camera_split.py --runs-set training2.1` "
            "(raw: `comparison_camera_split_training2.1/`). Unshifted = moving episodes 000-001 of `evaluation_teleop_training2`. "
            "One training run per model; 1-2 episodes per condition.", ""]
    OUT_GRASP.write_text("\n".join(head + table("place_large_cam, robustness to grasping-pose shifts",
                                                [("unshifted", "unshifted")] + SHIFTS, True)) + "\n")
    OUT_MARK.write_text("\n".join(head + table("place_large_cam, robustness to color markers",
                                               [("unshifted", "unshifted (markers)"), ("no_markers", "no markers")], False)) + "\n")
    print(OUT_GRASP)
    print(OUT_MARK)


if __name__ == "__main__":
    main()
