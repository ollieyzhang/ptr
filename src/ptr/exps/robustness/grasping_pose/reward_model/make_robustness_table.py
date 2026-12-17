#!/usr/bin/env python3
"""One whole-task robustness table per object from comparison_camera_split*/comparison.csv (no re-scoring).

Rows: F/T (whole-task output), Vision 3 cameras, Vision split cameras, F/T + Vision (original 3-camera joint model).
Columns: the four grasping-pose shifts and all shifts pooled. Cell: accuracy, FP frames, FN frames, onset lag (frames;
never = success never detected, * = some onsets missed, mean over the detected ones).
Usage: python make_robustness_table.py [--debounce 5]     Writes robustness_table[_debounceK].md in each object folder.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OBJECTS = {
    "place_large_cam": dict(split="split_vision", shifts=[("y_shift", "y 25.5 mm"), ("xy_shift", "xy 33.1 mm"),
                            ("z_orn_shift5", "z_orn 7.34°"), ("z_orn_shift12", "z_orn 10.23°")]),
    "place_middle_cam": dict(split="split_head_right", shifts=[("x_shift", "x 11.5 mm"), ("y_shift", "y 21.2 mm"),
                             ("z_orn_shift5", "z_orn 4.85°"), ("z_orn_shift12", "z_orn 11.57°")])}


def cell(acc, fp, fn, lag, miss):
    lag_s = "never" if np.isnan(lag) else f"{lag:.1f}"
    return f"{acc:.1f}%, {fp}, {fn}, {lag_s}{'*' if miss else ''}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debounce", type=int, default=0)
    k = ap.parse_args().debounce
    sub = "comparison_camera_split" + (f"_debounce{k}" if k else "")
    for obj, c in OBJECTS.items():
        rows = {(r["setup"], r["model"]): r for r in csv.DictReader(open(HERE / obj / sub / "comparison.csv"))
                if r["scope"] == "whole task"}
        # pooled lag needs the individual onsets; recompute the pooled mean from per-setup means weighted by detected count
        # is not possible from the CSV, so read the pooled lag from lag_pooled.md
        lag_md = {}
        for line in (HERE / obj / sub / "lag_pooled.md").read_text().splitlines():
            if line.startswith("| whole task / "):
                parts = [p.strip() for p in line.strip("|").split("|")]
                lag_md[parts[0].split(" / ", 1)[1]] = parts[2]       # 'grasp shifts' column
        models = [("ft", "F/T (whole-task output)", "F/T whole-task output"),
                  ("vision", "Vision, 3 cameras", "Vision, 3 cameras"),
                  (c["split"], "Vision, split cameras", None),
                  ("vft_3cam", "F/T + Vision (3 cameras)", "Vision + F/T, 3 cameras (original)")]
        setups = [s for s, _ in c["shifts"]]
        out = [f"**{obj}, whole task, robustness to grasping-pose changes" + (f" (5-frame rule)" if k else "") +
               "** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, "
               "* = some onsets missed)", "| Modality | " + " | ".join(n for _, n in c["shifts"]) + " | All shifts pooled |",
               "|---|" + "---|" * (len(setups) + 1)]
        for key, name, md_key in models:
            cells = []
            for s in setups:
                r = rows[(s, key)]
                cells.append(cell(float(r["accuracy_pct"]), r["fp_frames"], r["fn_frames"], float(r["lag_onset"]),
                                  int(r["onset_missed"])))
            n = sum(int(rows[(s, key)]["frames"]) for s in setups)
            acc = sum(float(rows[(s, key)]["accuracy_pct"]) * int(rows[(s, key)]["frames"]) for s in setups) / n
            fp = sum(int(rows[(s, key)]["fp_frames"]) for s in setups)
            fn = sum(int(rows[(s, key)]["fn_frames"]) for s in setups)
            lag_cell = next((v for kk, v in lag_md.items() if (md_key and kk == md_key) or
                             (md_key is None and kk.startswith(("Vision, split", "Split: A left wrist, B head + right")))), "?")
            pooled_lag = lag_cell.split(" (")[0]
            det, tot = (lag_cell.split("(")[1].rstrip(")").split("/") if "(" in lag_cell else ("0", "0"))
            miss = "*" if det != tot else ""
            out.append(f"| {name} | " + " | ".join(cells) + f" | {acc:.1f}%, {fp}, {fn}, {pooled_lag}{miss} |")
        text = "\n".join(out) + "\n"
        (HERE / obj / sub / f"robustness_table{'_debounce' + str(k) if k else ''}.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
