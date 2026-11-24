#!/usr/bin/env python3
"""Per object and condition: rows = F/T GRU, Vision split, Vision + F/T GRU; columns = hole A, hole B, whole task.
Cell: accuracy, FP frames, FN frames, onset lag (frames). Reads comparison_camera_split/{comparison.csv,lag_pooled.md}.
F/T GRU rows: per-hole F/T model (whole task = mean of its two holes) and the single whole-task F/T output (no hole rows).
Usage: python make_scope_table.py     Writes scope_table.md in each object's comparison_camera_split/ folder."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OBJ = {"place_large_cam": dict(split="split_vision", conds={"No markers": ("no markers", ["no_markers"]),
           "Unshifted (original eval set)": ("unshifted", ["unshifted"]),
           "Grasp shifts pooled": ("grasp shifts", ["y_shift", "xy_shift", "z_orn_shift5", "z_orn_shift12"])}),
       "place_middle_cam": dict(split="split_head_right", conds={"No markers": ("no markers", ["no_markers"]),
           "Unshifted (original eval sets)": ("unshifted", ["eval_teleop", "eval_teleop2"]),
           "Grasp shifts pooled": ("grasp shifts", ["x_shift", "y_shift", "z_orn_shift5", "z_orn_shift12"])})}
ROWS = [("F/T GRU, per-hole outputs", "ft_hole", "F/T per-hole outputs"),
        ("F/T GRU, whole-task output", "ft", "F/T whole-task output"),
        ("Vision, split cameras", None, None),
        ("Vision + F/T GRU (3 cameras)", "vft_3cam", "Vision + F/T, 3 cameras (original)")]
SCOPES = ["hole A", "hole B", "whole task"]
LAG_COL = {"unshifted": 1, "grasp shifts": 2, "no markers": 3}

for obj, c in OBJ.items():
    d = HERE / obj / "comparison_camera_split"
    rows = list(csv.DictReader(open(d / "comparison.csv")))
    lag = {}
    for line in (d / "lag_pooled.md").read_text().splitlines():
        if line.startswith("| ") and " / " in line.split("|")[1]:
            p = [x.strip() for x in line.strip("|").split("|")]
            sc, name = p[0].split(" / ", 1)
            lag[(sc, name)] = p[1:]
    out = []
    for cond, (col, setups) in c["conds"].items():
        out += [f"**{obj}: {cond}** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; "
                "never = no onset detected, * = some onsets missed)",
                "| Model | Hole A | Hole B | Whole task |", "|---|---|---|---|"]
        for label, key, lag_name in ROWS:
            key = key or c["split"]
            cells = []
            for sc in SCOPES:
                sel = [r for r in rows if r["model"] == key and r["scope"] == sc and r["setup"] in setups and r["frames"] != "0"]
                if not sel:
                    cells.append("-")
                    continue
                n = sum(int(r["frames"]) for r in sel)
                acc = sum(float(r["accuracy_pct"]) * int(r["frames"]) for r in sel) / n
                fp, fn = sum(int(r["fp_frames"]) for r in sel), sum(int(r["fn_frames"]) for r in sel)
                names = [lag_name] if lag_name else [k[1] for k in lag if k[0] == sc and k[1].startswith(("Vision, split", "Split: A left wrist, B head + right"))]
                v = lag[(sc, names[0])][LAG_COL[col] - 1]
                m, det = (v.split(" (")[0], v.split("(")[1].rstrip(")")) if "(" in v else ("never", "0/0")
                a, b = det.split("/")
                cells.append(f"{acc:.1f}%, {fp}, {fn}, {m}{'*' if a != b else ''}")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    (d / "scope_table.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
