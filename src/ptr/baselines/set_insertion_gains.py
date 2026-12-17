#!/usr/bin/env python3
"""Make the PTR state-machine baseline's INSERTION (the wiggle) run with the same compliance gains as a cam task.

Why: the RL policy's gains live in mmt_zebase config/tzkm/common/{zzk_api_server,teleop}.json (frozen in git tags),
but the baseline insertion is run by the PTR task with its OWN block, single_arm_task_parameters/insertion_parameters
in config/tzkm/common/ptr_behavior_action.json. This copies the wrench / pose / velocity gain diagonals from the
tag of the chosen object into that block (text edit, only the 18 diagonal numbers change; nothing else in the file).
The reset blocks (move_to_grasp / pick_up) are NOT touched: they keep the default robot gains.

The controller's pose-deviation limits and decelerations are NOT copied (2026-12-07): behavior_control rejects them for an action without a velocity target
("HybridCartesianController pose deviation limits and decelerations can only be set when a velocity target is set"), and the PTR insertion has none, so the insertion failed
at its first tick and the task ended. The script now also REMOVES those six lines from the insertion block if an earlier version of it wrote them.

One file holds one set at a time: run it again with the other object before the other object's run.

Usage (dry run prints the diff; --apply writes the file):
    python src/ptr/baselines/set_insertion_gains.py place_middle [--apply]
    python src/ptr/baselines/set_insertion_gains.py place_large  [--apply]
    python src/ptr/baselines/set_insertion_gains.py --from_tag ptr-place_middle_cam-gains place_middle
"""
import argparse
import difflib
import json
import os
import re
import subprocess
from pathlib import Path

TAGS = {"place_small": "ptr-place_small-gains-tzkm0004", "place_middle": "ptr-place_middle-gains-tzkm0004", "place_large": "ptr-place_large-gains-tzkm0004"}
SERVER = "mmt/zebase/config/tzkm/common/zzk_api_server.json"
TARGET = "mmt/zebase/config/tzkm/common/ptr_behavior_action.json"
NAMES = ("wrench", "pose", "velocity")
# Lines of the controller's pose-deviation limits / decelerations: never written (see the docstring), only removed from the insertion block when present.
LIMIT_KEYS = ("use_default_pose_deviation_limit", "pose_deviation_limit_", "use_default_deceleration_to_deviation_limit", "_deceleration_to_deviation_limit")


def zebase_root(arg):
    for c in (arg, os.environ.get("ZEBASE_ROOT"), "~/Documents/mmt_zebase", "~/dev/mmt/mmt_zebase"):
        if c and (Path(c).expanduser() / ".git").exists():
            return Path(c).expanduser()
    raise SystemExit("mmt_zebase checkout not found (pass --zebase_root)")


def tag_gains(root, tag):
    text = subprocess.run(["git", "-C", str(root), "show", f"{tag}:{SERVER}"], capture_output=True, text=True, check=True).stdout
    h = json.loads(text)["hybrid_cartesian_controller_parameters"]
    return {n: [h[f"{n}_gain_matrix"]["data"][i][i] for i in range(6)] for n in NAMES}


def fmt(x):
    return repr(float(x))


def edit(text, gains):
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if '"insertion_parameters"' in l)
    end = next(i for i in range(start, len(lines)) if '"enable_yield_limit"' in lines[i])   # the three matrices sit before it
    block_end = next(i for i in range(end, len(lines)) if '"duration_seconds"' in lines[i])
    lines = [l for i, l in enumerate(lines) if not (start <= i < block_end and any(k in l for k in LIMIT_KEYS))]   # drop limit lines written by an earlier version
    start = next(i for i, l in enumerate(lines) if '"insertion_parameters"' in l)
    end = next(i for i in range(start, len(lines)) if '"enable_yield_limit"' in lines[i])
    for n in NAMES:
        m = next(i for i in range(start, end) if f'"{n}_gain_matrix"' in lines[i])
        for r in range(6):
            row = lines[m + 2 + r]
            vals = [0.0] * 6
            vals[r] = gains[n][r]
            lines[m + 2 + r] = re.match(r"\s*", row).group(0) + "[" + ", ".join(fmt(v) for v in vals) + "]" + ("," if row.rstrip().endswith(",") else "")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=sorted(TAGS))
    ap.add_argument("--from_tag", default=None, help="take the gains from this mmt_zebase tag instead of the task's default tag")
    ap.add_argument("--zebase_root", default=None)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    root = zebase_root(a.zebase_root)
    tag = a.from_tag or TAGS[a.task]
    gains = tag_gains(root, tag)
    path = root / TARGET
    old = path.read_text()
    new = edit(old, gains)
    json.loads(new)   # still valid JSON
    print(f"gains from tag {tag}: {json.dumps(gains)}")
    diff = "".join(difflib.unified_diff(old.splitlines(1), new.splitlines(1), "before", "after", n=0))
    print(diff or "no change: the insertion block already has these gains")
    if a.apply and diff:
        path.write_text(new)
        print(f"written {path}  (uncommitted; deploy it and restart the PTR task process)")
    elif diff:
        print("dry run: add --apply to write")


if __name__ == "__main__":
    main()
