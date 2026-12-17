#!/usr/bin/env python3
"""
Plot target-vs-actual tracking from a test_command_sending.py CSV.

Reads a ``command_sending_<robot>_<arm>_<phase>_<timestamp>.csv`` (see
``2test_command_sending.py``'s ``CommandLog``): columns ``wall_time, phase, event,
part, axis, sent, echoed, delta, tol, passed, note``, where ``sent``/``echoed`` are
JSON-encoded lists. Each file is scoped to ONE phase (twist/position/navigation/
gripper); this script reads the ``phase`` column to pick the right layout:

  twist       -- per-axis (vx,vy,vz,wx,wy,wz) subplot: the commanded twist held
                 for a burst (flat line) vs the echoed chassis_V_tcp read back
                 after every single send -- a dense target-vs-actual tracking
                 curve, same as position (plus one final echo event per leg).
  position    -- per-axis (x,y,z,rx,ry,rz) subplot: the commanded reference
                 WAYPOINT trajectory (ramping, one point per control step) vs the
                 actual measured pose read back after every single send -- a
                 dense target-vs-actual tracking curve, not just a before/after
                 check.
  navigation  -- grouped bar chart per move (dx,dy,dyaw): commanded delta vs
                 achieved delta.
  gripper     -- target position (step function) vs actual gripper_position over
                 time.

Echoed/achieved points are color-coded by the row's `passed` verdict (green/red)
wherever available, so a mismatch is visible at a glance, not just readable from
the numbers.

Saved as a PNG next to the source CSV (same ``outputs/`` folder), not shown
interactively -- headless-safe (see ``matplotlib.use("Agg")``).

Usage:
    uv run python src/ptr/tests/plot_command_sending.py                       # every phase CSV in outputs/
    uv run python src/ptr/tests/plot_command_sending.py --csv path/to/twist.csv
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless-safe -- no display required on a robot PC
import matplotlib.pyplot as plt
import numpy as np

_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

TWIST_AXES = ["vx", "vy", "vz", "wx", "wy", "wz"]
POSE_AXES = ["x", "y", "z", "rx", "ry", "rz"]
NAV_AXES = ["dx", "dy", "dyaw"]

_PASS_COLOR = {"True": "tab:green", "False": "tab:red"}
_NEUTRAL_COLOR = "tab:gray"


def _decode(s):
    if s is None or s == "":
        return None
    return json.loads(s)


def _passed_color(row):
    return _PASS_COLOR.get(row.get("passed"), _NEUTRAL_COLOR)


def load_rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["wall_time"] = float(r["wall_time"])
        r["sent"] = _decode(r["sent"])
        r["echoed"] = _decode(r["echoed"])
    return rows


# ---------------------------------------------------------------------------
# twist / position: per-axis time series. `axis` names which of the 6 pose/twist
# components this row concerns (position's return legs are suffixed "_return").
# ---------------------------------------------------------------------------
def _axis_index(axis_name, labels):
    if not axis_name:
        return None
    base = axis_name.split("_return")[0]
    return labels.index(base) if base in labels else None


def plot_twist_or_position(rows, labels, title, out_path):
    t0 = rows[0]["wall_time"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    axes = axes.reshape(-1)
    for i, label in enumerate(labels):
        ax = axes[i]
        sent_t, sent_v = [], []
        echo_t, echo_v, echo_c = [], [], []
        for r in rows:
            idx = _axis_index(r["axis"], labels)
            if idx != i:
                continue
            tt = r["wall_time"] - t0
            if r["event"] == "send" and r["sent"] is not None:
                sent_t.append(tt)
                sent_v.append(r["sent"][i])
                if r["echoed"] is not None:   # position's dense per-step actual reading
                    echo_t.append(tt)
                    echo_v.append(r["echoed"][i])
                    echo_c.append(_passed_color(r))
            elif r["event"] == "echo" and r["echoed"] is not None:
                echo_t.append(tt)
                echo_v.append(r["echoed"][i])
                echo_c.append(_passed_color(r))
        ax.plot(sent_t, sent_v, "o-", color="tab:blue", ms=3, lw=1, label="sent (target)")
        if echo_v:
            ax.scatter(echo_t, echo_v, c=echo_c, marker="x", s=40, zorder=3,
                      label="echoed (actual)")
        ax.set_title(label)
        ax.legend(fontsize=8)
    for ax in axes[3:]:
        ax.set_xlabel("t (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# navigation: one echo per move (few points) -- grouped bar chart, commanded vs
# achieved delta, per move index.
# ---------------------------------------------------------------------------
def plot_navigation(rows, title, out_path):
    echoes = [r for r in rows if r["event"] == "echo" and r["echoed"] is not None]
    if not echoes:
        print(f"[plot] no navigation echo rows -- skipping {out_path}")
        return
    moves = [r["axis"] for r in echoes]
    sent = np.array([r["sent"] for r in echoes], dtype=float)      # (N,3): dx,dy,dyaw
    echoed = np.array([r["echoed"] for r in echoes], dtype=float)  # (N,3): achieved dx,dy,dyaw
    colors = [_passed_color(r) for r in echoes]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    width = 0.35
    x = np.arange(len(moves))
    for i, label in enumerate(NAV_AXES):
        ax = axes[i]
        ax.bar(x - width / 2, sent[:, i], width, label="commanded", color="tab:blue")
        ax.bar(x + width / 2, echoed[:, i], width, label="achieved", color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels([f"move {m}" for m in moves], rotation=45, ha="right")
        ax.set_title(label)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# gripper: target position (step function, from send events) vs actual
# (from before/echo events) over time.
# ---------------------------------------------------------------------------
def plot_gripper(rows, title, out_path):
    t0 = rows[0]["wall_time"]
    sent_t, sent_v = [], []
    act_t, act_v, act_c = [], [], []
    for r in rows:
        tt = r["wall_time"] - t0
        if r["event"] == "send" and r["sent"] is not None:
            sent_t.append(tt)
            sent_v.append(r["sent"][0])
        if r["echoed"] is not None:   # "before" and "echo" events both carry an actual reading
            act_t.append(tt)
            act_v.append(r["echoed"][0])
            act_c.append(_passed_color(r) if r["event"] == "echo" else _NEUTRAL_COLOR)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.step(sent_t, sent_v, where="post", color="tab:blue", label="sent (target)")
    ax.scatter(act_t, act_v, c=act_c, marker="x", s=50, zorder=3, label="actual (gripper_position)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("gripper position (rad)")
    ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


PHASE_PLOTTERS = {
    "twist": lambda rows, title, out: plot_twist_or_position(rows, TWIST_AXES, title, out),
    "position": lambda rows, title, out: plot_twist_or_position(rows, POSE_AXES, title, out),
    "navigation": plot_navigation,
    "gripper": plot_gripper,
}


def plot_one(csv_path):
    rows = load_rows(csv_path)
    if not rows:
        print(f"[plot] {csv_path} has no rows -- skipping.")
        return
    phase = rows[0]["phase"]
    plotter = PHASE_PLOTTERS.get(phase)
    if plotter is None:
        print(f"[plot] unknown phase {phase!r} in {csv_path} -- skipping.")
        return
    out_path = csv_path.with_suffix(".png")
    plotter(rows, csv_path.stem, out_path)
    print(f"[plot] {csv_path} ({phase}) -> {out_path}")


def find_all_csvs():
    return sorted(_OUTPUTS_DIR.glob("command_sending_*.csv"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=None,
                   help="Plot just this one CSV (default: every "
                        "command_sending_*.csv found in outputs/).")
    return p.parse_args()


def main():
    args = parse_args()
    if args.csv:
        plot_one(Path(args.csv))
        return
    paths = find_all_csvs()
    if not paths:
        raise SystemExit(f"No command_sending_*.csv found in {_OUTPUTS_DIR}. "
                         f"Run 2test_command_sending.py first.")
    for p in paths:
        plot_one(p)


if __name__ == "__main__":
    main()
