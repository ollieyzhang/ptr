#!/usr/bin/env python3
"""Replay the place_small success classifier on recorded PTR state-machine baseline insertions and measure
how much EARLIER the classifier would have stopped the wiggle than the open-loop behavior did.

Per episode (raw/episode_NNN.npz = the log of ONE insertion: starts at the insertion start, ends when the
open-loop behavior stops) it runs EXACTLY the RL termination path, offline:
  twist  = finite-difference of consecutive chassis_T_tcp (PlaceSuccessClassifier.gripper_tip_twist)
  wrench = the 40-sample wrench_at_TCP window of each step
  P      = InsertionGruPredictor (StatefulGRU + EMA smoothing 0.3)
  trip   = first step where P >= success_prob_threshold for success_window steps in a row (PlaceRewardConfig),
           P masked to 0 for grace_period_seconds after the start of the log.
and reports, per episode: open-loop duration, trip time, time saved. Writes <out>/summary.csv, summary.json and
one P(t) figure per episode. Only the small arrays are read (never rgb).

Usage:
  uv run python src/ptr/baselines/score_baseline_insertion.py DIR_WITH_raw_AND_dataset [--task place_small]
        [--episodes 2 3 4 5 6] [--out DIR] [--threshold 0.8 --window 5 --grace 1.0]
"""
import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.ptr.rewards.place.classifier_common import pose_diff_twist  # noqa: E402


def replay(predictor, poses, wrench, ts_ns, threshold, window, grace_s):
    """Return per-step smoothed P (grace-masked) and the first trip index (None if never)."""
    twist = pose_diff_twist(poses, ts_ns)          # tick 0 -> zeros (the live path has no output at tick 0 either)
    t = (ts_ns.reshape(-1) - ts_ns.reshape(-1)[0]) * 1e-9
    predictor.reset()
    p = np.zeros(len(poses))
    for i in range(len(poses)):
        prob = predictor.update(twist=twist[i], wrench=wrench[i].astype(np.float32)) if i > 0 else 0.0
        p[i] = 0.0 if t[i] < grace_s else prob
    ok = p >= threshold
    trip = None
    for i in range(window - 1, len(p)):
        if ok[i - window + 1:i + 1].all():
            trip = i
            break
    return p, t, trip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--task", default="place_small")
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--grace", type=float, default=None)
    ap.add_argument("--checkpoint", default=None)
    a = ap.parse_args()

    rc = importlib.import_module(f"src.ptr.config.{a.task}_config").PlaceRewardConfig()
    thr = rc.success_prob_threshold if a.threshold is None else a.threshold
    win = rc.success_window if a.window is None else a.window
    grace = rc.grace_period_seconds if a.grace is None else a.grace
    ckpt = Path(a.checkpoint or rc.checkpoint_path)
    if not ckpt.is_absolute():
        ckpt = _REPO / ckpt
    assert not rc.use_pose, "this script feeds the pose-free checkpoint (use_pose=False) only"

    from src.ptr.rewards.place.insertion_gru import InsertionGruPredictor
    pred = InsertionGruPredictor(ckpt, "cpu")
    out = a.out or a.data_dir / "classifier_score"
    out.mkdir(parents=True, exist_ok=True)

    files = sorted((a.data_dir / "raw").glob("episode_*.npz"))
    rows = []
    for f in files:
        n = int(re.search(r"episode_(\d+)", f.name).group(1))
        if a.episodes is not None and n not in a.episodes:
            continue
        d = np.load(f)
        poses, wrench, ts = d["chassis_T_tcp"], d["wrench_at_TCP"], d["timestamp"]
        p, t, trip = replay(pred, poses, wrench, ts, thr, win, grace)
        dur = float(t[-1])
        row = dict(episode=n, steps=len(p), open_loop_s=round(dur, 2),
                   trip_step=trip, trip_s=None if trip is None else round(float(t[trip]), 2),
                   saved_s=None if trip is None else round(dur - float(t[trip]), 2),
                   saved_pct=None if trip is None else round(100 * (1 - float(t[trip]) / dur), 1),
                   max_p=round(float(p.max()), 3))
        rows.append(row)
        print(row)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(t, p, label="P(success)")
            ax.axhline(thr, color="gray", ls="--", lw=0.8)
            if trip is not None:
                ax.axvline(t[trip], color="green", label=f"classifier stop {t[trip]:.1f}s")
            ax.axvline(dur, color="red", label=f"open-loop end {dur:.1f}s")
            ax.set_xlabel("time since log start (s)"); ax.set_ylabel("P"); ax.set_title(f"episode {n}")
            ax.legend(loc="upper left"); fig.tight_layout(); fig.savefig(out / f"episode_{n:03d}.png", dpi=110)
            plt.close(fig)
        except Exception as e:  # plotting is optional
            print("plot skipped:", e)
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(dict(
        checkpoint=str(ckpt), threshold=thr, window=win, grace_s=grace, rows=rows), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
