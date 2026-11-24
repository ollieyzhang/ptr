#!/usr/bin/env python3
"""place_middle_cam: score F/T per-hole models on evaluation episodes (default: evaluation_teleop2 episodes 000, 001).

Models (all F/T only, no relative pose, same recipe/seed):
    base            trained on the 8 `training` episodes                         (runs_training_nopose)
    base+OrnWrench2 trained on 11 `training` episodes                            (runs_training_nopose_plusOrnWrench2)
    all conditions  base + compliant-gain + grasping-pose demos, 31 episodes     (runs_ft_all_conditions)
Metrics as in the other tables: accuracy, FP frames, FN frames, onset lag in frames (5 Hz), threshold 0.85, whole task =
mean of the hole outputs against the mean of the hole labels (* = some onsets missed, never = no onset).
Use --eval-dir <folder with dataset/ and raw/> --episodes episode_000 episode_001 to test on another object's demos.
Usage (repo root, car_assembly env): python <this file> [--eval-dir DIR] [--episodes ...] [--out DIR]
"""
import argparse, importlib, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[7]
GP = REPO / "src/ptr/exps/robustness/grasping_pose/reward_model/place_middle_cam"
sys.path.insert(0, str(GP)); sys.path.insert(0, str(REPO))
import score_camera_split as scs   # noqa: E402

sg, fusion, new_acc, metric_row = scs.sg, scs.fusion, scs.new_acc, scs.metric_row
D = REPO / "data/place_middle_cam"
SCOPES = ["whole task", "hole A", "hole B"]


def no_pose(r):
    c = json.loads((r / "config.json").read_text())
    assert c.get("use_pose", c.get("data", {}).get("features", {}).get("use_pose")) is False, f"{r} uses the pose"
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, default=scs.EP / "evaluation_teleop2")
    ap.add_argument("--episodes", nargs="+", default=["episode_000", "episode_001"])
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    runs = {"base": scs.RUNS / "stateful_gru_wrench_enc_20261102_131654",
            "base+OrnWrench2": scs.latest(D / "runs_training_nopose_plusOrnWrench2/ft_hole", "stateful_gru_wrench_enc_*"),
            "all conditions": scs.latest(D / "runs_ft_all_conditions/ft_hole", "stateful_gru_wrench_enc_*")}
    nets = {k: sg.load_ft(no_pose(r)) for k, r in runs.items()}
    acc, acc_ep, frames = {}, {}, {}
    for clip in sorted((a.eval_dir / "dataset").glob("episode_*_seg*_clean_contact.npz")):
        ep = re.match(r"(episode_\d+)_seg\d+_", clip.name).group(1)
        if ep not in a.episodes:
            continue
        raw = a.eval_dir / "raw" / f"{ep}.npz"
        ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
        idx_of = {int(t): i for i, t in enumerate(ts)}
        raw_idx = np.array([idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)])
        lo, hi = int(raw_idx.min()), int(raw_idx.max())
        gt = np.load(a.eval_dir / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
        preds = {k: sg.ft_scores(clip, raw_idx, len(ts), *v) for k, v in nets.items()}
        views = {"hole A": (gt[:, 0], lambda q: q[:, 0]), "hole B": (gt[:, 1], lambda q: q[:, 1]),
                 "whole task": (gt.mean(axis=1), lambda q: q.mean(axis=1))}
        for scope, (g_all, pick) in views.items():
            g = g_all[lo:hi + 1]; n = len(g)
            steady = np.array([sg.STEADY <= i < n - sg.STEADY and bool((g[i - sg.STEADY:i + sg.STEADY + 1] == g[i]).all()) for i in range(n)])
            for m in runs:
                for store, key in ((acc, (scope, m)), (acc_ep, (ep, scope, m))):
                    store.setdefault(key, new_acc())
                    fusion._accumulate(store[key], pick(preds[m])[lo:hi + 1], g, steady)
        frames[ep] = frames.get(ep, 0) + (hi - lo + 1)
    rows = {k: metric_row(v) for k, v in acc.items()}; rows_ep = {k: metric_row(v) for k, v in acc_ep.items()}
    names = list(runs)
    md = [f"F/T per-hole models on {a.eval_dir.name} {', '.join(a.episodes)} ({sum(frames.values())} frames). No relative pose. "
          "Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed).", "",
          "| Scope | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s in SCOPES:
        md.append(f"| {s} | " + " | ".join(scs.cell(rows[(s, m)]) for m in names) + " |")
    md += ["", "**Per episode**", "| Episode / scope | frames | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for ep in sorted(frames):
        for s in SCOPES:
            md.append(f"| {ep} / {s} | {frames[ep]} | " + " | ".join(scs.cell(rows_ep[(ep, s, m)]) for m in names) + " |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"tables_{a.eval_dir.name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md)); print("->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
