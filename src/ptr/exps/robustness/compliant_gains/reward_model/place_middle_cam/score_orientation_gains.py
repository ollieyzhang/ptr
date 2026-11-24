#!/usr/bin/env python3
"""place_middle_cam: are the success classifiers robust to other compliant-controller gains? (teleop demos)

Models (all trained WITHOUT the relative pose, on the 8 episodes of episodes/training; same runs as the grasping-pose scorer):
    ft_hole      F/T + twist, per-hole outputs                    (runs_training_nopose/stateful_gru_wrench_enc_20261102_131654)
    split_vision vision, hole A = left wrist, hole B = head + right wrist
    vft_3cam     Vision + F/T, 3 cameras, per-hole outputs        (the model kept for medium)
Cells: the reference (demo gains) = moving episodes 000 and 001 of episodes/evaluation_teleop2, plus every folder
    <this dir>/<Cell>/demos   that has a dataset/ folder (e.g. OrnWrench2, OrnPose16, OrnWrench2Pose16, PosTrans4_8, ...).
Same folder layout as data/place_medium_cam/episodes/<set>/ (raw/episode_NNN.npz, raw/holes_episode_NNN.npz, dataset/*clean_contact.npz).
Metrics as in the other tables: accuracy, FP frames, FN frames, onset lag in frames (5 Hz), threshold 0.85, whole task = mean of the
hole outputs against the mean of the hole labels. Vision scores are cached in <out>/scores/<cell>.
Usage (repo root, car_assembly env): python <this file> [--out DIR]       Writes results_orientation_gains/{tables.md,comparison.csv}.
"""
import argparse
import csv
import importlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_REPO = HERE.parents[5]
GP = HERE.parents[2] / "grasping_pose/reward_model/place_middle_cam"
sys.path.insert(0, str(GP))
sys.path.insert(0, str(_REPO))
import score_camera_split as scs   # noqa: E402

sg, fusion, new_acc, metric_row = scs.sg, scs.fusion, scs.new_acc, scs.metric_row
REF_DIR = scs.EP / "evaluation_teleop2"
REF_EPS = {"episode_000", "episode_001"}
MODELS = [("ft_hole", "F/T, per hole"), ("split_vision", "Vision, split (A: left wrist, B: head + right wrist)"),
          ("vft_3cam", "Vision + F/T, 3 cameras"),
          ("split_ft", "Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T)")]
SCOPES = ["whole task", "hole A", "hole B"]
THRESHOLD = 0.85


def find_cells():
    cells = {"demo (reference)": (REF_DIR, REF_EPS)}
    for d in sorted(HERE.iterdir()):
        if (d / "demos/dataset").is_dir():
            cells[d.name] = (d / "demos", None)
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results_orientation_gains")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    cells = find_cells()
    print("cells:", {k: str(v[0]) for k, v in cells.items()})

    run_a = scs.latest(scs.SPLIT / "holeA_left_wrist")
    run_b = scs.latest(scs.SPLIT / "holeB_head_right")
    run_vft = scs.RUNS / "vision_ft_gru_w1_nopose_20261102_132038"
    run_fth = scs.RUNS / "stateful_gru_wrench_enc_20261102_131654"
    for r in (run_a, run_b, run_vft, run_fth):
        cfg = __import__("json").loads((r / "config.json").read_text())
        assert cfg.get("use_pose", cfg.get("data", {}).get("features", {}).get("use_pose")) is False, f"{r} uses the pose"
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)   # noqa: E731
    run_sfa = scs.latest(scs.SPLIT / "ft_holeA_left_wrist", "vision_ft_gru_w1_nopose_*")
    run_sfb = scs.latest(scs.SPLIT / "ft_holeB_head_right", "vision_ft_gru_w1_nopose_*")
    for r in (run_sfa, run_sfb):
        cfg = __import__("json").loads((r / "config.json").read_text())
        assert cfg.get("use_pose", cfg.get("data", {}).get("features", {}).get("use_pose")) is False, f"{r} uses the pose"
    pa, pb, pv, psa, psb = P(run_a), P(run_b), P(run_vft), P(run_sfa), P(run_sfb)
    fth_net, fth_scaler = sg.load_ft(run_fth)

    acc, acc_ep, frames = {}, {}, {}
    for cell, (root, only) in cells.items():
        cache = args.out / "scores" / cell.split(" ")[0]
        for clip in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            ep = re.match(r"(episode_\d+)_seg\d+_", clip.name).group(1)
            if only and ep not in only:
                continue
            raw = root / "raw" / f"{ep}.npz"
            ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
            idx_of = {int(t): i for i, t in enumerate(ts)}
            raw_idx = np.array([idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
            sa, sb = sg.vision_scores(pa, run_a, raw, cache), sg.vision_scores(pb, run_b, raw, cache)
            preds = {"ft_hole": sg.ft_scores(clip, raw_idx, len(ts), fth_net, fth_scaler),
                     "split_vision": np.stack([sa[:, 0], sb[:, 1]], axis=1),
                     "vft_3cam": sg.vision_scores(pv, run_vft, raw, cache)}
            ca, cb = sg.vision_scores(psa, run_sfa, raw, cache), sg.vision_scores(psb, run_sfb, raw, cache)
            preds["split_ft"] = np.stack([ca[:, 0], cb[:, 1]], axis=1)
            views = {"hole A": (gt[:, 0], lambda p: p[:, 0]), "hole B": (gt[:, 1], lambda p: p[:, 1]),
                     "whole task": (gt.mean(axis=1), lambda p: p.mean(axis=1))}
            for scope, (g_all, pick) in views.items():
                g = g_all[a:b + 1]
                n = len(g)
                steady = np.array([sg.STEADY <= i < n - sg.STEADY and
                                   bool((g[i - sg.STEADY:i + sg.STEADY + 1] == g[i]).all()) for i in range(n)])
                for m, _ in MODELS:
                    for store, key in ((acc, (cell, scope, m)), (acc_ep, (cell, ep, scope, m))):
                        store.setdefault(key, new_acc())
                        fusion._accumulate(store[key], pick(preds[m])[a:b + 1], g, steady)
            frames[(cell, ep)] = frames.get((cell, ep), 0) + (b - a + 1)
        print("scored", cell, flush=True)

    rows = {k: metric_row(v) for k, v in acc.items()}
    rows_ep = {k: metric_row(v) for k, v in acc_ep.items()}
    names = list(cells)
    md = ["place_middle_cam, compliant-gain robustness. Cells: " + ", ".join(names) +
          ". Models trained on the 8 `training` episodes, no relative pose. Cell: accuracy, FP frames, FN frames, onset lag in "
          "frames (never = no onset detected, * = some onsets missed).", ""]
    for scope in SCOPES:
        md += [f"**{scope}**", "| Model | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for m, name in MODELS:
            md.append(f"| {name} | " + " | ".join(scs.cell(rows[(c, scope, m)]) for c in names) + " |")
        md.append("")
    for scope in SCOPES:
        md += [f"**Per episode, {scope}**", "| Cell / episode | frames | " + " | ".join(n for _, n in MODELS) + " |",
               "|---|---|" + "---|" * len(MODELS)]
        for (c, ep), nfr in sorted(frames.items()):
            md.append(f"| {c} / {ep} | {nfr} | " + " | ".join(scs.cell(rows_ep[(c, ep, scope, m)]) for m, _ in MODELS) + " |")
        md.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text("\n".join(md) + "\n")
    with open(args.out / "comparison.csv", "w", newline="") as f:
        out = [{"cell": k[0], "scope": k[1], "model": k[2], **v} for k, v in rows.items()]
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\n".join(md))
    print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
