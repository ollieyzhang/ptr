#!/usr/bin/env python3
"""place_large_cam: camera-split vision reward model (hole A from the left wrist camera only, hole B from the head
camera only) against the 3-camera vision model and the single-output F/T model, all trained WITHOUT the relative pose.

Models (trained on episodes/training2, vision only, no F/T, no pose, same recipe as the 3-camera run):
    split_vision  hole A = P_A of runs_training2_camsplit/holeA_left_wrist (camera rgb_left_wrist)
                  hole B = P_B of runs_training2_camsplit/holeB_head       (camera rgb)
                  whole task = mean of the two (same rule as the other tables)
    vision        runs_training2_nopose/vision_ft_gru_w1_noft_nopose_*   (rgb + both wrists)
    ft            runs_training2_nopose/stateful_gru_wrench_enc_*        (twist + F/T, one whole-task output)

Setups (clips from <root>/dataset, labels from <root>/raw/holes_*.npz):
    unshifted     data/place_large_cam/episodes/evaluation_teleop_training2
    y_shift, xy_shift, z_orn_shift5, z_orn_shift12   the grasping-pose demos next to this file
    no_markers    exps/robustness/color_markers/reward_model/place_large_cam/demos

Usage (repo root, car_assembly env): python <this file>
Writes comparison_camera_split/{tables.md,tables_by_setup.md,comparison.csv}.
"""
import argparse
import csv
import importlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_REPO_ROOT = HERE.parents[6]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(_REPO_ROOT))
import score_grasp_pose_models as sg   # noqa: E402  (reuses the metric helpers and the F/T / vision scorers)

fusion, new_acc, metric_row, table_lines = sg.fusion, sg.new_acc, sg.metric_row, sg.table_lines
RUNS = _REPO_ROOT / "data/place_large_cam/runs_training2_nopose"
SPLIT = _REPO_ROOT / "data/place_large_cam/runs_training2_camsplit"
MARKERS = HERE.parents[2] / "color_markers/reward_model/place_large_cam/demos"
SETUPS = {"unshifted": _REPO_ROOT / "data/place_large_cam/episodes/evaluation_teleop_training2",
          "y_shift": HERE / "y_shift/demos", "xy_shift": HERE / "xy_shift/demos",
          "z_orn_shift5": HERE / "z_orn_shift5/demos", "z_orn_shift12": HERE / "z_orn_shift12/demos",
          "no_markers": MARKERS}
SETUP_NAMES = {"unshifted": "unshifted", "y_shift": "y 25.5 mm", "xy_shift": "xy 33.1 mm",
               "z_orn_shift5": "z_orn 7.34 deg", "z_orn_shift12": "z_orn 10.23 deg", "no_markers": "no markers"}
MODELS = ["ft", "ft_hole", "vft_3cam", "fused_whole", "fused", "veto_0.1", "veto_0.3", "veto_0.5", "vision", "split_vision"]
LABELS = {"split_ft": "Vision + F/T, split (A: left wrist + F/T, B: head + F/T)", "vft_3cam": "Vision + F/T, 3 cameras (original)", "fused_whole": "Fused whole task: mean(F/T whole-task, mean of split-vision holes)", "veto_0.1": "Vision trigger, F/T veto (floor 0.1)", "veto_0.3": "Vision trigger, F/T veto (floor 0.3)", "veto_0.5": "Vision trigger, F/T veto (floor 0.5)", "fused": "Fused: mean(per-hole F/T, split vision)", "ft": "F/T whole-task output", "ft_hole": "F/T per-hole outputs", "vision": "Vision, 3 cameras", "split_vision": "Vision, split (A: left wrist, B: head)"}
SCOPES = ["hole A", "hole B", "whole task"]


def latest(parent: Path) -> Path:
    runs = sorted(parent.glob("vision_ft_gru_w1_noft_nopose_*"))
    return runs[-1]


def cell(r: dict) -> str:
    if r["frames"] == 0:
        return "-"
    miss = "*" if r["onset_missed"] else ""
    lag = "never" if np.isnan(r["lag_onset"]) else f"{r['lag_onset']:.1f}"
    return f"{r['accuracy_pct']:.1f}%, {r['fp_frames']}, {r['fn_frames']}, {lag}{miss}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "comparison_camera_split")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", nargs="*", default=None, help="score only these episodes (e.g. episode_000 episode_001) in every setup; results go to <out>_<n>eps")
    ap.add_argument("--debounce", type=int, default=0, metavar="K",
                    help="causal K-frame rule on each final output (running min over the last K frames, so P>=0.85 "
                         "needs K ticks in a row, like success_window in the env config); results go to <out>_debounceK")
    ap.add_argument("--runs-set", choices=["training2", "training2.1"], default="training2",
                    help="training2.1: score the models retrained on training2 + training2.1 (runs_training2.1_*), "
                         "rows = per-hole F/T, whole-task F/T, split vision, 3-camera Vision + F/T, split Vision + F/T")
    args = ap.parse_args()
    t21 = args.runs_set == "training2.1"
    if t21 and args.out == HERE / "comparison_camera_split":
        args.out = HERE / "comparison_camera_split_training2.1"
    global MODELS
    if t21:
        MODELS = ["ft_hole", "ft", "split_vision", "vft_3cam", "split_ft"]
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    out_dir = args.out
    score_cache = out_dir / "scores"
    if args.debounce:
        out_dir = out_dir.parent / f"{out_dir.name}_debounce{args.debounce}"
    if args.episodes:
        out_dir = out_dir.parent / f"{out_dir.name}_eps{''.join(e[-1] for e in args.episodes)}"

    if t21:
        runs21 = _REPO_ROOT / "data/place_large_cam/runs_training2.1_nopose"
        split21 = _REPO_ROOT / "data/place_large_cam/runs_training2.1_camsplit"
        run_a, run_b = latest(split21 / "holeA_left_wrist"), latest(split21 / "holeB_head")
        run_sfa = sorted((split21 / "ft_holeA_left_wrist").glob("vision_ft_gru_w1_nopose_*"))[-1]
        run_sfb = sorted((split21 / "ft_holeB_head").glob("vision_ft_gru_w1_nopose_*"))[-1]
        run_vis = None
        run_ft = runs21 / "stateful_gru_wrench_enc_20261105_163837"
    else:
        run_a, run_b = latest(SPLIT / "holeA_left_wrist"), latest(SPLIT / "holeB_head")
        run_vis = RUNS / "vision_ft_gru_w1_noft_nopose_20261102_114110"
        run_ft = RUNS / "stateful_gru_wrench_enc_20261031_112217"
    pred_a = sg.VisionFtGruPredictor(str(run_a), device=args.device)
    pred_b = sg.VisionFtGruPredictor(str(run_b), device=args.device)
    pred_v = sg.VisionFtGruPredictor(str(run_vis), device=args.device) if run_vis else None
    ft_net, ft_scaler = sg.load_ft(run_ft)
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)  # noqa: E731
    run_vft = (runs21 / "vision_ft_gru_w1_nopose_20261105_164441") if t21 else RUNS / "vision_ft_gru_w1_nopose_20261102_113939"
    pred_vft = P(run_vft)
    if t21:
        pred_sfa, pred_sfb = P(run_sfa), P(run_sfb)
    run_fth = (runs21 / "stateful_gru_wrench_enc_20261105_163844") if t21 else RUNS / "stateful_gru_wrench_enc_20261102_113607"   # per-hole F/T, 2 outputs, no pose
    fth_net, fth_scaler = sg.load_ft(run_fth)
    print("hole A:", run_a.name, pred_a.cameras, "| hole B:", run_b.name, pred_b.cameras)

    acc = {}
    for setup, root in SETUPS.items():
        for scope in SCOPES:
            for m in MODELS:
                acc[(setup, scope, m)] = new_acc()
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            episode = re.match(r"(episode_\d+)_seg\d+_", clip_path.name).group(1)
            if args.episodes and episode not in args.episodes:
                continue
            if t21 and setup == "unshifted" and episode not in ("episode_000", "episode_001"):
                continue   # moving episodes only, like the gain-cell reference and the cross-object tables
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            n_raw = len(raw_ts)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)
            cache = score_cache / setup
            sa = sg.vision_scores(pred_a, run_a, raw_path, cache)
            sb = sg.vision_scores(pred_b, run_b, raw_path, cache)
            preds = {"ft": sg.ft_scores(clip_path, raw_idx, n_raw, ft_net, ft_scaler),
                     "ft_hole": sg.ft_scores(clip_path, raw_idx, len(raw_ts), fth_net, fth_scaler),
                     "vision": sg.vision_scores(pred_v, run_vis, raw_path, cache) if pred_v else sb,
                     "split_vision": np.stack([sa[:, 0], sb[:, 1]], axis=1)}
            if t21:
                sfa = sg.vision_scores(pred_sfa, run_sfa, raw_path, cache)
                sfb = sg.vision_scores(pred_sfb, run_sfb, raw_path, cache)
                preds["split_ft"] = np.stack([sfa[:, 0], sfb[:, 1]], axis=1)
            preds["fused_whole"] = (preds["ft"] + preds["split_vision"].mean(axis=1, keepdims=True)) / 2   # one whole-task output
            preds["vft_3cam"] = sg.vision_scores(pred_vft, run_vft, raw_path, cache)
            for fl in (0.1, 0.3, 0.5):   # per hole: vision output, zeroed where the per-hole F/T is below the floor
                preds[f"veto_{fl}"] = preds["split_vision"] * (preds["ft_hole"] >= fl)
            preds["fused"] = (preds["ft_hole"] + preds["split_vision"]) / 2   # per-hole mean, whole task = mean of holes
            views = {"hole A": (gt[:, 0], lambda p: p[:, 0]), "hole B": (gt[:, 1], lambda p: p[:, 1]),
                     "whole task": (gt.mean(axis=1), lambda p: p.mean(axis=1))}
            for scope, (g_all, pick) in views.items():
                g = g_all[a:b + 1]
                n = len(g)
                steady = np.array([sg.STEADY <= i < n - sg.STEADY and
                                   bool((g[i - sg.STEADY:i + sg.STEADY + 1] == g[i]).all()) for i in range(n)])
                for m in MODELS:
                    if scope != "whole task" and preds[m].shape[1] == 1:
                        continue
                    x = pick(preds[m])[a:b + 1]
                    if args.debounce:
                        x = np.array([x[max(0, i - args.debounce + 1):i + 1].min() for i in range(len(x))])
                    fusion._accumulate(acc[(setup, scope, m)], x, g, steady)

    rows = {k: metric_row(v) for k, v in acc.items()}
    setups = list(SETUPS)
    md = []
    for scope in SCOPES:
        md += [f"**place_large_cam, {scope}** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; "
               "never = no onset detected, * = some onsets missed)",
               "| Model | " + " | ".join(SETUP_NAMES[s] for s in setups) + " |", "|---|" + "---|" * len(setups)]
        for m in MODELS:
            md.append(f"| {LABELS[m]} | " + " | ".join(cell(rows[(s, scope, m)]) for s in setups) + " |")
        md.append("")
    lag_groups = {"unshifted": ["unshifted"], "grasp shifts": ["y_shift","xy_shift","z_orn_shift5","z_orn_shift12"], "no markers": ["no_markers"]}
    lag_tables = ["**Onset lag, frames (mean over detected onsets; detected/total onsets)**",
                  "| Scope / model | " + " | ".join(lag_groups) + " |", "|---|" + "---|" * len(lag_groups)]
    for sc in SCOPES:
        for m in MODELS:
            if sc != "whole task" and m == "ft":
                continue
            cells = []
            for g in lag_groups.values():
                on = [v for s_ in g for v in acc[(s_, sc, m)]["on"]]
                miss = sum(acc[(s_, sc, m)]["on_miss"] for s_ in g)
                cells.append(f"{np.mean(on):.1f} ({len(on)}/{len(on) + miss})" if on else f"never (0/{miss})")
            lag_tables.append(f"| {sc} / {LABELS[m]} | " + " | ".join(cells) + " |")
    (out_dir / "lag_pooled.md").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "lag_pooled.md").write_text("\n".join(lag_tables) + "\n")
    print("\n".join(lag_tables))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables_by_setup.md").write_text("\n".join(md) + "\n")
    with open(out_dir / "comparison.csv", "w", newline="") as f:
        csv_rows = [{"setup": s, "scope": sc, "model": m, **rows[(s, sc, m)]} for (s, sc, m) in rows]
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(md))
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
