#!/usr/bin/env python3
"""place_middle_cam: camera-split vision reward models against the 3-camera vision model and the single-output F/T
model, all trained WITHOUT the relative pose, vision-only models trained on episodes/training (same recipe).

Hole A always comes from the left-wrist model. Hole B comes from one of three candidate camera sets, scored side by side:
    split_head        hole B from the head camera only
    split_right       hole B from the right wrist camera only
    split_head_right  hole B from head + right wrist cameras
    (whole task = mean of the two holes, the same rule as the other tables)
Reference rows: vision (rgb + both wrists), ft (twist + F/T, one whole-task output).

Setups: unshifted_eval (evaluation_teleop + evaluation_teleop2), x/y/z_orn shifts next to this file, no_markers
(exps/robustness/color_markers/reward_model/place_middle_cam/demos).
Usage (repo root, car_assembly env): python <this file>      Writes comparison_camera_split/.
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
import score_grasp_pose_models as sg   # noqa: E402

fusion, new_acc, metric_row = sg.fusion, sg.new_acc, sg.metric_row
EP = _REPO_ROOT / "data/place_middle_cam/episodes"
RUNS = _REPO_ROOT / "data/place_middle_cam/runs_training_nopose"
SPLIT = _REPO_ROOT / "data/place_middle_cam/runs_training_camsplit"
MARKERS = HERE.parents[2] / "color_markers/reward_model/place_middle_cam/demos"
SETUPS = {"eval_teleop": EP / "evaluation_teleop", "eval_teleop2": EP / "evaluation_teleop2",
          "x_shift": HERE / "x_shift/demos", "y_shift": HERE / "y_shift/demos",
          "z_orn_shift5": HERE / "z_orn_shift5/demos", "z_orn_shift12": HERE / "z_orn_shift12/demos",
          "no_markers": MARKERS}
SETUP_NAMES = {"eval_teleop": "unshifted (eval_teleop)", "eval_teleop2": "unshifted (eval_teleop2)", "x_shift": "x 11.5 mm",
               "y_shift": "y 21.2 mm", "z_orn_shift5": "z_orn 4.85 deg", "z_orn_shift12": "z_orn 11.57 deg",
               "no_markers": "no markers"}
HOLE_B = {"split_head": "holeB_head", "split_right": "holeB_right_wrist", "split_head_right": "holeB_head_right"}
MODELS = ["ft", "ft_hole", "vft_3cam", "fused_whole", "fused", "veto_0.1", "veto_0.3", "veto_0.5", "vision", "split_head", "split_right", "split_head_right", "split_ft"]
LABELS = {"split_ft": "Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T)", "vft_3cam": "Vision + F/T, 3 cameras (original)", "fused_whole": "Fused whole task: mean(F/T whole-task, mean of split-vision holes)", "veto_0.1": "Vision trigger, F/T veto (floor 0.1)", "veto_0.3": "Vision trigger, F/T veto (floor 0.3)", "veto_0.5": "Vision trigger, F/T veto (floor 0.5)", "fused": "Fused: mean(per-hole F/T, split vision)", "ft": "F/T whole-task output", "ft_hole": "F/T per-hole outputs", "vision": "Vision, 3 cameras", "split_head": "Split: A left wrist, B head",
          "split_right": "Split: A left wrist, B right wrist", "split_head_right": "Split: A left wrist, B head + right wrist"}
SCOPES = ["hole A", "hole B", "whole task"]


def latest(parent: Path, pattern: str = "vision_ft_gru_w1_noft_nopose_*") -> Path:
    return sorted(parent.glob(pattern))[-1]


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
    args = ap.parse_args()
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    out_dir = args.out
    score_cache = out_dir / "scores"
    if args.debounce:
        out_dir = out_dir.parent / f"{out_dir.name}_debounce{args.debounce}"
    if args.episodes:
        out_dir = out_dir.parent / f"{out_dir.name}_eps{''.join(e[-1] for e in args.episodes)}"

    run_a = latest(SPLIT / "holeA_left_wrist")
    run_b = {m: latest(SPLIT / d) for m, d in HOLE_B.items()}
    run_vis = RUNS / "vision_ft_gru_w1_noft_nopose_20261102_131939"
    run_ft = RUNS / "stateful_gru_wrench_enc_20261103_154356"
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)  # noqa: E731
    run_sfa = latest(SPLIT / "ft_holeA_left_wrist", "vision_ft_gru_w1_nopose_*")           # split Vision + F/T (no pose)
    run_sfb = latest(SPLIT / "ft_holeB_head_right", "vision_ft_gru_w1_nopose_*")
    pred_a, pred_v = P(run_a), P(run_vis)
    pred_sfa, pred_sfb = P(run_sfa), P(run_sfb)
    pred_b = {m: P(r) for m, r in run_b.items()}
    ft_net, ft_scaler = sg.load_ft(run_ft)
    run_vft = RUNS / "vision_ft_gru_w1_nopose_20261102_132038"
    pred_vft = P(run_vft)
    run_fth = RUNS / "stateful_gru_wrench_enc_20261102_131654"   # per-hole F/T, 2 outputs, no pose
    fth_net, fth_scaler = sg.load_ft(run_fth)
    print("hole A:", pred_a.cameras, {m: p.cameras for m, p in pred_b.items()})

    acc = {(s, sc, m): new_acc() for s in SETUPS for sc in SCOPES for m in MODELS}
    for setup, root in SETUPS.items():
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            episode = re.match(r"(episode_\d+)_seg\d+_", clip_path.name).group(1)
            if args.episodes and episode not in args.episodes:
                continue
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)
            cache = score_cache / setup
            sa = sg.vision_scores(pred_a, run_a, raw_path, cache)
            preds = {"ft": sg.ft_scores(clip_path, raw_idx, len(raw_ts), ft_net, ft_scaler),
                     "ft_hole": sg.ft_scores(clip_path, raw_idx, len(raw_ts), fth_net, fth_scaler),
                     "vision": sg.vision_scores(pred_v, run_vis, raw_path, cache)}
            for m in HOLE_B:
                sb = sg.vision_scores(pred_b[m], run_b[m], raw_path, cache)
                preds[m] = np.stack([sa[:, 0], sb[:, 1]], axis=1)
            sfa, sfb = sg.vision_scores(pred_sfa, run_sfa, raw_path, cache), sg.vision_scores(pred_sfb, run_sfb, raw_path, cache)
            preds["split_ft"] = np.stack([sfa[:, 0], sfb[:, 1]], axis=1)   # A: left wrist + F/T, B: head + right wrist + F/T
            preds["fused_whole"] = (preds["ft"] + preds["split_head_right"].mean(axis=1, keepdims=True)) / 2   # one whole-task output
            preds["vft_3cam"] = sg.vision_scores(pred_vft, run_vft, raw_path, cache)
            for fl in (0.1, 0.3, 0.5):   # per hole: vision output, zeroed where the per-hole F/T is below the floor
                preds[f"veto_{fl}"] = preds["split_head_right"] * (preds["ft_hole"] >= fl)
            preds["fused"] = (preds["ft_hole"] + preds["split_head_right"]) / 2   # per-hole mean, whole task = mean of holes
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

    def pooled(setups):
        out = {}
        for sc in SCOPES:
            for m in MODELS:
                t = new_acc()
                for s in setups:
                    x = acc[(s, sc, m)]
                    for f in ("n", "ok", "mae", "mae_bin", "fp", "fn", "on_miss", "off_miss", "flips", "steady"):
                        t[f] += x[f]
                    for f in ("on", "off", "jit"):
                        t[f] += x[f]
                out[(sc, m)] = metric_row(t)
        return out

    rows = {k: metric_row(v) for k, v in acc.items()}
    groups = {"unshifted (both eval sets pooled)": ["eval_teleop", "eval_teleop2"],
              "grasp shifts pooled": ["x_shift", "y_shift", "z_orn_shift5", "z_orn_shift12"]}
    md = []
    for sc in SCOPES:
        cols = list(SETUPS)
        md += [f"**place_middle_cam, {sc}** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; "
               "never = no onset detected, * = some onsets missed)",
               "| Model | " + " | ".join(SETUP_NAMES[s] for s in cols) + " | " + " | ".join(groups) + " |",
               "|---|" + "---|" * (len(cols) + len(groups))]
        for m in MODELS:
            md.append(f"| {LABELS[m]} | " + " | ".join(cell(rows[(s, sc, m)]) for s in cols) + " | " +
                      " | ".join(cell(pooled(g)[(sc, m)]) for g in groups.values()) + " |")
        md.append("")
    lag_groups = {"unshifted": ["eval_teleop","eval_teleop2"], "grasp shifts": ["x_shift","y_shift","z_orn_shift5","z_orn_shift12"], "no markers": ["no_markers"]}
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
