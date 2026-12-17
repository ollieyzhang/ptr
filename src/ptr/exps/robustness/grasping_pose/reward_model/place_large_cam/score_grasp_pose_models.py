#!/usr/bin/env python3
"""
SCORE the three NO-relative-pose reward models of place_large_cam on the grasping-pose teleop demos (y_shift, xy_shift,
z_orn_shift5, z_orn_shift12; see note.md) and report the accuracy PER HOLE (A, B) and for the WHOLE task.

Models (all StatefulGRU, all trained WITHOUT the relative pose; F/T: ONE whole-task output, vision: per-hole outputs A/B; data/place_large_cam/
runs_training_nopose/):
    ft_nopose         twist + F/T, single whole-task output (insertion_gru.py --train-final); no hole A/B rows
    vision_nopose     vision only                (vision_ft_gru.py --no-use-ft)
    vision_ft_nopose  vision + F/T               (vision_ft_gru.py)
Ground truth: raw/holes_<episode>.npz hole_filled (your per-hole labels). Per hole, the label of that hole is compared
with that hole's output. Whole task = the convention of the other tables (plot_large_cam_fusion._accumulate): GT is the
mean of the two holes (positive only when both are in), the prediction is the mean of the two outputs. A frame is
predicted positive when P >= 0.85 (THRESHOLD). Metrics: accuracy, MAE, false-positive / false-negative frames,
onset / offset lag, noise (same as the other reward-model tables).

Each setup is a sub-folder with demos/raw (ripped + labelled) and demos/dataset (the contact clips the F/T model reads).
Frames are those of the contact clips (plus --pad frames in the figures).

Writes, to --out (default <this folder>/comparison_nopose):
    tables_grasp_pose_models.md / comparison.csv   rows: (setup, scope, model); scope = hole A / hole B / whole task
    images/grasp_pose_bars.png                     accuracy / FP / FN / onset lag, whole task, grouped by setup
    images/<setup>/fig_<episode>_<seg>.png         the three models vs the labels, hole A / hole B / whole task
    scores/<setup>/...npz                          cached vision scores (delete to recompute)

Usage (repo root):
    PYTHONPATH=. .venv/bin/python src/ptr/exps/robustness/grasping_pose/reward_model/place_large_cam/score_grasp_pose_models.py
"""
import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[7]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place import plot_large_cam_fusion as fusion
from src.ptr.rewards.place.classifier_common import (FeatureScaler, causal_highpass_wrench,
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD
from src.ptr.rewards.place.plot_metric_tables import STEADY, _mean
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

HERE = Path(__file__).resolve().parent
TASK = "place_large_cam"
SETUP_ORDER = ["y_shift", "xy_shift", "z_orn_shift5", "z_orn_shift12"]
RUNS = "data/place_large_cam/runs_training2_nopose/"
MODELS = dict(ft_nopose=RUNS + "stateful_gru_wrench_enc_20261031_112217",
              vision_nopose=RUNS + "vision_ft_gru_w1_noft_nopose_20261102_114110",
              vision_ft_nopose=RUNS + "vision_ft_gru_w1_nopose_20261102_113939")
LABELS = {"ft_nopose": "F/T (no pose)", "vision_nopose": "Vision (no pose)", "vision_ft_nopose": "Vision + F/T (no pose)"}
COLOURS = {"ft_nopose": "tab:cyan", "vision_nopose": "tab:orange", "vision_ft_nopose": "tab:purple"}
SCOPES = ["hole A", "hole B", "whole task"]


def load_ft(run_dir: Path):
    ckpt = torch.load(run_dir / "model_final.pt", map_location="cpu", weights_only=False)
    net = fusion._build_model(ckpt["input_dim"], ckpt.get("output_dim", 1))
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, FeatureScaler.load(run_dir / "scaler.pkl")


def ft_scores(clip_path: Path, raw_idx: np.ndarray, n_raw: int, model, scaler) -> np.ndarray:
    """(n_raw, 2) per-hole P(placed) of the no-pose F/T model, NaN outside the clip."""
    ep = load_twist_wrench_episode(
        clip_path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=False,
        demonstrated_chassis_t_eef_target=fusion.cfg.RESET_DEFAULT.demonstrated_chassis_t_eef_target)
    z = scaler.transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()
    pred = np.full((n_raw, probs.shape[1]), np.nan)
    pred[raw_idx] = probs
    return pred


def vision_scores(predictor: VisionFtGruPredictor, run_dir: Path, raw_path: Path, cache_dir: Path) -> np.ndarray:
    cache = cache_dir / f"{run_dir.name}_{raw_path.stem}.npz"
    if cache.exists():
        return np.load(cache)["score"]
    score = predictor.score_episode(raw_path)   # (T, 2)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, score=score)
    return score


def new_acc() -> dict:
    return dict(n=0, ok=0, mae=0.0, mae_bin=0.0, fp=0, fn=0, on=[], on_miss=0, off=[], off_miss=0,
                jit=[], flips=0, steady=0)


def metric_row(m: dict) -> dict:
    n, steady = max(m["n"], 1), max(m["steady"], 1)
    return {"frames": m["n"], "accuracy_pct": 100 * m["ok"] / n, "mae": m["mae"] / n, "fp_frames": m["fp"],
            "fn_frames": m["fn"], "lag_onset": _mean(m["on"]), "lag_offset": _mean(m["off"]),
            "lag_avg": _mean(m["on"] + m["off"]), "onset_missed": m["on_miss"], "offset_missed": m["off_miss"], "noise_abs_diff": _mean(m["jit"]),
            "flips_per_100": 100 * m["flips"] / steady}


def table_lines(title: str, rows: list[tuple[str, dict]]) -> list[str]:
    lines = [f"**{title}**",
             "| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | "
             "Lag onset / offset | Noise (abs diff) | Flips per 100 steady |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows:
        if r["frames"] == 0:
            lines.append(f"| {name} | - | - | - | - | - | - | - | - |")
            continue
        miss = f" ({r['onset_missed']} onset missed)" if r["onset_missed"] else ""
        lines.append(f"| {name} | {r['frames']} | {r['accuracy_pct']:.1f}% | {r['mae']:.3f} | {r['fp_frames']} | "
                     f"{r['fn_frames']} | {r['lag_onset']:.1f} / {r['lag_offset']:.1f}{miss} | "
                     f"{r['noise_abs_diff']:.3f} | {r['flips_per_100']:.1f} |")
    return lines


SHIFT_NAMES = {"y_shift": "y (25.5 mm)", "xy_shift": "xy (33.1 mm)", "z_orn_shift5": "z_orn 7.34 deg",
               "z_orn_shift12": "z_orn 10.23 deg"}


def shift_tables(setups: list[str], rows: dict) -> list[str]:
    """One table per scope: rows = modality, columns = shift; cell = accuracy | FP | FN | lag (onset/offset)."""
    out = []
    for scope in SCOPES:
        out += [f"**{TASK}, no-pose reward models: {scope}** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)",
                "| Modality | " + " | ".join(SHIFT_NAMES.get(s, s) for s in setups) + " |",
                "|---|" + "---|" * len(setups)]
        for k in LABELS:
            cells = []
            for s in setups:
                r = rows[(s, scope, k)]
                if r["frames"] == 0:
                    cells.append("-")
                    continue
                miss = "*" if r["onset_missed"] else ""
                lag = "never" if np.isnan(r["lag_onset"]) else f"{r['lag_onset']:.1f}"
                cells.append(f"{r['accuracy_pct']:.1f}%, {r['fp_frames']}, {r['fn_frames']}, {lag}{miss}")
            out.append(f"| {LABELS[k]} | " + " | ".join(cells) + " |")
        out += ["", "(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)", ""]
    return out


def plot_bars(setups: list[str], rows: dict, path: Path) -> None:
    panels = [("Accuracy @0.85 (%)", "accuracy_pct"), ("False-positive frames", "fp_frames"),
              ("False-negative frames", "fn_frames"), ("Onset lag (frames)", "lag_onset")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    width = 0.8 / len(LABELS)
    for ax, (title, key) in zip(axes, panels):
        for j, model in enumerate(LABELS):
            vals = [rows[(s, "whole task", model)][key] for s in setups]
            bars = ax.bar(np.arange(len(setups)) + (j - 1) * width, vals, width, color=COLOURS[model],
                          label=LABELS[model])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                        f"{v:.1f}" if key in ("accuracy_pct", "lag_onset") else f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(np.arange(len(setups)))
        ax.set_xticklabels(setups, rotation=15, fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{TASK}: no-pose reward models on grasping-pose demos, whole task (threshold {THRESHOLD})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_clip(preds: dict, gt: np.ndarray, lo: int, hi: int, title: str, path: Path) -> None:
    """3 panels (hole A, hole B, whole task): labels (black) and the three models."""
    x = np.arange(lo, hi + 1)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, (scope, g, pick) in zip(axes, [
            ("hole A", gt[:, 0], lambda p: p[:, 0]), ("hole B", gt[:, 1], lambda p: p[:, 1]),
            ("whole task (mean of holes)", gt.mean(axis=1), lambda p: p.mean(axis=1))]):
        ax.plot(x, g[lo:hi + 1], color="k", lw=2, label="label")
        for k, p in preds.items():
            if p.shape[1] == 1 and not scope.startswith("whole"):
                continue
            ax.plot(x, pick(p)[lo:hi + 1], color=COLOURS[k], lw=1.3, label=LABELS[k])
        ax.axhline(THRESHOLD, color="grey", ls=":", lw=1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(scope)
    axes[0].legend(fontsize=8, loc="center left")
    axes[-1].set_xlabel("raw frame")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "comparison_nopose")
    ap.add_argument("--pad", type=int, default=15, help="frames shown around each clip in the figures")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--extra-setup", action="append", default=[], metavar="NAME=DIR",
                    help="score one more folder with raw/ and dataset/ directly in it (e.g. an unshifted evaluation "
                         "set, as a sanity baseline); repeatable")
    ap.add_argument("--only-extra", action="store_true", help="score only the --extra-setup folders")
    args = ap.parse_args()

    fusion.cfg = importlib.import_module(f"src.ptr.config.{TASK}_config")
    setups = {n: HERE / n / "demos" for n in SETUP_ORDER if (HERE / n / "demos" / "dataset").is_dir()}
    if args.only_extra:
        setups = {}
    for item in args.extra_setup:
        name, _, path = item.partition("=")
        setups[name] = Path(path).expanduser()
    out_dir = args.out
    runs = {k: _REPO_ROOT / v for k, v in MODELS.items()}
    for k, r in runs.items():
        cfg = json.loads((r / "config.json").read_text())
        use_pose = cfg.get("use_pose", cfg.get("data", {}).get("features", {}).get("use_pose"))
        if use_pose:
            raise SystemExit(f"{r}: trained WITH the relative pose")
    ft_net, ft_scaler = load_ft(runs["ft_nopose"])
    predictors = {k: VisionFtGruPredictor(str(runs[k]), device=args.device)
                  for k in ("vision_nopose", "vision_ft_nopose")}

    acc = {}
    for setup, root in setups.items():
        for scope in SCOPES:
            for model in LABELS:
                acc[(setup, scope, model)] = new_acc()
        clips = sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz"))
        for clip_path in clips:
            episode, seg = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name).groups()
            raw_path = root / "raw" / f"{episode}.npz"
            n_raw = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1).shape[0]
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)   # (T, 2)
            preds = {"ft_nopose": ft_scores(clip_path, raw_idx, n_raw, ft_net, ft_scaler)}
            for k in ("vision_nopose", "vision_ft_nopose"):
                preds[k] = vision_scores(predictors[k], runs[k], raw_path, out_dir / "scores" / setup)
            lo, hi = max(0, a - args.pad), min(n_raw - 1, b + args.pad)
            plot_clip(preds, gt, lo, hi, f"{setup} / {episode}_{seg}", out_dir / "images" / setup /
                      f"fig_{episode}_{seg}.png")
            views = {"hole A": (gt[:, 0], lambda p: p[:, 0]), "hole B": (gt[:, 1], lambda p: p[:, 1]),
                     "whole task": (gt.mean(axis=1), lambda p: p.mean(axis=1))}
            for scope, (g_all, pick) in views.items():
                g = g_all[a:b + 1]
                n = len(g)
                steady = np.array([STEADY <= i < n - STEADY and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all())
                                   for i in range(n)])
                for k in LABELS:
                    if scope != "whole task" and preds[k].shape[1] == 1:
                        continue   # single whole-task output: no per-hole prediction
                    fusion._accumulate(acc[(setup, scope, k)], pick(preds[k])[a:b + 1], g, steady)

    rows = {key: metric_row(m) for key, m in acc.items()}
    md = []
    for scope in SCOPES:
        md += table_lines(f"{TASK}, no-pose reward models, grasping-pose demos: {scope}",
                          [(f"{s} / {LABELS[k]}", rows[(s, scope, k)]) for s in setups for k in LABELS]) + [""]
    # all setups pooled
    for scope in SCOPES:
        pooled = {k: new_acc() for k in LABELS}
        for (s, sc, k), m in acc.items():
            if sc == scope:
                for f in ("n", "ok", "mae", "mae_bin", "fp", "fn", "on_miss", "off_miss", "flips", "steady"):
                    pooled[k][f] += m[f]
                for f in ("on", "off", "jit"):
                    pooled[k][f] += m[f]
        md += table_lines(f"All setups pooled: {scope}", [(LABELS[k], metric_row(pooled[k])) for k in LABELS]) + [""]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables_by_shift.md").write_text("\n".join(shift_tables(list(setups), rows)) + "\n")
    (out_dir / "tables_grasp_pose_models.md").write_text("\n".join(md) + "\n")
    with open(out_dir / "comparison.csv", "w", newline="") as f:
        csv_rows = [{"setup": s, "scope": sc, "model": k, **rows[(s, sc, k)]} for (s, sc, k) in rows]
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    plot_bars(list(setups), rows, out_dir / "images" / "grasp_pose_bars.png")
    print("\n".join(shift_tables(list(setups), rows)))
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
