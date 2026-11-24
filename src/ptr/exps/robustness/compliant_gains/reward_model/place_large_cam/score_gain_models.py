#!/usr/bin/env python3
"""
SCORE the three offline reward models on the compliant-gain robustness data of place_large_cam and COMPARE them across
the gain modes (actual, same, half, double; see replay_gain_robustness.py).

Models (fixed for place_large_cam: the three of the fig2 input-modality comparison, all StatefulGRU with the
relative pose; see MODELS below):
    ft_only    pose + twist + F/T, no vision, single success output   (insertion_gru.py)
    vision     pose + vision, no F/T                                    (vision_ft_gru.py --no-use-ft)
    vision_ft  pose + vision + F/T                                      (vision_ft_gru.py)
    ft_nopose  (optional, --ft-nopose-run RUN_DIR) twist + F/T only, NO relative pose, single output
Ground truth is mean(A placed, B placed) from raw/holes_<episode>.npz (your per-hole labels); a frame is
predicted positive when P >= 0.85 (THRESHOLD). The metrics are the ones of plot_large_cam_fusion /
plot_metric_tables: accuracy, MAE, false-positive / false-negative frames, onset / offset lag, noise.

Input, per gain setup: a folder with the same layout as data/place_large_cam/episodes/<set>/ :
    raw/episode_NNN.npz + raw/holes_episode_NNN.npz    (ripped with the camera pipeline, labelled)
    dataset/episode_NNN_segKK_clean_contact.npz        (the contact clips the F/T model reads)
    episode_kinds.json  (optional) {"episode_000": "teleop_1", ...}  written by replay_gain_robustness.py;
                        with it the tables are also split by the replayed action (teleop / rl)
By default the setups are the sub-folders of this folder that have raw/ and dataset/; or give them
with --setup NAME=PATH (repeatable; the order of the flags is the order of the tables).

Writes, to --out (default <this folder>/comparison):
    tables_gain_models.md / comparison.csv      one row per (setup, model); with kinds, also per (setup, kind, model)
    images/gain_models_bars.png                 accuracy / FP / FN frames / lag, grouped by setup
    images/<setup>/fig_<episode>_<seg>.png      the three predictions against the labels, per clip
    scores/<setup>/...npz                       cached vision-model scores (delete to recompute)

Usage (repo root, car_assembly env with the CUDA libs on LD_LIBRARY_PATH):
    python src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam/score_gain_models.py
    python .../score_gain_models.py --setup actual=<dir> --setup same=<dir>     # explicit folders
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
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD, _plot
from src.ptr.rewards.place.plot_metric_tables import STEADY, _mean
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

REWARD_MODEL_DIR = Path(__file__).resolve().parent

# the fig2 triple of each task: F/T-only (single output) run, pose+vision (no F/T) run, pose+vision+F/T run
TASK = "place_large_cam"
GAIN_ORDER = ["actual", "same", "half", "double"]   # table order of the setups
MODELS = dict(
    ft_only="data/place_large_cam/runs_training2/stateful_gru_wrench_enc_20261024_200939",
    vision="data/place_large_cam/runs_training2/vision_ft_gru_w1_noft_20261024_201304",
    vision_ft="data/place_large_cam/runs_training2/vision_ft_gru_w1_20261024_201413")
LABELS = {"ft_only": "F/T only", "vision": "Vision only", "vision_ft": "Vision + F/T"}
COLOURS = {"ft_only": "tab:cyan", "vision": "tab:orange", "vision_ft": "tab:purple"}


def discover_setups(setup_args: list[str] | None) -> dict[str, Path]:
    if setup_args:
        out = {}
        for item in setup_args:
            name, _, path = item.partition("=")
            if not path:
                raise SystemExit(f"--setup expects NAME=PATH, got '{item}'")
            out[name] = Path(path).expanduser()
        return out
    root = REWARD_MODEL_DIR
    found = {p.name: p for p in sorted(root.iterdir(), key=lambda p: (GAIN_ORDER.index(p.name) if p.name in GAIN_ORDER
                                                                      else len(GAIN_ORDER), p.name))
             if p.is_dir() and (p / "raw").is_dir() and (p / "dataset").is_dir()}
    if not found:
        raise SystemExit(f"no setup with raw/ and dataset/ under {root}; pass --setup NAME=PATH")
    return found


def load_ft(run_dir: Path):
    ckpt = torch.load(run_dir / "model_final.pt", map_location="cpu", weights_only=False)
    net = fusion._build_model(ckpt["input_dim"], ckpt.get("output_dim", 1))
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return net, FeatureScaler.load(run_dir / "scaler.pkl")


def ft_prediction(clip_path: Path, raw_idx: np.ndarray, n_raw: int, model, scaler, use_pose: bool) -> np.ndarray:
    """P(success) of an F/T model on the raw frame grid (NaN outside the clip). Same as
    plot_large_cam_fusion._ft_prediction, but with ``use_pose`` a parameter, for an F/T model trained WITHOUT the
    relative pose (its scaler / input has no pose columns)."""
    ep = load_twist_wrench_episode(
        clip_path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=use_pose,
        demonstrated_chassis_t_eef_target=fusion.cfg.RESET_DEFAULT.demonstrated_chassis_t_eef_target)
    z = scaler.transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()
    pred = np.full(n_raw, np.nan)
    pred[raw_idx] = probs.mean(axis=1)
    return pred


def vision_scores(predictor: VisionFtGruPredictor, run_dir: Path, raw_path: Path, cache_dir: Path) -> np.ndarray:
    """Mean over holes of the vision model's P(placed) per raw frame, cached on disk."""
    cache = cache_dir / f"{run_dir.name}_{raw_path.stem}.npz"
    if cache.exists():
        return np.load(cache)["score"]
    score = predictor.score_episode(raw_path).mean(axis=1)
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
            "onset_missed": m["on_miss"], "offset_missed": m["off_miss"], "noise_abs_diff": _mean(m["jit"]),
            "flips_per_100": 100 * m["flips"] / steady}


def table_lines(title: str, rows: list[tuple[str, dict]]) -> list[str]:
    lines = [f"**{title}**",
             "| Setup / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | "
             "Lag onset / offset | Noise (abs diff) | Flips per 100 steady |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows:
        miss = f" ({r['onset_missed']} onset missed)" if r["onset_missed"] else ""
        lines.append(f"| {name} | {r['frames']} | {r['accuracy_pct']:.1f}% | {r['mae']:.3f} | {r['fp_frames']} | "
                     f"{r['fn_frames']} | {r['lag_onset']:.1f} / {r['lag_offset']:.1f}{miss} | "
                     f"{r['noise_abs_diff']:.3f} | {r['flips_per_100']:.1f} |")
    return lines


def plot_bars(setups: list[str], rows: dict, path: Path, task: str) -> None:
    """Grouped bars: x = setup, one bar per model, for accuracy / FP / FN / lag."""
    panels = [("Accuracy @0.85 (%)", "accuracy_pct"), ("False-positive frames", "fp_frames"),
              ("False-negative frames", "fn_frames"), ("Onset lag (frames)", "lag_onset")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    width = 0.8 / len(LABELS)
    for ax, (title, key) in zip(axes, panels):
        for j, model in enumerate(LABELS):
            vals = [rows[(s, model)][key] for s in setups]
            bars = ax.bar(np.arange(len(setups)) + (j - (len(LABELS) - 1) / 2) * width, vals, width, color=COLOURS[model],
                          label=LABELS[model])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}" if key != "fp_frames" and
                        key != "fn_frames" else f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(np.arange(len(setups)))
        ax.set_xticklabels(setups, rotation=15, fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{task}: reward models across gain setups (threshold {THRESHOLD})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="append", default=None, metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ft-nopose-run", type=Path, default=None, metavar="RUN_DIR",
                    help="optional 4th model: an F/T-only run trained WITHOUT the relative pose "
                         "(insertion_gru.py --train-final, no --use-pose); its use_pose is read from its config.json")
    ap.add_argument("--pad", type=int, default=15, help="frames shown around each clip in the figures")
    ap.add_argument("--still-steps", type=int, default=20,
                    help="the still phase (zero command) shaded in the figures of the setups that live in this folder (the hold-then-random trials); setups given by --setup NAME=PATH from elsewhere have none")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    fusion.cfg = importlib.import_module(f"src.ptr.config.{TASK}_config")   # relative-pose target of the task
    setups = discover_setups(args.setup)
    out_dir = args.out or REWARD_MODEL_DIR / "comparison"
    runs = {k: _REPO_ROOT / v for k, v in MODELS.items()}
    ft_net, ft_scaler = load_ft(runs["ft_only"])
    predictors = {k: VisionFtGruPredictor(str(runs[k]), device=args.device) for k in ("vision", "vision_ft")}
    nopose = None
    if args.ft_nopose_run:
        nopose_dir = args.ft_nopose_run if args.ft_nopose_run.is_absolute() else _REPO_ROOT / args.ft_nopose_run
        if json.loads((nopose_dir / "config.json").read_text())["data"]["features"].get("use_pose", False):
            raise SystemExit(f"{nopose_dir}: this run was trained WITH the relative pose; pass a no-pose run")
        nopose = load_ft(nopose_dir)
        LABELS["ft_nopose"], COLOURS["ft_nopose"] = "F/T only (no pose)", "tab:red"

    acc, acc_kind, kinds_seen = {}, {}, []
    unlabelled = []
    for setup, root in setups.items():
        kinds = json.loads((root / "episode_kinds.json").read_text()) if (root / "episode_kinds.json").exists() else {}
        for model in LABELS:
            acc[(setup, model)] = new_acc()
        clips = sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz"))
        if not clips:
            raise SystemExit(f"{root / 'dataset'}: no clips")
        for clip_path in clips:
            episode, seg = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name).groups()
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            n_raw = raw_ts.shape[0]
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            lo, hi = max(0, a - args.pad), min(n_raw - 1, b + args.pad)
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)
            if not (gt > 0).any():
                unlabelled.append(f"{setup}/{episode}")
            preds = {"ft_only": ft_prediction(clip_path, raw_idx, n_raw, ft_net, ft_scaler, use_pose=True)}
            if nopose is not None:
                preds["ft_nopose"] = ft_prediction(clip_path, raw_idx, n_raw, *nopose, use_pose=False)
            for k in ("vision", "vision_ft"):
                preds[k] = vision_scores(predictors[k], runs[k], raw_path, out_dir / "scores" / setup)
            (out_dir / "images" / setup).mkdir(parents=True, exist_ok=True)
            _plot([(f"{LABELS[k]} [GRU]", preds[k], COLOURS[k]) for k in LABELS], gt, lo, hi,
                  f"{setup} / {episode}_{seg}" + (f" ({kinds[episode]})" if episode in kinds else ""),
                  out_dir / "images" / setup / f"fig_{episode}_{seg}.png", (12, 9), 140,
                  still=(0, args.still_steps - 1) if args.still_steps > 0 and root.resolve().parent == REWARD_MODEL_DIR else None)
            g = gt[a:b + 1]
            n = len(g)
            steady = np.array([STEADY <= i < n - STEADY and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all())
                               for i in range(n)])
            kind = kinds.get(episode)
            for k in LABELS:
                fusion._accumulate(acc[(setup, k)], preds[k][a:b + 1], g, steady)
                if kind:
                    acc_kind.setdefault((setup, kind, k), new_acc())
                    fusion._accumulate(acc_kind[(setup, kind, k)], preds[k][a:b + 1], g, steady)
                    if kind not in kinds_seen:
                        kinds_seen.append(kind)

    rows = {key: metric_row(m) for key, m in acc.items()}
    md = table_lines(f"{TASK}: reward models per gain setup (all clips of the setup)",
                     [(f"{s} / {LABELS[k]}", rows[(s, k)]) for s in setups for k in LABELS])
    csv_rows = [{"setup": s, "kind": "all", "model": k, **rows[(s, k)]} for s in setups for k in LABELS]
    if acc_kind:
        krows = {key: metric_row(m) for key, m in acc_kind.items()}
        md += ["", *table_lines(f"{TASK}: per gain setup and replayed action",
                                [(f"{s} / {kd} / {LABELS[k]}", krows[(s, kd, k)])
                                 for s in setups for kd in kinds_seen for k in LABELS if (s, kd, k) in krows])]
        csv_rows += [{"setup": s, "kind": kd, "model": k, **krows[(s, kd, k)]}
                     for s in setups for kd in kinds_seen for k in LABELS if (s, kd, k) in krows]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables_gain_models.md").write_text("\n".join(md) + "\n")
    with open(out_dir / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    plot_bars(list(setups), rows, out_dir / "images" / "gain_models_bars.png", TASK)
    print("\n".join(md))
    if unlabelled:
        print(f"[warn] no hole label at all (nothing seated, or keyboard_labeling was off): {', '.join(unlabelled)}")
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
