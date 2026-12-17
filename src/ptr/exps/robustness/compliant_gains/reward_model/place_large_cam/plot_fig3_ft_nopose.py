#!/usr/bin/env python3
"""
Fig 3 "ft_nopose": the F/T sensor model of place_large_cam WITH vs WITHOUT the relative pose, nothing else.

    with pose     pose + twist + F/T, single success output   (runs_training2 stateful_gru_wrench_enc_20261024_200939,
                                                               the "F/T only" arm of fig 2)
    without pose  twist + F/T, single success output          (insertion_gru.py --train-final, no --use-pose; pass it
                                                               with --ft-nopose-run)
Both are StatefulGRU models trained on the same clips (training2/dataset, 80 epochs, lr 2e-3, seed 42). The plot, the
metrics and the table use the same code as fig 2 (plot_clip_comparison._plot, plot_large_cam_fusion._accumulate,
plot_metric_tables.table_md). Ground truth is mean(A placed, B placed) from raw/holes_<episode>.npz; a frame is
positive when P >= 0.85. No vision model is used.

The figure shows the WHOLE trial (raw episode), not only its contact clip: the models are run on the full raw
episode, so the still phase (the first --hold-steps steps of zero command, default 20; 0 = none) is plotted too,
shaded grey, and the contact clip the metrics are computed on is marked by two dotted lines. The plotted curve is the
full-episode run (its GRU state starts at step 0), so inside the clip it can differ a little from the clip-only run the
main table uses; the largest difference is printed.

Writes, to --results-dir (default <eval-dir>/eval_results):
    images/fig3_ft_nopose_<episode>_<seg>.png      one per clip, 2 panels (with pose cyan, without pose RED)
    tables_fig3_ft_nopose.md                       metric table over the clip frames (2 rows), and, when
                                                   --hold-steps > 0, a second one over the WHOLE trial incl. the still phase
    images/table_fig3_ft_nopose.png                the metric bar charts (clip frames), 2 models
(the existing fig3_ft_sensor_holeAB_comparison_* files of plot_large_cam_fusion.py are a different figure and are
 not touched)

Usage (repo root, car_assembly env with the CUDA libs on LD_LIBRARY_PATH):
    python src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam/plot_fig3_ft_nopose.py \\
        --eval-dir src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam/actual \\
        --ft-nopose-run data/place_large_cam/runs_training2_nopose/stateful_gru_wrench_enc_20261031_112217
"""
import argparse
import importlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[7]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_gain_models as sgm   # noqa: E402  (load_ft, ft_prediction with use_pose, the fig2 run paths)
from src.ptr.rewards.place import plot_large_cam_fusion as fusion   # noqa: E402
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD, _plot   # noqa: E402
from src.ptr.rewards.place.plot_metric_tables import (INK, INK2, STEADY, SURFACE, _bars, _mean,   # noqa: E402
                                                      table_md)

LABEL_NOPOSE = "twist + F/T (no vision, NO relative pose, single success output) [GRU]"
NAMES = {"F/T, with pose (pose+twist+F/T)": "ft_only", "F/T, no pose (twist+F/T)": "ft_nopose"}
BAR_COLOURS = ["#1f9eb7", "#d62728"]     # the panel colours (tab:cyan-like and tab:red)


def plot_table(names: dict, acc: dict, title: str, out: Path) -> None:
    """The four metric charts (accuracy, FP, FN, lag) for the models in ``names``."""
    keys, labels, colours = list(names.values()), list(names), BAR_COLOURS[:len(names)]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6), facecolor=SURFACE)
    panels = [("Accuracy @0.85  (higher is better)", [100 * acc[k]["ok"] / acc[k]["n"] for k in keys], "{:.1f}%"),
              ("False-positive frames  (lower is better)", [acc[k]["fp"] for k in keys], "{:d}"),
              ("False-negative frames  (lower is better)", [acc[k]["fn"] for k in keys], "{:d}")]
    for ax, (ttl, vals, f) in zip(axes[:3], panels):
        _bars(ax, labels, vals, colours, lambda v, f=f: f.format(int(v) if "d" in f else v))
        ax.set_title(ttl, fontsize=10.5, color=INK, loc="left")
    axes[0].set_ylim(0, 112)
    ax, width, top = axes[3], 0.24, 1e-9
    for j, (kind, hatch) in enumerate((("on", None), ("off", "///"))):
        for i, k in enumerate(keys):
            v = _mean(acc[k][kind])
            v = 0.0 if np.isnan(v) else v
            top = max(top, v)
            x = j + (i - (len(keys) - 1) / 2) * width * 1.1
            ax.bar(x, v, width=width, color=colours[i], edgecolor=SURFACE, linewidth=2, hatch=hatch)
            miss = acc[k][f"{kind}_miss"]
            ax.text(x, v + 0.02 * max(top, 1), f"{v:.1f}" + (f"\n+{miss} miss" if miss else ""),
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["onset (GT turns on)", "offset (GT turns off)"], fontsize=9, color=INK2)
    ax.set_ylim(0, max(top, 1) * 1.45)
    ax.set_title("Lag in frames, 1 frame = 0.2 s  (lower is better)", fontsize=10.5, color=INK, loc="left")
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c9c8c2")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.yaxis.grid(True, color="#ecebe6", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colours], labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=10, labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=12, color=INK, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("->", out)


def plot_trial(arms, gt, n_raw, clip_span, hold_steps, title, out) -> None:
    """One panel per model over the whole trial: ground truth, prediction, the 0.85 threshold, the still phase
    (grey) and the contact clip (dotted lines)."""
    x = np.arange(n_raw)
    fig, axes = plt.subplots(len(arms), 1, figsize=(12, 6.5), sharex=True)
    for ax, (label, pred, color) in zip(np.atleast_1d(axes), arms):
        if hold_steps > 0:
            ax.axvspan(-0.5, hold_steps - 0.5, color="0.85", alpha=0.8,
                       label=f"still phase (zero command, steps 0-{hold_steps - 1})")
        ax.axvline(clip_span[0], color="gray", linestyle=":", linewidth=1.2, label="contact clip (metrics): start / end")
        ax.axvline(clip_span[1], color="gray", linestyle=":", linewidth=1.2)
        ax.step(x, gt, where="mid", color="tab:green", linewidth=1.8, label="ground truth mean(A placed, B placed)")
        ax.plot(x, pred, color=color, linewidth=1.4, label=label)
        ax.axhline(THRESHOLD, color="gray", linestyle="--", linewidth=1, label=f"success_prob_threshold ({THRESHOLD})")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("P(success)")
        ax.set_title(label)
        ax.legend(loc="center right", fontsize=7.5)
    axes[-1].set_xlim(-0.5, n_raw - 0.5)
    axes[-1].set_xlabel("raw episode frame index")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("->", out)


def new_acc() -> dict:
    return dict(n=0, ok=0, mae=0.0, mae_bin=0.0, fp=0, fn=0, on=[], on_miss=0, off=[], off_miss=0,
                jit=[], flips=0, steady=0)


def steady_mask(g: np.ndarray) -> np.ndarray:
    n = len(g)
    return np.array([STEADY <= i < n - STEADY and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all())
                     for i in range(n)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, required=True, help="folder with raw/ (with holes_*.npz) and dataset/")
    ap.add_argument("--ft-nopose-run", type=Path, required=True, help="F/T-only run trained without the relative pose")
    ap.add_argument("--results-dir", type=Path, default=None, help="default <eval-dir>/eval_results")
    ap.add_argument("--hold-steps", type=int, default=20,
                    help="steps of zero command at the start of a trial (the still phase), shaded in the figure; "
                         "0 for data without one (e.g. teleop demos)")
    args = ap.parse_args()

    fusion.cfg = importlib.import_module(f"src.ptr.config.{sgm.TASK}_config")
    eval_dir = args.eval_dir
    results_dir = args.results_dir or eval_dir / "eval_results"
    out_dir = results_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    nopose_dir = args.ft_nopose_run if args.ft_nopose_run.is_absolute() else _REPO_ROOT / args.ft_nopose_run
    if json.loads((nopose_dir / "config.json").read_text())["data"]["features"].get("use_pose", False):
        raise SystemExit(f"{nopose_dir}: trained WITH the relative pose; pass a no-pose run")
    ft_net, ft_scaler = sgm.load_ft(_REPO_ROOT / sgm.MODELS["ft_only"])
    np_net, np_scaler = sgm.load_ft(nopose_dir)

    acc = {k: new_acc() for k in NAMES.values()}          # over the contact-clip frames (the established protocol)
    acc_all = {k: new_acc() for k in NAMES.values()}      # over the whole trial, incl. the still phase
    for clip_path in sorted((eval_dir / "dataset").glob("episode_*_seg*_clean_contact.npz")):
        episode, seg = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name).groups()
        tag = f"{episode}_{seg}"
        raw_path = eval_dir / "raw" / f"{episode}.npz"
        raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
        n_raw = raw_ts.shape[0]
        index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
        clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
        raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
        a, b = int(raw_idx.min()), int(raw_idx.max())
        gt = np.load(eval_dir / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)
        models = {"ft_only": (ft_net, ft_scaler, True), "ft_nopose": (np_net, np_scaler, False)}
        clip_pred = {k: sgm.ft_prediction(clip_path, raw_idx, n_raw, m, s, use_pose=u) for k, (m, s, u) in models.items()}
        full_pred = {k: sgm.ft_prediction(raw_path, np.arange(n_raw), n_raw, m, s, use_pose=u)
                     for k, (m, s, u) in models.items()}
        diff = {k: float(np.nanmax(np.abs(full_pred[k][a:b + 1] - clip_pred[k][a:b + 1]))) for k in models}
        print(f"  {tag}: clip = steps {a}-{b} of {n_raw}; full-run vs clip-run inside the clip: max |diff| "
              f"{diff['ft_only']:.3f} (pose), {diff['ft_nopose']:.3f} (no pose)")
        _plot_arms = [(fusion.LABEL_FT, full_pred["ft_only"], "tab:cyan"), (LABEL_NOPOSE, full_pred["ft_nopose"], "tab:red")]
        plot_trial(_plot_arms, gt, n_raw, (a, b), args.hold_steps,
                   f"{tag}: F/T sensor model, with vs without the relative pose (StatefulGRU), whole trial",
                   out_dir / f"fig3_ft_nopose_{tag}.png")
        g_clip, g_all = gt[a:b + 1], gt
        s_clip, s_all = steady_mask(g_clip), steady_mask(g_all)
        for k in NAMES.values():
            fusion._accumulate(acc[k], clip_pred[k][a:b + 1], g_clip, s_clip)
            fusion._accumulate(acc_all[k], full_pred[k], g_all, s_all)

    md = table_md(f"Fig 3 ft_nopose: F/T sensor model with vs without relative pose (GRU), {sgm.TASK}, "
                  f"{eval_dir.name} -- over the contact-clip frames", NAMES, acc)
    if args.hold_steps > 0:
        md += ["", *table_md(f"Same, over the WHOLE trial (all raw frames, incl. the {args.hold_steps}-step still phase; "
                             f"each trial counted once per clip)", NAMES, acc_all)]
    (results_dir / "tables_fig3_ft_nopose.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    sub = f"threshold {THRESHOLD}, {acc['ft_only']['n']} frames over the clips of {eval_dir.name}"
    plot_table(NAMES, acc, f"Fig 3 ft_nopose: F/T with vs without relative pose, {sgm.TASK}; {sub}",
               out_dir / "table_fig3_ft_nopose.png")


if __name__ == "__main__":
    main()
