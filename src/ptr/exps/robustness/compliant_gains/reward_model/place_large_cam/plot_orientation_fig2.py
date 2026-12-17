#!/usr/bin/env python3
"""fig2-style plots of the four current reward models on gain-cell demos, to check the hole labels by eye.

Per episode, two figures (frames = the contact clip(s) +- --pad raw frames, as in the fig2 figures):
    fig2_whole_<cell>_<episode>.png   one panel per model, whole-task P (mean of the hole outputs; the F/T whole-task
                                      model has one output) against the label mean(A placed, B placed), threshold 0.85
    fig2_holes_<cell>_<episode>.png   one panel per per-hole model: P(A) blue and P(B) red against the labels of hole A
                                      (blue, thick) and hole B (red, thick). Shading: FP = P >= 0.85 while that hole's
                                      label is 0 (red), FN = P < 0.85 while the label is 1 (orange); a quick visual
                                      check, the scorer's own counts use its steady-state rules and can differ a little.
Models: F/T whole-task output, F/T per-hole outputs, split vision (A: left wrist, B: head), Vision + F/T (3 cameras);
all no relative pose (same runs as score_orientation_gains.py).

Usage (repo root, car_assembly env):
    python <this file> --cell pose16=<dir with raw/ dataset/> [--cell wrench2=<dir> ...] --out <dir>
Writes <out>/images/*.png. Vision scores are read from / written to --score-cache/<cell>/ (shared with the scorer).
"""
import argparse
import importlib
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_orientation_gains as so   # noqa: E402

sg, fusion, THRESHOLD = so.sg, so.fusion, 0.85


def shade_errors(ax, x, p, g):
    bad_fp, bad_fn = (p >= THRESHOLD) & (g == 0), (p < THRESHOLD) & (g == 1)
    for mask, color in ((bad_fp, "red"), (bad_fn, "orange")):
        for i in np.flatnonzero(mask & ~np.isnan(p)):
            ax.axvspan(x[i] - 0.5, x[i] + 0.5, color=color, alpha=0.18, linewidth=0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--score-cache", type=Path, default=None)
    ap.add_argument("--pad", type=int, default=15)
    ap.add_argument("--episodes", nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cells = {c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in args.cell}
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    cache_root = args.score_cache or args.out / "scores"
    img = args.out / "images"
    img.mkdir(parents=True, exist_ok=True)

    run_a, run_b = so.latest(so.SPLIT / "holeA_left_wrist"), so.latest(so.SPLIT / "holeB_head")
    run_vft = so.RUNS / "vision_ft_gru_w1_nopose_20261102_113939"
    run_ft, run_fth = so.RUNS / "stateful_gru_wrench_enc_20261031_112217", so.RUNS / "stateful_gru_wrench_enc_20261102_113607"
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)  # noqa: E731
    pred_a, pred_b, pred_vft = P(run_a), P(run_b), P(run_vft)
    ft_net, ft_scaler = sg.load_ft(run_ft)
    fth_net, fth_scaler = sg.load_ft(run_fth)

    for cell, root in cells.items():
        clips = {}
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            clips.setdefault(re.match(r"(episode_\d+)_seg\d+_", clip_path.name).group(1), []).append(clip_path)
        for episode, clip_paths in clips.items():
            if args.episodes and episode not in args.episodes:
                continue
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            n = len(raw_ts)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            ft = np.full((n, 1), np.nan)
            fth = np.full((n, 2), np.nan)
            lo, hi = n, 0
            for cp in clip_paths:
                clip_ts = np.load(cp, allow_pickle=True)["timestamp"].reshape(-1)
                raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
                lo, hi = min(lo, int(raw_idx.min())), max(hi, int(raw_idx.max()))
                ft_c, fth_c = (sg.ft_scores(cp, raw_idx, n, ft_net, ft_scaler),
                               sg.ft_scores(cp, raw_idx, n, fth_net, fth_scaler))
                ft[raw_idx], fth[raw_idx] = ft_c[raw_idx], fth_c[raw_idx]
            lo, hi = max(0, lo - args.pad), min(n - 1, hi + args.pad)
            cache = cache_root / cell
            sa, sb = sg.vision_scores(pred_a, run_a, raw_path, cache), sg.vision_scores(pred_b, run_b, raw_path, cache)
            vis = np.stack([sa[:, 0], sb[:, 1]], axis=1)
            vft = sg.vision_scores(pred_vft, run_vft, raw_path, cache)
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)
            x = np.arange(lo, hi + 1)
            sl = slice(lo, hi + 1)

            # figure 1: whole task, the fig2 layout
            arms = [("F/T, whole-task output [GRU]", ft[:, 0], "tab:cyan"),
                    ("F/T, per-hole outputs, mean of A and B [GRU]", fth.mean(axis=1), "tab:green"),
                    ("Vision, split (A: left wrist, B: head), mean of A and B [GRU]", vis.mean(axis=1), "tab:orange"),
                    ("Vision + F/T, 3 cameras, mean of A and B [GRU]", vft.mean(axis=1), "tab:purple")]
            fig, axes = plt.subplots(len(arms), 1, figsize=(12, 10), sharex=True)
            for ax, (label, p, color) in zip(axes, arms):
                ax.step(x, gt.mean(axis=1)[sl], where="mid", color="tab:green" if color != "tab:green" else "k",
                        linewidth=1.8, label="label mean(A placed, B placed)")
                ax.plot(x, p[sl], color=color, linewidth=1.4, label=label)
                ax.axhline(THRESHOLD, color="gray", linestyle="--", linewidth=1, label=f"threshold ({THRESHOLD})")
                ax.set_ylim(-0.05, 1.05)
                ax.set_ylabel("P(success)")
                ax.set_title(label, fontsize=10)
                ax.legend(loc="upper left", fontsize=7)
            axes[-1].set_xlim(lo, hi)
            axes[-1].set_xlabel("raw episode frame index")
            fig.suptitle(f"{cell} / {episode}: four reward models, whole task", fontsize=11)
            fig.tight_layout()
            out1 = img / f"fig2_whole_{cell}_{episode}.png"
            fig.savefig(out1, dpi=130)
            plt.close(fig)

            # figure 2: per hole
            arms = [("F/T, per-hole outputs", fth), ("Vision, split (A: left wrist, B: head)", vis),
                    ("Vision + F/T, 3 cameras (per-hole outputs)", vft)]
            fig, axes = plt.subplots(len(arms), 1, figsize=(12, 8), sharex=True)
            for ax, (label, p) in zip(axes, arms):
                for j, (name, color) in enumerate((("A", "tab:blue"), ("B", "tab:red"))):
                    ax.step(x, gt[:, j][sl], where="mid", color=color, linewidth=3.0, alpha=0.30, label=f"label hole {name}")
                    ax.plot(x, p[:, j][sl], color=color, linewidth=1.3, label=f"P hole {name}")
                    shade_errors(ax, x, p[:, j][sl], gt[:, j][sl])
                ax.axhline(THRESHOLD, color="gray", linestyle="--", linewidth=1)
                ax.set_ylim(-0.05, 1.05)
                ax.set_ylabel("P(placed)")
                ax.set_title(label, fontsize=10)
                ax.legend(loc="upper left", fontsize=7, ncol=4)
            axes[-1].set_xlim(lo, hi)
            axes[-1].set_xlabel("raw episode frame index   (red shade: FP, orange shade: FN)")
            fig.suptitle(f"{cell} / {episode}: per-hole outputs against the hole labels", fontsize=11)
            fig.tight_layout()
            out2 = img / f"fig2_holes_{cell}_{episode}.png"
            fig.savefig(out2, dpi=130)
            plt.close(fig)
            print("->", out1, out2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
