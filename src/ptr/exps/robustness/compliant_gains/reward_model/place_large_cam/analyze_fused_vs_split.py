#!/usr/bin/env python3
"""place_large_cam: why is the per-hole (split) Vision + F/T model more robust than the single 3-camera one?

Models (retrained on training2 + training2.1, no pose, same as score_orientation_gains.py --runs-set training2.1):
    vft_3cam    Vision + F/T, 3 cameras, one model, per-hole outputs (head + both wrists + F/T, all inputs shared)
    split_ft    Vision + F/T, split: hole A = left wrist + F/T, hole B = head + F/T (two models, one output used from each)
    split_vis   Vision only, split (A: left wrist, B: head), for reference

Question: does the 3-camera model tie the two holes together (hole B output follows hole A) and fail when the two holes
are in different states? Tables (all gain cells pooled, frames inside the clips, threshold 0.85):
    1. error rate of each hole output by label state (A, B) = 00, 01, 10, 11. The disagreement states 01 (B in, A out) and
       10 (A in, B out) are where a "B follows A" shortcut fails. State 00 and 11 are the easy states.
    2. in the disagreement states (A != B): how often the two binary outputs are equal ("tied"), and how often both are right.
    3. the same by cell (hole B error rate in the disagreement states).
Usage (repo root, car_assembly env): python <this file> --out <dir> [--score-cache <dir>]
Writes <out>/why_split.md, why_split.csv and images/why_split_hole_B.png.
"""
import argparse
import csv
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

sg, fusion = so.sg, so.fusion
THRESHOLD = 0.85
REPO = so._REPO_ROOT
B = HERE
CELLS = {"demo": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2",
         "wrench2": B / "comparison_orientation_gains_wrench2/demos",
         "pose16": B / "comparison_orientation_gains_pose16/demos",
         "wrench2pose16": B / "comparison_orientation_gains_wrench2pose16/demos",
         "trans4_8": B / "comparison_orientation_gains_trans4_8/demos",
         "trans4_16": B / "comparison_orientation_gains_trans4_16/demos",
         "trans16_32": B / "comparison_orientation_gains_trans16_32/demos"}
CELL_EPS = {"demo": ["000", "001"], "trans4_8": ["002", "003"]}
MODELS = {"vft_3cam": "Vision + F/T, 3 cameras (one model)",
          "split_ft": "Vision + F/T, split (A: left wrist + F/T, B: head + F/T)",
          "split_vis": "Vision, split (A: left wrist, B: head)"}
STATES = {(0, 0): "A out, B out", (0, 1): "A out, B in", (1, 0): "A in, B out", (1, 1): "A in, B in"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "comparison_fused_vs_split")
    ap.add_argument("--score-cache", type=Path, default=HERE / "comparison_training2.1_models/scores")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    runs = REPO / "data/place_large_cam/runs_training2.1_nopose"
    split = REPO / "data/place_large_cam/runs_training2.1_camsplit"
    run_a, run_b = so.latest(split / "holeA_left_wrist"), so.latest(split / "holeB_head")
    run_sfa, run_sfb = so.latest_any(split / "ft_holeA_left_wrist"), so.latest_any(split / "ft_holeB_head")
    run_vft = runs / "vision_ft_gru_w1_nopose_20261105_164441"
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)   # noqa: E731
    pred = {"a": P(run_a), "b": P(run_b), "sfa": P(run_sfa), "sfb": P(run_sfb), "vft": P(run_vft)}

    # frames[(cell)] -> list of (labels (n,2), {model: (n,2) probs}) for the frames inside each clip
    frames = {c: [] for c in CELLS}
    for cell, root in CELLS.items():
        cache = args.score_cache / cell
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            episode = re.match(r"(episode_\d+)_seg\d+_", clip_path.name).group(1)
            if cell in CELL_EPS and episode[-3:] not in CELL_EPS[cell]:
                continue
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(int)[a:b + 1]
            sa, sb = sg.vision_scores(pred["a"], run_a, raw_path, cache), sg.vision_scores(pred["b"], run_b, raw_path, cache)
            sfa, sfb = sg.vision_scores(pred["sfa"], run_sfa, raw_path, cache), sg.vision_scores(pred["sfb"], run_sfb, raw_path, cache)
            p = {"vft_3cam": sg.vision_scores(pred["vft"], run_vft, raw_path, cache)[a:b + 1],
                 "split_ft": np.stack([sfa[:, 0], sfb[:, 1]], axis=1)[a:b + 1],
                 "split_vis": np.stack([sa[:, 0], sb[:, 1]], axis=1)[a:b + 1]}
            frames[cell].append((gt, p))

    def collect(cells):
        g = np.concatenate([gt for c in cells for gt, _ in frames[c]])
        return g, {m: np.concatenate([p[m] for c in cells for _, p in frames[c]]) >= THRESHOLD for m in MODELS}

    rows, md = [], []
    g, pb = collect(list(CELLS))
    md += ["**1. Error rate of each hole output by label state (all 7 cells pooled; frames in the clips)**", "",
           "Error = binary output (P >= 0.85) differs from the hole label. The two states where the holes differ "
           "(A out, B in / A in, B out) are the ones a 'hole B follows hole A' shortcut gets wrong.", "",
           "| Hole | Label state | Frames | " + " | ".join(MODELS.values()) + " |", "|---|---|---|" + "---|" * len(MODELS)]
    err = {}
    for hi, hn in enumerate("AB"):
        for s, sn in STATES.items():
            m_ = (g[:, 0] == s[0]) & (g[:, 1] == s[1])
            n = int(m_.sum())
            cells = []
            for m in MODELS:
                e = float((pb[m][m_, hi] != (g[m_, hi] == 1)).mean()) * 100 if n else float("nan")
                err[(hn, s, m)] = e
                cells.append(f"{e:.1f}%")
                rows.append({"table": "state_error", "hole": hn, "state": sn, "model": m, "frames": n, "error_pct": round(e, 2)})
            md.append(f"| {hn} | {sn} | {n} | " + " | ".join(cells) + " |")
    md.append("")

    md += ["**2. Frames where the holes differ in the label (A in B out, or A out B in)**", "",
           "'Tied' = the model gives the same binary output for both holes (it cannot tell them apart). "
           "'Both right' = both hole outputs match their labels.", "",
           "| Model | Frames | Tied | Both right |", "|---|---|---|---|"]
    dis = g[:, 0] != g[:, 1]
    for m, name in MODELS.items():
        tied = float((pb[m][dis, 0] == pb[m][dis, 1]).mean()) * 100
        right = float(((pb[m][dis, 0] == (g[dis, 0] == 1)) & (pb[m][dis, 1] == (g[dis, 1] == 1))).mean()) * 100
        md.append(f"| {name} | {int(dis.sum())} | {tied:.1f}% | {right:.1f}% |")
        rows.append({"table": "disagree", "model": m, "frames": int(dis.sum()), "tied_pct": round(tied, 2), "both_right_pct": round(right, 2)})
    md.append("")

    md += ["**3. Hole B error rate in the frames where the holes differ, by cell**", "",
           "| Cell | Frames | " + " | ".join(MODELS.values()) + " |", "|---|---|" + "---|" * len(MODELS)]
    for c in CELLS:
        gc, pc = collect([c])
        d = gc[:, 0] != gc[:, 1]
        e = {m: (float((pc[m][d, 1] != (gc[d, 1] == 1)).mean()) * 100 if d.any() else float("nan")) for m in MODELS}
        md.append(f"| {c} | {int(d.sum())} | " + " | ".join(f"{e[m]:.1f}%" for m in MODELS) + " |")
        for m in MODELS:
            rows.append({"table": "cell_disagree_B", "cell": c, "model": m, "frames": int(d.sum()), "error_pct": round(e[m], 2)})
    (args.out / "why_split.md").write_text("\n".join(md) + "\n")
    with open(args.out / "why_split.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # figure: hole B error by label state, 3 models
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = {"vft_3cam": "tab:purple", "split_ft": "tab:blue", "split_vis": "tab:orange"}
    for ax, hn in zip(axes, "AB"):
        xs = np.arange(len(STATES))
        for k, m in enumerate(MODELS):
            ax.bar(xs + (k - 1) * 0.27, [err[(hn, s, m)] for s in STATES], 0.27, color=colors[m], label=MODELS[m])
        ax.set_xticks(xs)
        ax.set_xticklabels([STATES[s].replace(", ", "\n") for s in STATES], fontsize=8)
        ax.set_title(f"hole {hn} output: error rate by label state")
        ax.set_ylabel("error rate, %")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "images/why_split_hole_B.png", dpi=130)
    print("\n".join(md))
    print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
