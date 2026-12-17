#!/usr/bin/env python3
"""
fig2-style (input-modality comparison) figures + metric table for EACH grasping-pose shift of place_middle_cam, in the
format of plot_large_cam_fusion.py: one figure per clip with the three models (F/T, vision, vision + F/T) against the
ground truth mean(A placed, B placed) and the 0.85 threshold.

The models are the three NO-relative-pose, per-hole ones of score_grasp_pose_models.py (P = mean of holes A and B).
Vision scores are read from the cache of that script (comparison_nopose/scores/<setup>/), so run it first.

Writes, per setup, to <setup>/demos/eval_results/:
    images/fig2_fusion_comparison_<episode>_<seg>.png   one per clip
    tables_fig2.md                                      metric table over the clips of the setup

Usage (repo root):
    PYTHONPATH=. .venv/bin/python src/ptr/exps/robustness/grasping_pose/reward_model/place_middle_cam/plot_grasp_pose_fig2.py
"""
import importlib
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_grasp_pose_models as sg   # noqa: E402  (models, loaders, metrics)
from score_grasp_pose_models import fusion, THRESHOLD, STEADY  # noqa: E402
from src.ptr.rewards.place.plot_clip_comparison import _plot   # noqa: E402

TITLE = {"ft_nopose": "twist + F/T (no vision, NO relative pose, single success output) [GRU]",
         "vision_nopose": "vision (one-step, no F/T, NO relative pose) [GRU]",
         "vision_ft_nopose": "vision (one-step) + F/T (NO relative pose) [GRU]"}


def main() -> int:
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    runs = {k: sg._REPO_ROOT / v for k, v in sg.MODELS.items()}
    ft_net, ft_scaler = sg.load_ft(runs["ft_nopose"])
    cache = sg.HERE / "comparison_nopose" / "scores"
    for setup in sg.SETUP_ORDER:
        root = sg.HERE / setup / "demos"
        res = root / "eval_results"
        (res / "images").mkdir(parents=True, exist_ok=True)
        acc = {k: sg.new_acc() for k in sg.LABELS}
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            episode, seg = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name).groups()
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            n_raw = raw_ts.shape[0]
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            lo, hi = max(0, a - 15), min(n_raw - 1, b + 15)
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)
            preds = {"ft_nopose": sg.ft_scores(clip_path, raw_idx, n_raw, ft_net, ft_scaler).mean(axis=1)}
            for k in ("vision_nopose", "vision_ft_nopose"):
                f = cache / setup / f"{runs[k].name}_{episode}.npz"
                if not f.exists():
                    raise SystemExit(f"{f} missing: run score_grasp_pose_models.py first")
                preds[k] = np.load(f)["score"].mean(axis=1)
            tag = f"{episode}_{seg}"
            _plot([(TITLE[k], preds[k], sg.COLOURS[k]) for k in sg.LABELS], gt, lo, hi,
                  f"{setup} / {tag}: modality comparison under StatefulGRU (relative pose NOT used)",
                  res / "images" / f"fig2_fusion_comparison_{tag}.png", (12, 9), 140)
            g = gt[a:b + 1]
            n = len(g)
            steady = np.array([STEADY <= i < n - STEADY and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all())
                               for i in range(n)])
            for k in sg.LABELS:
                fusion._accumulate(acc[k], preds[k][a:b + 1], g, steady)
        md = sg.table_lines(f"{sg.TASK} / {setup}: input-modality comparison (no relative pose)",
                            [(sg.LABELS[k], sg.metric_row(acc[k])) for k in sg.LABELS])
        (res / "tables_fig2.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
