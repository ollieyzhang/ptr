#!/usr/bin/env python3
"""All models on the WHOLE raw episodes of the no-color-marker demos (demos/raw), one protocol for every model.

Models (trained on data/place_large_cam/episodes/training2, i.e. WITH color markers):
    F/T only            insertion_gru.py, single output        (runs_training2/stateful_gru_wrench_enc_20261024_200939)
    vision one-step     image_head.py MLP, no memory           (needs demos/eval_results/vision_head_scores)
    vision 5-step TCN   image_tcn.py                           (needs demos/eval_results/vision_tcn_scores)
    vision GRU          vision_ft_gru.py --no-use-ft           (runs_training2/vision_ft_gru_w1_noft_20261024_201304)
    vision + F/T GRU    vision_ft_gru.py                       (runs_training2/vision_ft_gru_w1_20261024_201413)
The two scripts' scores come from `image_head.py score` / `image_tcn.py score` (see score_vision_temporal.py).
Every model is run over all raw frames of every episode (no contact clips, so no episode is dropped). P is the mean
over the holes (the single output for the F/T model); the metrics are those of plot_large_cam_fusion (a frame is
positive at P >= 0.85; the target is "both holes in", i.e. mean ground truth == 1).

Writes to demos/eval_results: tables_whole_episodes.md, images/whole_<episode>.png.
Usage (repo root, car_assembly env): python <this file> [--episodes episode_003 episode_004]
(--episodes: only these; the tables get the suffix _selected)
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[7]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place import plot_large_cam_fusion as fusion
from src.ptr.rewards.place.classifier_common import FeatureScaler
from src.ptr.rewards.place.insertion_gru import _build_model
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD, _plot
from src.ptr.rewards.place.plot_metric_tables import STEADY, table_md
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

_GAINS_DIR = _REPO_ROOT / "src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam"
_spec = importlib.util.spec_from_file_location("score_gain_models", _GAINS_DIR / "score_gain_models.py")
sgm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sgm)

# PTR_EVAL_SET=markers: the same scripts on the evaluation set WITH color markers (data/place_large_cam/episodes/
# evaluation_teleop_training2); results go to ./markers_eval. Default: the no-marker demos in ./demos.
import os
if os.environ.get("PTR_EVAL_SET") == "markers":
    DEMOS = Path(__file__).resolve().parents[7] / "data/place_large_cam/episodes/evaluation_teleop_training2"
    RESULTS = Path(__file__).resolve().parent / "markers_eval"
    PLOT_EPISODES = None   # every episode
    SET_LABEL = "WITH color markers (evaluation_teleop_training2)"
else:
    DEMOS = Path(__file__).resolve().parent / "demos"
    RESULTS = DEMOS / "eval_results"
    PLOT_EPISODES = ("episode_003", "episode_004")
    SET_LABEL = "no color markers"
RUNS = _REPO_ROOT / "data/place_large_cam/runs_training2"
TCN_RUN = "image_tcn_20261102_103156"
NAMES = {"F/T only": "ft", "Vision one-step (MLP, no memory)": "head", "Vision 5-step TCN": "tcn",
         "Vision GRU": "gru", "Vision + F/T GRU": "gru_ft"}
COLORS = dict(ft="tab:cyan", head="tab:orange", tcn="tab:green", gru="tab:red", gru_ft="tab:purple")


def load_models():
    sgm.fusion.cfg = fusion.cfg
    ckpt = torch.load(RUNS / "stateful_gru_wrench_enc_20261024_200939" / "model_final.pt", map_location="cpu",
                      weights_only=False)
    ft_model = _build_model(ckpt["input_dim"], ckpt.get("output_dim", 1))
    ft_model.load_state_dict(ckpt["model_state_dict"])
    ft_model.eval()
    ft_scaler = FeatureScaler.load(RUNS / "stateful_gru_wrench_enc_20261024_200939" / "scaler.pkl")
    gru = VisionFtGruPredictor(str(RUNS / "vision_ft_gru_w1_noft_20261024_201304"), device="cpu")
    gru_ft = VisionFtGruPredictor(str(RUNS / "vision_ft_gru_w1_20261024_201413"), device="cpu")
    return ft_model, ft_scaler, gru, gru_ft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=None, metavar="EPISODE")
    args = ap.parse_args()
    suffix = "_selected" if args.episodes else ""
    ft_model, ft_scaler, gru, gru_ft = load_models()

    (RESULTS / "images").mkdir(parents=True, exist_ok=True)
    acc = {k: fusion_acc() for k in NAMES.values()}
    rows = []
    for raw_path in sorted((DEMOS / "raw").glob("episode_???.npz")):
        episode = raw_path.stem
        if args.episodes and episode not in args.episodes:
            continue
        n = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1).shape[0]
        gt = np.load(DEMOS / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)
        pred = {"ft": sgm.ft_prediction(raw_path, np.arange(n), n, ft_model, ft_scaler, use_pose=True),
                "head": np.load(RESULTS / "vision_head_scores" / f"vision_scores_{episode}.npz")["score"].mean(axis=1),
                "tcn": np.load(RESULTS / "vision_tcn_scores" /
                               f"vision_tcn_{TCN_RUN}_scores_{episode}.npz")["score"].mean(axis=1),
                "gru": gru.score_episode(raw_path).mean(axis=1),
                "gru_ft": gru_ft.score_episode(raw_path).mean(axis=1)}
        steady = np.array([STEADY <= i < n - STEADY and bool((gt[i - STEADY:i + STEADY + 1] == gt[i]).all())
                           for i in range(n)])
        row = [episode, str(n), f"{gt.mean():.2f}"]
        for k, p in pred.items():
            fusion._accumulate(acc[k], p, gt, steady)
            row.append(f"{100 * ((p >= THRESHOLD) == (gt >= 1)).mean():.0f}%")
        rows.append(row)
        _plot([(name, pred[k], COLORS[k]) for name, k in NAMES.items()], gt, 0, n - 1,
              f"{episode} (whole raw episode, no color markers)", RESULTS / "images" / f"whole_{episode}.png",
              (12, 14), 120)

    md = table_md(f"Whole raw episodes {args.episodes or '(all 5)'} of the no-color-marker demos (all models, one protocol)", NAMES, acc)
    md += ["", "Per episode (accuracy @0.85 for 'both holes in'; mean label = share of holes in at the end/average):",
           "", "| Episode | Frames | Mean label | " + " | ".join(NAMES) + " |",
           "|---|---|---|" + "---|" * len(NAMES)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (RESULTS / f"tables_whole_episodes{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def fusion_acc() -> dict:
    return dict(n=0, ok=0, mae=0.0, mae_bin=0.0, fp=0, fn=0, on=[], on_miss=0, off=[], off_miss=0,
                jit=[], flips=0, steady=0)


if __name__ == "__main__":
    main()
