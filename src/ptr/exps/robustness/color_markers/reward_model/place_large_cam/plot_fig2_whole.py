#!/usr/bin/env python3
"""fig2 (F/T only, pose + vision GRU, pose + vision + F/T GRU) over the WHOLE raw episodes of chosen no-color demos.

Same three models and colors as plot_large_cam_fusion's fig2, but run on all raw frames (not the contact clip), so every
episode can be drawn. Ground truth = mean(A placed, B placed). Writes demos/eval_results/images/fig2_whole_<episode>.png.
Usage (repo root, car_assembly env): python <this file> --episodes episode_003 episode_004
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_whole_episodes as swe

LABELS = {"ft": ("pose + twist + F/T (no vision, single success output) [GRU]", "tab:cyan"),
          "gru": ("pose + vision (one-step, no F/T) [GRU]", "tab:orange"),
          "gru_ft": ("pose + vision (one-step) + F/T [GRU]", "tab:purple")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True)
    args = ap.parse_args()
    ft_model, ft_scaler, gru, gru_ft = swe.load_models()
    for episode in args.episodes:
        raw_path = swe.DEMOS / "raw" / f"{episode}.npz"
        n = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1).shape[0]
        gt = np.load(swe.DEMOS / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)
        pred = {"ft": swe.sgm.ft_prediction(raw_path, np.arange(n), n, ft_model, ft_scaler, use_pose=True),
                "gru": gru.score_episode(raw_path).mean(axis=1), "gru_ft": gru_ft.score_episode(raw_path).mean(axis=1)}
        swe._plot([(LABELS[k][0], pred[k], LABELS[k][1]) for k in LABELS], gt, 0, n - 1,
                  f"{episode}: modality comparison under StatefulGRU, whole raw episode, no color markers",
                  swe.RESULTS / "images" / f"fig2_whole_{episode}.png", (12, 9), 140)


if __name__ == "__main__":
    main()
