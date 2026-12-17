#!/usr/bin/env python3
"""Does temporal awareness help the vision-only reward models on the no-color-marker demos?

The three models (all trained on data/place_large_cam/episodes/training2, with color markers, same cameras / ROIs /
jitter / pose, NO F/T):
    one-step   image_head.py   stateless per-frame MLP                      (runs_training2/image_head_onestep_*)
    5-step TCN image_tcn.py    causal TCN over the last 5 frames            (runs_training2/image_tcn_*)
    GRU        vision_ft_gru.py --no-use-ft, 1 frame per tick, GRU memory   (runs_training2/vision_ft_gru_w1_noft_*)
Each is scored on the WHOLE raw episodes of demos/raw (not only the contact clips) against the per-hole labels in
raw/holes_<episode>.npz. Scores of the first two come from `image_head.py score` / `image_tcn.py score`
(demos/eval_results/vision_head_scores, vision_tcn_scores); the GRU is scored here.

Writes to demos/eval_results: tables_vision_temporal.md, images/vision_temporal_<episode>.png.
Usage (repo root, car_assembly env): python <this file>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[7]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD, _plot
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

DEMOS = Path(__file__).resolve().parent / "demos"
RUNS = _REPO_ROOT / "data/place_large_cam/runs_training2"
HEAD_RUN = "image_head_onestep_20261102_103100"
TCN_RUN = "image_tcn_20261102_103156"
GRU_RUN = "vision_ft_gru_w1_noft_20261024_201304"
RESULTS = DEMOS / "eval_results"
MODELS = [("one-step MLP (no memory)", "tab:orange"), ("5-step TCN", "tab:green"), ("GRU (1 frame / tick)", "tab:purple")]


def hole_scores(episode: str, gru: VisionFtGruPredictor) -> list[np.ndarray]:
    """(T, 2) per-hole P(placed) of the three models for one raw episode."""
    head = np.load(RESULTS / "vision_head_scores" / f"vision_scores_{episode}.npz")["score"]
    tcn = np.load(RESULTS / "vision_tcn_scores" / f"vision_tcn_{TCN_RUN}_scores_{episode}.npz")["score"]
    return [head, tcn, gru.score_episode(DEMOS / "raw" / f"{episode}.npz")]


def main() -> None:
    gru = VisionFtGruPredictor(str(RUNS / GRU_RUN), device="cpu")
    episodes = sorted(p.stem for p in (DEMOS / "raw").glob("episode_???.npz"))
    (RESULTS / "images").mkdir(parents=True, exist_ok=True)
    acc = [dict(n=0, ok=0, fp=0, fn=0, flips=0, steady=0, mae=0.0) for _ in MODELS]
    per_episode = []
    for episode in episodes:
        gt = np.load(DEMOS / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)   # (T, 2)
        scores = hole_scores(episode, gru)
        n = len(gt)
        row = [episode, "".join("AB"[k] for k in range(2) if gt[:, k].max() > 0) or "none",
               f"{int(gt.max(axis=1).sum())}"]
        for m, s in enumerate(scores):
            pos, y = s >= THRESHOLD, gt >= 1
            acc[m]["n"] += y.size
            acc[m]["ok"] += int((pos == y).sum())
            acc[m]["fp"] += int((pos & ~y).sum())
            acc[m]["fn"] += int((~pos & y).sum())
            acc[m]["mae"] += float(np.abs(s - gt).sum())
            acc[m]["flips"] += int((pos[1:] != pos[:-1]).sum())
            acc[m]["steady"] += y.size - 2
            row.append(f"{(pos == y).mean() * 100:.0f}%")
        per_episode.append(row)
        _plot([(f"{name} -- mean P(hole A, B)", s.mean(axis=1), color) for (name, color), s in zip(MODELS, scores)],
              gt.mean(axis=1), 0, n - 1, f"{episode} (whole raw episode, no color markers): vision-only models",
              RESULTS / "images" / f"vision_temporal_{episode}.png", (12, 9), 140)

    lines = ["**Vision-only models on the no-color-marker demos, whole raw episodes, per-hole accuracy @0.85**", "",
             "| Model | Hole-frames | Accuracy | MAE vs label | FP | FN | Threshold flips per 100 hole-frames |",
             "|---|---|---|---|---|---|---|"]
    for (name, _), a in zip(MODELS, acc):
        lines.append(f"| {name} | {a['n']} | {a['ok'] / a['n'] * 100:.1f}% | {a['mae'] / a['n']:.3f} | {a['fp']} | "
                     f"{a['fn']} | {a['flips'] / a['steady'] * 100:.1f} |")
    lines += ["", "Per episode (accuracy; holes inserted at some point = labeled A/B; frames with a hole in):", "",
              "| Episode | Holes labeled | Frames with a hole in | one-step MLP | 5-step TCN | GRU |", "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in per_episode]
    (RESULTS / "tables_vision_temporal.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
