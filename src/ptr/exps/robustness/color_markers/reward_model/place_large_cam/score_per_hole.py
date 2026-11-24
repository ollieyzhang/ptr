#!/usr/bin/env python3
"""Per-hole insertion accuracy of the models on the WHOLE raw episodes of the no-color-marker demos (demos/raw).

All models here have one output per hole (A, B); a hole is predicted inserted when its P >= 0.85 (THRESHOLD) and is
compared with that hole's label in raw/holes_<episode>.npz (hole_filled column A / B). The single-output F/T model of
fig2 cannot be used, so the F/T model is the per-hole one (insertion_gru.py --per-hole, runs_training2/
stateful_gru_wrench_enc_20261024_201122). Vision scores come from `image_head.py score` / `image_tcn.py score`
(see score_vision_temporal.py).

Writes to demos/eval_results: tables_per_hole.md (+ _selected with --episodes), images/whole_<episode>_holeA.png and _holeB.png (five models stacked, like whole_<episode>.png).
Usage (repo root, car_assembly env): python <this file> [--episodes episode_003 episode_004]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_whole_episodes as swe
from src.ptr.rewards.place.classifier_common import (FeatureScaler, causal_highpass_wrench,
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _build_model
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD

FT_HOLE_RUN = swe.RUNS / "stateful_gru_wrench_enc_20261024_201122"
NAMES = {"F/T per-hole GRU": "ft", "Vision one-step (MLP)": "head", "Vision 5-step TCN": "tcn", "Vision GRU": "gru",
         "Vision + F/T GRU": "gru_ft"}
HOLES = "AB"


def ft_hole_scores(raw_path: Path, model, scaler) -> np.ndarray:
    ep = load_twist_wrench_episode(
        raw_path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=True,
        demonstrated_chassis_t_eef_target=swe.fusion.cfg.RESET_DEFAULT.demonstrated_chassis_t_eef_target)
    z = scaler.transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=None, metavar="EPISODE")
    args = ap.parse_args()
    suffix = "_selected" if args.episodes else ""
    _, _, gru, gru_ft = swe.load_models()
    ckpt = torch.load(FT_HOLE_RUN / "model_final.pt", map_location="cpu", weights_only=False)
    assert ckpt.get("output_dim", 1) == 2, "expected the per-hole F/T model"
    ft = _build_model(ckpt["input_dim"], 2)
    ft.load_state_dict(ckpt["model_state_dict"])
    ft.eval()
    scaler = FeatureScaler.load(FT_HOLE_RUN / "scaler.pkl")

    acc = {k: {h: dict(n=0, ok=0, fp=0, fn=0, pos=0) for h in HOLES} for k in NAMES.values()}
    rows = []
    for raw_path in sorted((swe.DEMOS / "raw").glob("episode_???.npz")):
        episode = raw_path.stem
        if args.episodes and episode not in args.episodes:
            continue
        gt = np.load(swe.DEMOS / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)   # (T, 2)
        pred = {"ft": ft_hole_scores(raw_path, ft, scaler),
                "head": np.load(swe.RESULTS / "vision_head_scores" / f"vision_scores_{episode}.npz")["score"],
                "tcn": np.load(swe.RESULTS / "vision_tcn_scores" /
                               f"vision_tcn_{swe.TCN_RUN}_scores_{episode}.npz")["score"],
                "gru": gru.score_episode(raw_path), "gru_ft": gru_ft.score_episode(raw_path)}
        row = [episode, str(len(gt)), *[f"{int(gt[:, h].sum())}" for h in range(2)]]
        for h in range(2):   # one figure per hole, five models stacked as in whole_<episode>.png
            swe._plot([(f"{name} -- P(hole {HOLES[h]})", pred[k][:, h], swe.COLORS[k]) for name, k in NAMES.items()],
                      gt[:, h], 0, len(gt) - 1,
                      f"{episode} hole {HOLES[h]} (whole raw episode, no color markers)",
                      swe.RESULTS / "images" / f"whole_{episode}_hole{HOLES[h]}.png", (12, 14), 120, gt_label=f"label hole {HOLES[h]} placed")
        for k, p in pred.items():
            for h in range(2):
                y, pos = gt[:, h] >= 1, p[:, h] >= THRESHOLD
                a = acc[k][HOLES[h]]
                a["n"] += len(y)
                a["ok"] += int((y == pos).sum())
                a["fp"] += int((pos & ~y).sum())
                a["fn"] += int((~pos & y).sum())
                a["pos"] += int(y.sum())
        rows.append(row)

    title = f"Per-hole insertion accuracy @0.85, whole raw episodes {args.episodes or '(all 5)'}, no color markers"
    md = [f"**{title}**", "",
          "| Model | Hole A acc | A FP / FN | Hole B acc | B FP / FN | Both holes acc |", "|---|---|---|---|---|---|"]
    for name, k in NAMES.items():
        a, b = acc[k]["A"], acc[k]["B"]
        md.append(f"| {name} | {100 * a['ok'] / a['n']:.1f}% | {a['fp']} / {a['fn']} | {100 * b['ok'] / b['n']:.1f}% | "
                  f"{b['fp']} / {b['fn']} | {100 * (a['ok'] + b['ok']) / (a['n'] + b['n']):.1f}% |")
    a = acc["ft"]["A"]
    md += ["", f"Frames: {a['n']} per hole; label positives: hole A {a['pos']}, hole B {acc['ft']['B']['pos']}.", "",
           "| Episode | Frames | Hole A frames in | Hole B frames in |", "|---|---|---|---|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (swe.RESULTS / f"tables_per_hole{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
