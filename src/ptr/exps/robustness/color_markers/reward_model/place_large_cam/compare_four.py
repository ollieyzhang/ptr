#!/usr/bin/env python3
"""Four-way comparison on the whole raw episodes of the no-color-marker demos (per hole, P >= 0.85):
F/T without pose, pure pose, pure vision without pose (the GRU, same family as the others), vision + F/T without pose.
All trained on training2 (see score_nopose.py). Writes demos/eval_results/tables_four.md (all 5 demos and the last two
demos side by side) and images/whole_<episode>_hole{A,B}_four.png for episode_003 / episode_004.
Usage (repo root, car_assembly env): python <this file>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_nopose as sn
import score_whole_episodes as swe
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD
from src.ptr.rewards.place.pose_gru import PoseGruPredictor
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

MODELS = [("ft", "F/T (no pose)", "tab:blue"), ("pose", "Pure pose", "tab:brown"),
          ("gru", "Pure vision GRU (no pose)", "tab:red"), ("gru_ft", "Vision + F/T GRU (no pose)", "tab:purple")]
SETS = ({"all 5 evaluation episodes (with color markers)": None} if swe.PLOT_EPISODES is None else
        {"all 5 demos": None, "last 2 demos (episode_003, episode_004)": ("episode_003", "episode_004")})


def main() -> None:
    swe.load_models()
    pose = PoseGruPredictor(str(sn.find(sn.RUNS, "pose_gru_")))
    gru = VisionFtGruPredictor(str(sn.find(sn.NP, "vision_ft_gru_w1_noft_nopose_")), device="cpu")
    gru_ft = VisionFtGruPredictor(str(sn.find(sn.NP, "vision_ft_gru_w1_nopose_")), device="cpu")
    ft_run = sn.find(sn.NP, "stateful_gru_wrench_enc_20261102_")
    acc = {s: {k: {c: dict(n=0, ok=0, fp=0, fn=0) for c in ("A", "B", "both")} for k, _, _ in MODELS} for s in SETS}
    for raw in sorted((swe.DEMOS / "raw").glob("episode_???.npz")):
        ep = raw.stem
        gt = np.load(swe.DEMOS / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
        pred = {"ft": sn.ft_hole(raw, ft_run, False), "pose": pose.score_episode(raw),
                "gru": gru.score_episode(raw), "gru_ft": gru_ft.score_episode(raw)}
        if swe.PLOT_EPISODES is None or ep in swe.PLOT_EPISODES:
            for h in range(2):
                swe._plot([(f"{label} -- P(hole {sn.HOLES[h]})", pred[k][:, h], color) for k, label, color in MODELS],
                          gt[:, h], 0, len(gt) - 1, f"{ep} hole {sn.HOLES[h]} (whole raw episode, {swe.SET_LABEL})",
                          swe.RESULTS / "images" / f"whole_{ep}_hole{sn.HOLES[h]}_four.png", (12, 12), 120,
                          gt_label=f"label hole {sn.HOLES[h]} placed")
        for sname, eps in SETS.items():
            if eps and ep not in eps:
                continue
            for k, p in pred.items():
                y, pos = gt >= 1, p >= THRESHOLD
                for h, c in enumerate("AB"):
                    a = acc[sname][k][c]
                    a["n"] += len(y); a["ok"] += int((y[:, h] == pos[:, h]).sum())
                    a["fp"] += int((pos[:, h] & ~y[:, h]).sum()); a["fn"] += int((~pos[:, h] & y[:, h]).sum())
                yb, pb = y.all(axis=1), p.mean(axis=1) >= THRESHOLD
                b = acc[sname][k]["both"]
                b["n"] += len(yb); b["ok"] += int((yb == pb).sum())
                b["fp"] += int((pb & ~yb).sum()); b["fn"] += int((~pb & yb).sum())
    md = []
    for sname in SETS:
        md += [f"**Per-hole insertion accuracy @0.85, whole raw episodes, {sname}**", "",
               "| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Both holes in (FP/FN) |", "|---|---|---|---|"]
        for k, label, _ in MODELS:
            md.append(f"| {label} | " + " | ".join(
                f"{100 * acc[sname][k][c]['ok'] / acc[sname][k][c]['n']:.1f}% ({acc[sname][k][c]['fp']}/{acc[sname][k][c]['fn']})"
                for c in ("A", "B", "both")) + " |")
        md.append("")
    (swe.RESULTS / "tables_four.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
