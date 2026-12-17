#!/usr/bin/env python3
"""Effect of the relative pose on the three pure vision models of place_middle_cam (MLP, 5-step TCN, GRU).

Both variants are trained on data/place_middle_cam/episodes/training (8 episodes):
    no pose    data/place_middle_cam/runs_training_nopose   (trained 2026-11-02)
    with pose  data/place_middle_cam/runs/{final_resnet18_..._pose_20261022_181952 (MLP), image_tcn_20261022_193236,
               vision_ft_gru_w1_noft_20261022_192908}   (trained 2026-10-22; the MLP run did not record its augmentation)
Evaluated on whole raw episodes of data/place_middle_cam/episodes/evaluation_teleop2 (default: the episodes whose hole
labels change, episode_000 and episode_001), per hole at P >= 0.85. Writes ./results_pose_effect/tables_pose_effect[_<tag>].md
(accuracy, FP, FN, lag in frames: no pose, with pose, change).
Usage (repo root, car_assembly env): python <this file> [--episodes episode_000 episode_001]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_on_large_cam as el
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

REPO = el.REPO
DATA = REPO / "data/place_middle_cam"
NP = DATA / "runs_training_nopose"
OLD = DATA / "runs"   # the earlier with-pose runs (Oct 22), trained on the same 8 `training` episodes
VARIANTS = {   # variant -> {model: run folder}
    "no pose": {"head": NP / "image_head_onestep", "tcn": sorted(NP.glob("image_tcn_*"))[-1],
                "gru": sorted(NP.glob("vision_ft_gru_w1_noft_nopose_*"))[-1]},
    "with pose": {"head": OLD / "final_resnet18_224x280_rgb+rgb_left_wrist+rgb_right_wrist_pose_20261022_181952",
                  "tcn": OLD / "image_tcn_20261022_193236", "gru": OLD / "vision_ft_gru_w1_noft_20261022_192908"}}
MODELS = {"head": "Vision one-step MLP", "tcn": "Vision 5-step TCN", "gru": "Vision GRU"}
OUT = Path(__file__).resolve().parent / "results_pose_effect"


def score_cli(script: str, run: Path, raws: list[Path], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO / f"src/ptr/rewards/place/{script}"), "score", "--clips", *map(str, raws),
                    "--run-dir", str(run), "--task", "place_middle_cam", "--device", "cuda", "--output-dir", str(out)],
                   check=True, cwd=REPO, capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=["episode_000", "episode_001"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    data = DATA / "episodes/evaluation_teleop2"
    raws = [data / "raw" / f"{e}.npz" for e in args.episodes]
    acc = {(v, m): {c: dict(n=0, ok=0, fp=0, fn=0, on=[], off=[], mon=0, moff=0) for c in ("A", "B", "both")}
           for v in VARIANTS for m in MODELS}
    for v, runs in VARIANTS.items():
        tag = v.replace(" ", "_")
        score_cli("image_head.py", runs["head"], raws, OUT / "scores" / tag / "head")
        score_cli("image_tcn.py", runs["tcn"], raws, OUT / "scores" / tag / "tcn")
        gru = VisionFtGruPredictor(str(runs["gru"]), device="cpu")
        for raw in raws:
            ep = raw.stem
            gt = np.load(data / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
            pred = {"head": np.load(OUT / "scores" / tag / "head" / f"vision_scores_{ep}.npz")["score"],
                    "tcn": np.load(next((OUT / "scores" / tag / "tcn").glob(f"*_scores_{ep}.npz")))["score"],
                    "gru": gru.score_episode(raw)}
            for m, p in pred.items():
                for c, (y, pp) in {"A": (gt[:, 0], p[:, 0]), "B": (gt[:, 1], p[:, 1]),
                                   "both": (gt.all(axis=1), p.mean(axis=1))}.items():
                    pos = pp >= THRESHOLD
                    a = acc[(v, m)][c]
                    a["n"] += len(y); a["ok"] += int((y == pos).sum())
                    a["fp"] += int((pos & ~y).sum()); a["fn"] += int((~pos & y).sum())
                    on, off, mon, moff = el.edges(y, pos)
                    a["on"] += on; a["off"] += off; a["mon"] += mon; a["moff"] += moff

    mean = lambda x: float(np.mean(x)) if x else float("nan")
    fmt = lambda x, nd=1: "-" if np.isnan(x) else f"{x:.{nd}f}"
    sgn = lambda d, nd=1: "-" if np.isnan(d) else f"{d:+.{nd}f}"
    n = acc[("no pose", "head")]["A"]["n"]
    md = [f"**Effect of the relative pose on the pure vision models, place_middle_cam: trained on `training`, evaluated on "
          f"evaluation_teleop2 {args.episodes} ({n} frames per hole), P >= 0.85. Change = with pose - no pose.**", ""]
    for m, label in MODELS.items():
        md += [f"**{label}**", "", "| Metric | Hole A: no pose | with pose | change | Hole B: no pose | with pose | change | "
               "Whole task: no pose | with pose | change |", "|---|---|---|---|---|---|---|---|---|---|"]
        rows = {"Accuracy (%)": lambda a: 100 * a["ok"] / a["n"], "FP frames": lambda a: a["fp"],
                "FN frames": lambda a: a["fn"], "Lag onset (frames)": lambda a: mean(a["on"]),
                "Lag offset (frames)": lambda a: mean(a["off"])}
        for name, f in rows.items():
            cells = []
            for c in ("A", "B", "both"):
                x0, x1 = f(acc[("no pose", m)][c]), f(acc[("with pose", m)][c])
                nd = 0 if "FP" in name or "FN" in name else 1
                cells += [fmt(x0, nd), fmt(x1, nd), sgn(x1 - x0, nd)]
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        miss = [f"{v} {c}: {acc[(v, m)][c]['mon']} onset / {acc[(v, m)][c]['moff']} offset missed"
                for v in VARIANTS for c in ("A", "B", "both") if acc[(v, m)][c]["mon"] or acc[(v, m)][c]["moff"]]
        md += ["", ("Missed edges (not in the lag means): " + "; ".join(miss)) if miss else "No missed label edges.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tables_pose_effect{('_' + args.tag) if args.tag else ''}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
