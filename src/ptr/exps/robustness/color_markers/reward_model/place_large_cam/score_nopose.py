#!/usr/bin/env python3
"""Per-hole evaluation of the five models trained WITHOUT the relative pose, with the pure-pose and pose + F/T
baselines, on the whole raw episodes of the no-color-marker demos (demos/raw). Same setup as score_per_hole.py: a hole is
predicted inserted when its P >= 0.85, compared with raw/holes_<episode>.npz (hole_filled A / B).

Rows:
  baselines          Pose only GRU (pose_gru.py), Pose + F/T GRU (per-hole F/T model WITH pose)
  no relative pose   F/T GRU, vision one-step MLP, vision 5-step TCN, vision GRU, vision + F/T GRU
                     (runs_training2_nopose/, trained on training2 with the same recipes as the pose versions)
  with pose (ref.)   the same four vision models WITH pose (as in score_per_hole.py), for the effect of removing it
"Both in" = mean over the holes >= 0.85 against both holes labeled in (the fig2 rule).

Writes to demos/eval_results: tables_nopose[_selected].md, images/whole_<episode>_hole{A,B}_nopose.png.
Usage (repo root, car_assembly env): python <this file> [--episodes episode_003 episode_004]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_whole_episodes as swe
from src.ptr.rewards.place.classifier_common import (FeatureScaler, causal_highpass_wrench,
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _build_model
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD
from src.ptr.rewards.place.pose_gru import PoseGruPredictor
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

NP = swe.RUNS.parent / "runs_training2_nopose"
RUNS = swe.RUNS
HOLES = "AB"
NP_EVAL = swe.RESULTS / "nopose"
ROWS = [  # key, label, group
    ("pose", "Pose only GRU", "baseline"), ("ft_pose", "Pose + F/T GRU", "baseline"),
    ("ft", "F/T GRU", "no pose"), ("head", "Vision one-step MLP", "no pose"), ("tcn", "Vision 5-step TCN", "no pose"),
    ("gru", "Vision GRU", "no pose"), ("gru_ft", "Vision + F/T GRU", "no pose"),
    ("head_p", "Vision one-step MLP", "with pose (ref.)"), ("tcn_p", "Vision 5-step TCN", "with pose (ref.)"),
    ("gru_p", "Vision GRU", "with pose (ref.)"), ("gru_ft_p", "Vision + F/T GRU", "with pose (ref.)")]
COLORS = dict(pose="tab:brown", ft_pose="tab:cyan", ft="tab:blue", head="tab:orange", tcn="tab:green", gru="tab:red",
              gru_ft="tab:purple")
PLOT_KEYS = ["pose", "ft_pose", "ft", "head", "tcn", "gru", "gru_ft"]


def ft_hole(raw_path: Path, run: Path, use_pose: bool) -> np.ndarray:
    ckpt = torch.load(run / "model_final.pt", map_location="cpu", weights_only=False)
    model = _build_model(ckpt["input_dim"], 2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ep = load_twist_wrench_episode(
        raw_path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=use_pose,
        demonstrated_chassis_t_eef_target=swe.fusion.cfg.RESET_DEFAULT.demonstrated_chassis_t_eef_target)
    z = FeatureScaler.load(run / "scaler.pkl").transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()


def find(root: Path, prefix: str) -> Path:
    return sorted(root.glob(prefix + "*"))[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=None, metavar="EPISODE")
    args = ap.parse_args()
    suffix = "_selected" if args.episodes else ""
    swe.load_models()   # sets the task config the pose helpers read
    pose_pred = PoseGruPredictor(str(find(RUNS, "pose_gru_")))
    gru_p = VisionFtGruPredictor(str(RUNS / "vision_ft_gru_w1_noft_20261024_201304"), device="cpu")
    gru_ft_p = VisionFtGruPredictor(str(RUNS / "vision_ft_gru_w1_20261024_201413"), device="cpu")
    gru_np = VisionFtGruPredictor(str(find(NP, "vision_ft_gru_w1_noft_nopose_")), device="cpu")
    gru_ft_np = VisionFtGruPredictor(str(find(NP, "vision_ft_gru_w1_nopose_")), device="cpu")
    ft_np_run = find(NP, "stateful_gru_wrench_enc_20261102_")
    tcn_np = find(NP, "image_tcn_").name

    acc = {k: {h: dict(n=0, ok=0, fp=0, fn=0) for h in HOLES} | {"both": dict(n=0, ok=0, fp=0, fn=0)}
           for k, _, _ in ROWS}
    (swe.RESULTS / "images").mkdir(parents=True, exist_ok=True)
    for raw_path in sorted((swe.DEMOS / "raw").glob("episode_???.npz")):
        episode = raw_path.stem
        if args.episodes and episode not in args.episodes:
            continue
        gt = np.load(swe.DEMOS / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)
        pred = {"pose": pose_pred.score_episode(raw_path),
                "ft_pose": ft_hole(raw_path, RUNS / "stateful_gru_wrench_enc_20261024_201122", True),
                "ft": ft_hole(raw_path, ft_np_run, False),
                "head": np.load(NP_EVAL / "vision_head_scores" / f"vision_scores_{episode}.npz")["score"],
                "tcn": np.load(NP_EVAL / "vision_tcn_scores" / f"vision_tcn_{tcn_np}_scores_{episode}.npz")["score"],
                "gru": gru_np.score_episode(raw_path), "gru_ft": gru_ft_np.score_episode(raw_path),
                "head_p": np.load(swe.RESULTS / "vision_head_scores" / f"vision_scores_{episode}.npz")["score"],
                "tcn_p": np.load(swe.RESULTS / "vision_tcn_scores" /
                                 f"vision_tcn_{swe.TCN_RUN}_scores_{episode}.npz")["score"],
                "gru_p": gru_p.score_episode(raw_path), "gru_ft_p": gru_ft_p.score_episode(raw_path)}
        if swe.PLOT_EPISODES is None or episode in swe.PLOT_EPISODES:
            for h in range(2):
                swe._plot([(f"{dict((k, (l, g)) for k, l, g in ROWS)[k][0]} ({'no pose' if k in ('ft', 'head', 'tcn', 'gru', 'gru_ft') else 'baseline'})"
                            f" -- P(hole {HOLES[h]})", pred[k][:, h], COLORS[k]) for k in PLOT_KEYS],
                          gt[:, h], 0, len(gt) - 1, f"{episode} hole {HOLES[h]}: models without relative pose "
                          "+ pose / pose+F/T baselines (whole raw episode, " + swe.SET_LABEL + ")",
                          swe.RESULTS / "images" / f"whole_{episode}_hole{HOLES[h]}_nopose.png", (12, 21), 110,
                          gt_label=f"label hole {HOLES[h]} placed")
        for k, p in pred.items():
            y, pos = gt >= 1, p >= THRESHOLD
            for h in range(2):
                a = acc[k][HOLES[h]]
                a["n"] += len(y); a["ok"] += int((y[:, h] == pos[:, h]).sum())
                a["fp"] += int((pos[:, h] & ~y[:, h]).sum()); a["fn"] += int((~pos[:, h] & y[:, h]).sum())
            yb, pb = y.all(axis=1), p.mean(axis=1) >= THRESHOLD
            b = acc[k]["both"]
            b["n"] += len(yb); b["ok"] += int((yb == pb).sum())
            b["fp"] += int((pb & ~yb).sum()); b["fn"] += int((~pb & yb).sum())

    title = f"Per-hole insertion accuracy @0.85 WITHOUT relative pose, whole raw episodes {args.episodes or '(all 5)'}"
    md = [f"**{title}**", "", "| Group | Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Both holes in acc (FP/FN) |",
          "|---|---|---|---|---|"]
    for k, label, group in ROWS:
        cells = [f"{100 * acc[k][c]['ok'] / acc[k][c]['n']:.1f}% ({acc[k][c]['fp']}/{acc[k][c]['fn']})"
                 for c in ("A", "B", "both")]
        md.append(f"| {group} | {label} | " + " | ".join(cells) + " |")
    md += ["", f"Frames per hole: {acc['pose']['A']['n']}. 'Both holes in' = mean over holes >= 0.85 vs both labeled in."]
    (swe.RESULTS / f"tables_nopose{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
