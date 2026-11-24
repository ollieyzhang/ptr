#!/usr/bin/env python3
"""Task transfer: reward models trained on place_middle_cam, evaluated on place_large_cam demos.

Trained on data/place_middle_cam/episodes/evaluation_teleop2 (5 episodes; runs in data/place_middle_cam/runs_evalteleop2):
    F/T GRU, vision one-step MLP, vision 5-step TCN, vision GRU, vision + F/T GRU -- all WITHOUT the relative pose --
    and the pure relative-pose GRU (pose_gru.py).
Evaluated on the whole raw episodes of data/place_large_cam/episodes/evaluation_teleop_training2 where neither hole is
inserted for the whole episode (default episode_000, episode_001), per hole at P >= 0.85 against holes_<episode>.npz.

Two choices that matter for a cross-task test:
  * the vision models crop each camera with the ROIs of the data they are run on, i.e. the place_large_cam ROIs (the
    middle ROIs would cut the wrong region of the large images). Copies of the run folders with the large ROIs in
    config.json are written to <runs>/large_rois/ (weights are not changed);
  * the pose GRU computes the relative pose in the place_large_cam jig frame (its own task's target).
Writes ./results/{tables_transfer.md, images/<episode>_hole{A,B}_transfer.png}.
Usage (repo root, car_assembly env): python <this file> [--episodes episode_000 episode_001]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ["PTR_EVAL_SET"] = "markers"   # score_whole_episodes: DEMOS = the place_large_cam evaluation set
_COLOR = Path(__file__).resolve().parents[3] / "color_markers/reward_model/place_large_cam"
sys.path.insert(0, str(_COLOR))
import score_nopose as sn
import score_whole_episodes as swe
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD
from src.ptr.rewards.place.pose_gru import PoseGruPredictor
from src.ptr.rewards.place.vision_ft_gru import VisionFtGruPredictor

REPO = swe.DEMOS.parents[3]
RUNS = REPO / "data/place_middle_cam/runs_evalteleop2"
LARGE_ROIS = json.loads((swe.RUNS / "vision_ft_gru_w1_noft_20261024_201304" / "config.json").read_text())["rois"]
OUT = Path(__file__).resolve().parent / "results"
MODELS = [("ft", "F/T GRU", "tab:blue"), ("pose", "Relative-pose GRU", "tab:brown"), ("head", "Vision one-step MLP", "tab:orange"),
          ("tcn", "Vision 5-step TCN", "tab:green"), ("gru", "Vision GRU", "tab:red"),
          ("gru_ft", "Vision + F/T GRU", "tab:purple")]
HOLES = "AB"


def find(prefix: str) -> Path:
    return sorted(RUNS.glob(prefix + "*"))[-1]


def large_roi_copy(run: Path) -> Path:
    """Copy of a vision run folder whose config.json uses the place_large_cam ROIs."""
    dst = RUNS / "large_rois" / run.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(run, dst)
    cfg = json.loads((dst / "config.json").read_text())
    cfg["rois"] = LARGE_ROIS
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    return dst


TASK = "place_large_cam"


def run_cli(script: str, run: Path, raws: list[Path], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(REPO / f"src/ptr/rewards/place/{script}"), "score", "--clips", *map(str, raws),
                    "--run-dir", str(run), "--task", TASK, "--device", "cuda", "--output-dir", str(out)],
                   check=True, cwd=REPO, capture_output=True)


def edges(y: np.ndarray, pos: np.ndarray):
    on, off, miss_on, miss_off = [], [], 0, 0
    for i in range(1, len(y)):
        if y[i] and not y[i - 1]:
            w = np.where(pos[i:])[0]
            on.append(int(w[0])) if len(w) else None
            miss_on += len(w) == 0
        if y[i - 1] and not y[i]:
            w = np.where(~pos[i:])[0]
            off.append(int(w[0])) if len(w) else None
            miss_off += len(w) == 0
    return on, off, miss_on, miss_off


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", default=["episode_000", "episode_001"])
    ap.add_argument("--runs", default=None, help="folder of the trained runs (default: runs_evalteleop2); a run folder "
                    "without pose_gru_* simply has no pose-GRU row")
    ap.add_argument("--data", choices=["large", "middle", "middle_eval1", "middle_training"], default="large",
                    help="large: place_large_cam evaluation_teleop_training2 (task transfer); middle: "
                         "place_middle_cam evaluation_teleop2 (the data these models were trained on); middle_eval1 / "
                         "middle_training: the held-out place_middle_cam evaluation_teleop / training sets")
    ap.add_argument("--demos", default=None, help="place_middle_cam demo folder with raw/ (overrides --data's folder)")
    ap.add_argument("--out", default=None, help="output folder (default: results_<data>/<runs name>)")
    ap.add_argument("--only", nargs="+", default=None, choices=["ft", "pose", "head", "tcn", "gru", "gru_ft"],
                    help="only these models (the no-pose ones also run on demos without a mobile-base calibration)")
    args = ap.parse_args()
    global OUT, TASK, RUNS, MODELS
    if args.runs:
        RUNS = Path(args.runs).resolve()
    if not list(RUNS.glob('pose_gru_*')):
        MODELS = [m for m in MODELS if m[0] != 'pose']
    task = "place_large_cam" if args.data == "large" else "place_middle_cam"
    TASK = task
    if args.data != "large":
        swe.DEMOS = REPO / "data/place_middle_cam/episodes" / {
            "middle": "evaluation_teleop2", "middle_eval1": "evaluation_teleop", "middle_training": "training"}[args.data]
        OUT = OUT.parent / f"results_{args.data}" / (RUNS.name if args.runs else "")
        if args.demos:
            swe.DEMOS = Path(args.demos).resolve()
        if args.out:
            OUT = Path(args.out).resolve()
        sn.swe.fusion.cfg = __import__("src.ptr.config.place_middle_cam_config", fromlist=["x"])
    if args.only:
        MODELS = [m for m in MODELS if m[0] in args.only]
    raws = [swe.DEMOS / "raw" / f"{e}.npz" for e in args.episodes]
    roi = large_roi_copy if args.data == "large" else (lambda run: run)   # middle data: the runs' own ROIs
    head_run, tcn_run = roi(RUNS / "image_head_onestep"), roi(find("image_tcn_"))
    gru = VisionFtGruPredictor(str(roi(find("vision_ft_gru_w1_noft_nopose_"))), device="cpu")
    gru_ft = VisionFtGruPredictor(str(roi(find("vision_ft_gru_w1_nopose_"))), device="cpu") \
        if any(m[0] == "gru_ft" for m in MODELS) else None
    pose = PoseGruPredictor(str(find("pose_gru_")), task=task) if any(m[0] == "pose" for m in MODELS) else None
    ft_run = find("stateful_gru_wrench_enc_")
    run_cli("image_head.py", head_run, raws, OUT / "scores_head")
    run_cli("image_tcn.py", tcn_run, raws, OUT / "scores_tcn")
    (OUT / "images").mkdir(parents=True, exist_ok=True)

    acc = {k: {c: dict(n=0, ok=0, fp=0, fn=0, on=[], off=[], mon=0, moff=0) for c in ("A", "B", "both")}
           for k, _, _ in MODELS}
    for raw in raws:
        ep = raw.stem
        gt = np.load(swe.DEMOS / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
        try:
            pose_scores = pose.score_episode(raw) if pose else None
        except ValueError as e:   # no valid mobile-base calibration -> no relative pose, so the pose GRU cannot run
            print(f"skipping {ep}: {e}")
            continue
        pred = {"ft": sn.ft_hole(raw, ft_run, False) if any(m[0] == "ft" for m in MODELS) else None, "pose": pose_scores,
                "head": np.load(OUT / "scores_head" / f"vision_scores_{ep}.npz")["score"],
                "tcn": np.load(next((OUT / "scores_tcn").glob(f"*_scores_{ep}.npz")))["score"],
                "gru": gru.score_episode(raw), "gru_ft": gru_ft.score_episode(raw) if gru_ft else None}
        pred = {k: v for k, v in pred.items() if v is not None}
        for h in range(2):
            swe._plot([(f"{label} (trained on place_middle_cam) -- P(hole {HOLES[h]})", pred[k][:, h], color)
                       for k, label, color in MODELS], gt[:, h], 0, len(gt) - 1,
                      f"{ep} hole {HOLES[h]}: place_middle_cam models on {task} demos",
                      OUT / "images" / f"{ep}_hole{HOLES[h]}_transfer.png", (12, 18), 110,
                      gt_label=f"label hole {HOLES[h]} placed")
        y = gt >= 1
        for k, p in pred.items():
            for c, (yy, pp) in {"A": (y[:, 0], p[:, 0]), "B": (y[:, 1], p[:, 1]),
                                "both": (y.all(axis=1), p.mean(axis=1))}.items():
                pos = pp >= THRESHOLD
                a = acc[k][c]
                a["n"] += len(yy); a["ok"] += int((yy == pos).sum())
                a["fp"] += int((pos & ~yy).sum()); a["fn"] += int((~pos & yy).sum())
                on, off, mon, moff = edges(yy, pos)
                a["on"] += on; a["off"] += off; a["mon"] += mon; a["moff"] += moff

    first = MODELS[0][0]
    mean = lambda v: f"{np.mean(v):.1f}" if v else "-"
    md = [f"**place_middle_cam models (runs: {RUNS.name}; no relative pose except a pose GRU) on "
          f"{task} demos {args.episodes}; {acc[first]['A']['n']} frames per hole, P >= 0.85**", "",
          "| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |", "|---|---|---|---|"]
    for k, label, _ in MODELS:
        md.append(f"| {label} | " + " | ".join(
            f"{100 * acc[k][c]['ok'] / acc[k][c]['n']:.1f}% ({acc[k][c]['fp']}/{acc[k][c]['fn']})"
            for c in ("A", "B", "both")) + " |")
    md += ["", "Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):", "",
           "| Model | Hole A | Hole B | Whole task |", "|---|---|---|---|"]
    for k, label, _ in MODELS:
        md.append(f"| {label} | " + " | ".join(
            f"{mean(acc[k][c]['on'])} / {mean(acc[k][c]['off'])}"
            + (f" (missed {acc[k][c]['mon']}/{acc[k][c]['moff']})" if acc[k][c]['mon'] or acc[k][c]['moff'] else "")
            for c in ("A", "B", "both")) + " |")
    (OUT / "tables_transfer.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
