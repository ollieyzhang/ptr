#!/usr/bin/env python3
"""Cross-object robustness: run each object's reward models on the OTHER object's demos (and on its own, as a reference).

Models per object (all trained WITHOUT the relative pose, used exactly as trained, each with its own crop boxes/cameras):
    ft          single whole-task F/T GRU                      (insertion_gru.py)
    split       vision, hole A = left wrist, hole B = head (large) / head + right wrist (medium)
    vft         Vision + F/T GRU, 3 cameras (the original joint model, per-hole outputs)
Data per object (clips from <root>/dataset, hole labels from <root>/raw/holes_*.npz); groups:
    unshifted   the original evaluation sets, moving episodes episode_000 / episode_001 only
    shifts      the grasping-pose shift demos, pooled
    no_markers  the no-color-marker demos
Whole task = mean of hole outputs vs mean of hole labels, threshold 0.85 (same rule as the other tables). Hole A/B of one
object are assumed to correspond to hole A/B of the other.
Note: scoring vision models with another object's crop boxes writes new .feat_*.npy caches next to those raw episodes.
Usage (repo root, car_assembly env): python <this file>     Writes comparison_cross_object/.
"""
import argparse
import csv
import importlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_REPO = HERE.parents[5]
sys.path.insert(0, str(HERE / "place_large_cam"))
sys.path.insert(0, str(_REPO))
import score_grasp_pose_models as sg   # noqa: E402  (metric helpers; identical code in both objects)

fusion, new_acc, metric_row = sg.fusion, sg.new_acc, sg.metric_row
D = _REPO / "data"
GP = HERE
MK = HERE.parents[1] / "color_markers/reward_model"


def latest(parent: Path, pattern: str) -> Path:
    return sorted(parent.glob(pattern))[-1]


OBJ = {
    "large": dict(
        task="place_large_cam", ft=D / "place_large_cam/runs_training2_nopose/stateful_gru_wrench_enc_20261031_112217",
        vft=D / "place_large_cam/runs_training2_nopose/vision_ft_gru_w1_nopose_20261102_113939",
        A=latest(D / "place_large_cam/runs_training2_camsplit/holeA_left_wrist", "vision_ft_gru_w1_noft_nopose_*"),
        B=latest(D / "place_large_cam/runs_training2_camsplit/holeB_head", "vision_ft_gru_w1_noft_nopose_*"),
        data={"unshifted": [("evaluation_teleop_training2", D / "place_large_cam/episodes/evaluation_teleop_training2")],
              "shifts": [(s, GP / f"place_large_cam/{s}/demos") for s in ("y_shift", "xy_shift", "z_orn_shift5", "z_orn_shift12")],
              "no_markers": [("no_markers", MK / "place_large_cam/demos")]}),
    "middle": dict(
        task="place_middle_cam", ft=D / "place_middle_cam/runs_training_nopose/stateful_gru_wrench_enc_20261103_154356",
        vft=D / "place_middle_cam/runs_training_nopose/vision_ft_gru_w1_nopose_20261102_132038",
        A=latest(D / "place_middle_cam/runs_training_camsplit/holeA_left_wrist", "vision_ft_gru_w1_noft_nopose_*"),
        B=latest(D / "place_middle_cam/runs_training_camsplit/holeB_head_right", "vision_ft_gru_w1_noft_nopose_*"),
        data={"unshifted": [("evaluation_teleop", D / "place_middle_cam/episodes/evaluation_teleop"),
                            ("evaluation_teleop2", D / "place_middle_cam/episodes/evaluation_teleop2")],
              "shifts": [(s, GP / f"place_middle_cam/{s}/demos") for s in ("x_shift", "y_shift", "z_orn_shift5", "z_orn_shift12")],
              "no_markers": [("no_markers", MK / "place_middle_cam/demos")]})}
MOVING = {"episode_000", "episode_001"}
MODELS = [("ft_hole", "F/T GRU (per-hole outputs)"), ("ft", "F/T GRU (whole-task output)"), ("split", "Vision, split cameras"), ("vft", "F/T + Vision GRU (3 cameras)"),
          ("split_ft", "F/T + Vision, split (A: left wrist + F/T, B: head + F/T)")]
GROUPS = [("unshifted", "Unshifted (moving episodes 0, 1)"), ("shifts", "Grasp shifts pooled"), ("no_markers", "No markers")]
SCOPES = ["hole A", "hole B", "whole task"]


def cell(r):
    if r["frames"] == 0:
        return "-"
    lag = "never" if np.isnan(r["lag_onset"]) else f"{r['lag_onset']:.1f}"
    return f"{r['accuracy_pct']:.1f}%, {r['fp_frames']}, {r['fn_frames']}, {lag}{'*' if r['onset_missed'] else ''}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "comparison_cross_object")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--large-runs", choices=["training2", "training2.1"], default="training2",
                    help="training2.1: the LARGE-object models are the ones retrained on training2 + training2.1 (adds the "
                         "per-hole F/T and the split Vision + F/T rows; the medium models are unchanged and have no such rows)")
    ap.add_argument("--medium-splitft", action="store_true",
                    help="adds the per-hole F/T and the split Vision + F/T rows for the MEDIUM-object models "
                         "(place_middle_cam/runs_training_nopose/...131654 and runs_training_camsplit/ft_hole*)")
    args = ap.parse_args()
    if args.medium_splitft:
        m_nopose, m_split = D / "place_middle_cam/runs_training_nopose", D / "place_middle_cam/runs_training_camsplit"
        OBJ["middle"].update(
            ft_hole=m_nopose / "stateful_gru_wrench_enc_20261102_131654",
            SFA=latest(m_split / "ft_holeA_left_wrist", "vision_ft_gru_w1_nopose_*"),
            SFB=latest(m_split / "ft_holeB_head_right", "vision_ft_gru_w1_nopose_*"))
    t21 = args.large_runs == "training2.1"
    if t21:
        r21, s21 = D / "place_large_cam/runs_training2.1_nopose", D / "place_large_cam/runs_training2.1_camsplit"
        OBJ["large"].update(
            ft=r21 / "stateful_gru_wrench_enc_20261105_163837", ft_hole=r21 / "stateful_gru_wrench_enc_20261105_163844",
            vft=r21 / "vision_ft_gru_w1_nopose_20261105_164441",
            A=latest(s21 / "holeA_left_wrist", "vision_ft_gru_w1_noft_nopose_*"), B=latest(s21 / "holeB_head", "vision_ft_gru_w1_noft_nopose_*"),
            SFA=latest(s21 / "ft_holeA_left_wrist", "vision_ft_gru_w1_nopose_*"), SFB=latest(s21 / "ft_holeB_head", "vision_ft_gru_w1_nopose_*"))
        if args.out == HERE / "comparison_cross_object":
            args.out = HERE / "comparison_cross_object_training2.1"
    fusion.cfg = importlib.import_module("src.ptr.config.place_large_cam_config")   # only used for the (unused) pose target
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)  # noqa: E731
    models = {}
    for o, c in OBJ.items():
        models[o] = dict(ft=sg.load_ft(c["ft"]), vft=(P(c["vft"]), c["vft"]), A=(P(c["A"]), c["A"]), B=(P(c["B"]), c["B"]))
        if "ft_hole" in c:
            models[o].update(ft_hole=sg.load_ft(c["ft_hole"]), SFA=(P(c["SFA"]), c["SFA"]), SFB=(P(c["SFB"]), c["SFB"]))
    acc = {}
    for mo in OBJ:                       # model object
        for do in OBJ:                   # data object
            for g, _ in GROUPS:
                for sc in SCOPES:
                    for m, _ in MODELS:
                        acc[(mo, do, g, sc, m)] = new_acc()
    for mo in OBJ:
        for do, dc in OBJ.items():
            cache = args.out / "scores" / f"{mo}_models_on_{do}"
            ft_net, ft_scaler = models[mo]["ft"]
            for g, setups in dc["data"].items():
                for sname, root in setups:
                    for clip in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
                        ep = re.match(r"(episode_\d+)_seg\d+_", clip.name).group(1)
                        if g == "unshifted" and ep not in MOVING:
                            continue
                        raw = root / "raw" / f"{ep}.npz"
                        ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
                        idx_of = {int(t): i for i, t in enumerate(ts)}
                        raw_idx = np.array([idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)])
                        a, b = int(raw_idx.min()), int(raw_idx.max())
                        gt = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
                        cdir = cache / sname
                        sa = sg.vision_scores(*models[mo]["A"], raw, cdir)
                        sb = sg.vision_scores(*models[mo]["B"], raw, cdir)
                        preds = {"ft": sg.ft_scores(clip, raw_idx, len(ts), ft_net, ft_scaler),
                                 "split": np.stack([sa[:, 0], sb[:, 1]], axis=1),
                                 "vft": sg.vision_scores(*models[mo]["vft"], raw, cdir)}
                        if "ft_hole" in models[mo]:
                            sfa = sg.vision_scores(*models[mo]["SFA"], raw, cdir)
                            sfb = sg.vision_scores(*models[mo]["SFB"], raw, cdir)
                            preds["ft_hole"] = sg.ft_scores(clip, raw_idx, len(ts), *models[mo]["ft_hole"])
                            preds["split_ft"] = np.stack([sfa[:, 0], sfb[:, 1]], axis=1)
                        views = {"hole A": (gt[:, 0], lambda p: p[:, 0]), "hole B": (gt[:, 1], lambda p: p[:, 1]),
                                 "whole task": (gt.mean(axis=1), lambda p: p.mean(axis=1))}
                        for sc, (g_all, pick) in views.items():
                            gg = g_all[a:b + 1]
                            n = len(gg)
                            steady = np.array([sg.STEADY <= i < n - sg.STEADY and
                                               bool((gg[i - sg.STEADY:i + sg.STEADY + 1] == gg[i]).all()) for i in range(n)])
                            for m, _ in MODELS:
                                if m not in preds or (sc != "whole task" and preds[m].shape[1] == 1):
                                    continue
                                fusion._accumulate(acc[(mo, do, g, sc, m)], pick(preds[m])[a:b + 1], gg, steady)
            print("scored", mo, "models on", do, flush=True)
    rows = {k: metric_row(v) for k, v in acc.items()}
    md = []
    for mo in OBJ:
        for do in OBJ:
            tag = "same object (reference)" if mo == do else "CROSS-OBJECT"
            for sc in ("whole task", "hole A", "hole B"):
                md += [f"**{mo}-object models on {do}-object demos ({tag}): {sc}** (cell: accuracy, FP, FN, onset lag; "
                       "never = no onset detected, * = some onsets missed)",
                       "| Model | " + " | ".join(n for _, n in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
                for m, name in MODELS:
                    if sc != "whole task" and m == "ft":
                        continue
                    if rows[(mo, do, GROUPS[0][0], sc, m)]["frames"] == 0 and rows[(mo, do, GROUPS[1][0], sc, m)]["frames"] == 0:
                        continue   # model does not exist for this object
                    md.append(f"| {name} | " + " | ".join(cell(rows[(mo, do, g, sc, m)]) for g, _ in GROUPS) + " |")
                md.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables_cross_object.md").write_text("\n".join(md) + "\n")
    with open(args.out / "comparison.csv", "w", newline="") as f:
        csv_rows = [dict(model_object=k[0], data_object=k[1], group=k[2], scope=k[3], model=k[4], **rows[k]) for k in rows]
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(md))
    print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
