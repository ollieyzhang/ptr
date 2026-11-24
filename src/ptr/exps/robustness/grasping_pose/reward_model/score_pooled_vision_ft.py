#!/usr/bin/env python3
"""Pooled Vision + F/T GRU (3 cameras, trained on medium + large demos together with object-specific crop boxes)
against each object's own Vision + F/T GRU (3 cameras), per hole and whole task.
Groups as in score_cross_object.py (unshifted = moving episodes 0 and 1, grasp shifts pooled, no markers).
The pooled model picks the crop boxes from the clip's path (rois_by_match in its config.json).
Usage (repo root, car_assembly env): python <this file>     Writes comparison_pooled_vision_ft/tables.md.
"""
import argparse
import importlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_cross_object as sco   # noqa: E402

sg, fusion, OBJ, GROUPS, SCOPES = sco.sg, sco.fusion, sco.OBJ, sco.GROUPS, sco.SCOPES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "comparison_pooled_vision_ft")
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    fusion.cfg = importlib.import_module("src.ptr.config.place_large_cam_config")
    run = args.run or sorted((sco.D / "pooled_place_ft/runs_vision_ft").glob("vision_ft_gru_w1_nopose_*"))[-1]
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)  # noqa: E731
    pooled = P(run)
    assert pooled.rois_by_match, "run has no rois_by_match"
    own = {o: (P(c["vft"]), c["vft"]) for o, c in OBJ.items()}
    acc = {}
    for do, dc in OBJ.items():
        for g in dc["data"]:
            for sc in SCOPES:
                for k in ("own", "pooled"):
                    acc[(do, g, sc, k)] = sg.new_acc()
        for g, setups in dc["data"].items():
            for sname, root in setups:
                for clip in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
                    ep = re.match(r"(episode_\d+)_seg\d+_", clip.name).group(1)
                    if g == "unshifted" and ep not in sco.MOVING:
                        continue
                    raw = root / "raw" / f"{ep}.npz"
                    ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
                    idx_of = {int(t): i for i, t in enumerate(ts)}
                    raw_idx = np.array([idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)])
                    a, b = int(raw_idx.min()), int(raw_idx.max())
                    gt = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
                    preds = {"own": sg.vision_scores(*own[do], raw, args.out / "scores" / f"own_{do}" / sname),
                             "pooled": sg.vision_scores(pooled, run, raw, args.out / "scores" / f"pooled_{do}" / sname)}
                    views = {"hole A": (gt[:, 0], lambda p: p[:, 0]), "hole B": (gt[:, 1], lambda p: p[:, 1]),
                             "whole task": (gt.mean(axis=1), lambda p: p.mean(axis=1))}
                    for sc, (g_all, pick) in views.items():
                        gg = g_all[a:b + 1]
                        n = len(gg)
                        steady = np.array([sg.STEADY <= i < n - sg.STEADY and bool((gg[i - sg.STEADY:i + sg.STEADY + 1] == gg[i]).all())
                                           for i in range(n)])
                        for k in ("own", "pooled"):
                            fusion._accumulate(acc[(do, g, sc, k)], pick(preds[k])[a:b + 1], gg, steady)
        print("scored", do, flush=True)
    md = []
    for do in OBJ:
        for sc in ("whole task", "hole A", "hole B"):
            md += [f"**{do} object, {sc}: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; "
                   "never = no onset detected, * = some onsets missed)",
                   "| Model | " + " | ".join(n for _, n in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
            for k, name in (("own", f"{do}-object Vision + F/T GRU"), ("pooled", "Pooled Vision + F/T GRU (medium + large)")):
                md.append(f"| {name} | " + " | ".join(sco.cell(sg.metric_row(acc[(do, g, sc, k)])) for g, _ in GROUPS) + " |")
            md.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text("\n".join(md) + "\n")
    print(f"pooled run: {run}")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
