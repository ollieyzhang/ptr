#!/usr/bin/env python3
"""place_middle_cam: models retrained on training (8 eps) + 3 new OrnWrench2 demos, against the original models. No relative pose.

Models (old = trained on the 8 `training` episodes; new = same recipe/seed, plus OrnWrench2 episodes 001-003):
    F/T per hole, vision split (A left wrist, B head + right wrist), Vision + F/T 3 cameras.
Cells:
    reference                  evaluation_teleop2 episodes 000, 001   (held out for both old and new)
    <Cell> for every <this dir>/<Cell>/demos with a dataset/ folder (OrnWrench2 = held-out demos 001, 002; OrnPose16, ...), all held out for old and new models (the 3 OrnWrench2 demos the new models trained on are episodes/training 008-010)
Metrics as in score_orientation_gains.py. Usage (repo root, car_assembly env): python <this file>
Writes results_plus_ornwrench2/{tables.md,comparison.csv}; vision scores cached in results_plus_ornwrench2/scores/<cell>.
"""
import argparse, csv, importlib, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
_REPO = HERE.parents[5]
GP = HERE.parents[2] / "grasping_pose/reward_model/place_middle_cam"
sys.path.insert(0, str(GP)); sys.path.insert(0, str(_REPO))
import score_camera_split as scs   # noqa: E402

sg, fusion, new_acc, metric_row = scs.sg, scs.fusion, scs.new_acc, scs.metric_row
NEW = HERE.parents[6] / "data/place_middle_cam/runs_training_nopose_plusOrnWrench2"
ORN = HERE / "OrnWrench2/demos"
CELLS = {"reference": (scs.EP / "evaluation_teleop2", {"episode_000", "episode_001"})}
for _d in sorted(HERE.iterdir()):    # every gain cell with demos/dataset (OrnWrench2: the 2 held-out demos 001, 002 only)
    if (_d / "demos/dataset").is_dir():
        CELLS[_d.name] = (_d / "demos", None)
FAMILIES = [("ft", "F/T, per hole"), ("split", "Vision, split (A: left wrist, B: head + right wrist)"), ("vft", "Vision + F/T, 3 cameras")]
SCOPES = ["whole task", "hole A", "hole B"]


def no_pose(r):
    c = json.loads((r / "config.json").read_text())
    assert c.get("use_pose", c.get("data", {}).get("features", {}).get("use_pose")) is False, f"{r} uses the pose"
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results_plus_ornwrench2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)   # noqa: E731
    runs = {"old": dict(ft=scs.RUNS / "stateful_gru_wrench_enc_20261102_131654", a=scs.latest(scs.SPLIT / "holeA_left_wrist"),
                        b=scs.latest(scs.SPLIT / "holeB_head_right"), vft=scs.RUNS / "vision_ft_gru_w1_nopose_20261102_132038"),
            "new": dict(ft=scs.latest(NEW / "ft_hole", "stateful_gru_wrench_enc_*"), a=scs.latest(NEW / "holeA_left_wrist", "vision_ft_gru_w1_noft_nopose_*"),
                        b=scs.latest(NEW / "holeB_head_right", "vision_ft_gru_w1_noft_nopose_*"), vft=scs.latest(NEW / "vft_3cam", "vision_ft_gru_w1_nopose_*"))}
    for v in runs.values():
        for r in v.values():
            no_pose(r)
    pred = {k: dict(pa=P(v["a"]), pb=P(v["b"]), pv=P(v["vft"]), ft=sg.load_ft(v["ft"])) for k, v in runs.items()}
    MODELS = [(f"{f}|{k}", f"{n} [{k}]") for f, n in FAMILIES for k in ("old", "new")]
    acc, acc_ep, frames = {}, {}, {}
    for cell, (root, only) in CELLS.items():
        cache = args.out / "scores" / re.sub(r"\W+", "_", cell)
        for clip in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            ep = re.match(r"(episode_\d+)_seg\d+_", clip.name).group(1)
            if only and ep not in only:
                continue
            raw = root / "raw" / f"{ep}.npz"
            ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
            idx_of = {int(t): i for i, t in enumerate(ts)}
            raw_idx = np.array([idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32)
            preds = {}
            for k, v in runs.items():
                p = pred[k]
                sa, sb = sg.vision_scores(p["pa"], v["a"], raw, cache), sg.vision_scores(p["pb"], v["b"], raw, cache)
                preds[f"ft|{k}"] = sg.ft_scores(clip, raw_idx, len(ts), *p["ft"])
                preds[f"split|{k}"] = np.stack([sa[:, 0], sb[:, 1]], axis=1)
                preds[f"vft|{k}"] = sg.vision_scores(p["pv"], v["vft"], raw, cache)
            views = {"hole A": (gt[:, 0], lambda q: q[:, 0]), "hole B": (gt[:, 1], lambda q: q[:, 1]),
                     "whole task": (gt.mean(axis=1), lambda q: q.mean(axis=1))}
            for scope, (g_all, pick) in views.items():
                g = g_all[a:b + 1]
                n = len(g)
                steady = np.array([sg.STEADY <= i < n - sg.STEADY and bool((g[i - sg.STEADY:i + sg.STEADY + 1] == g[i]).all()) for i in range(n)])
                for m, _ in MODELS:
                    for store, key in ((acc, (cell, scope, m)), (acc_ep, (cell, ep, scope, m))):
                        store.setdefault(key, new_acc())
                        fusion._accumulate(store[key], pick(preds[m])[a:b + 1], g, steady)
            frames[(cell, ep)] = frames.get((cell, ep), 0) + (b - a + 1)
        print("scored", cell, flush=True)
    rows = {k: metric_row(v) for k, v in acc.items()}
    rows_ep = {k: metric_row(v) for k, v in acc_ep.items()}
    names = list(CELLS)
    md = ["place_middle_cam, old models (8 training eps) vs new models (training + OrnWrench2 ep001-003). No relative pose. "
          "Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed). "
          "All cells are held out for old and new models.", ""]
    for scope in SCOPES:
        md += [f"**{scope}**", "| Model | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for m, name in MODELS:
            md.append(f"| {name} | " + " | ".join(scs.cell(rows[(c, scope, m)]) for c in names) + " |")
        md.append("")
    for scope in SCOPES:
        md += [f"**Per episode, {scope}**", "| Cell / episode | frames | " + " | ".join(n for _, n in MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
        for (c, ep), nfr in sorted(frames.items()):
            md.append(f"| {c} / {ep} | {nfr} | " + " | ".join(scs.cell(rows_ep[(c, ep, scope, m)]) for m, _ in MODELS) + " |")
        md.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text("\n".join(md) + "\n")
    with open(args.out / "comparison.csv", "w", newline="") as f:
        out = [{"cell": k[0], "scope": k[1], "model": k[2], **v} for k, v in rows.items()]
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("\n".join(md)); print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
