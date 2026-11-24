#!/usr/bin/env python3
"""place_large_cam: are the success classifiers robust to STIFFER ORIENTATION gains? (teleop episodes, speed 0.2)

Gain cells (translation gains stay 16/16, wrench 0.05; rotation entries are x, y, z):
    demo       rot wrench 4, rot pose/vel 4/8      the gains of the reward-model training demos (the reference)
    wrench2    rot wrench 2, rot pose/vel 4/8      wrench gain stiffer only
    pose16     rot wrench 4, rot pose/vel 16/16    pose + velocity gain stiffer only
    default    rot wrench 2, rot pose/vel 16/16    both stiffer = the robot's default gains
All four have zeta = Gv / (2 sqrt(Gp)) = 2 in rotation.

Models (the current ones, all trained on episodes/training2, no relative pose):
    ft_hole       F/T GRU, per-hole outputs                 whole task = mean of the two holes
    ft            F/T GRU, one whole-task output            (whole-task scope only)
    split_vision  hole A = left wrist camera, hole B = head camera (vision only)
    vft_3cam      Vision + F/T GRU, 3 cameras, per-hole outputs

Input, one folder per cell, same layout as data/place_large_cam/episodes/<set>/ (ripped with the camera pipeline and
hole-labelled with the per-hole labeling tool):
    <root>/<cell>/raw/episode_NNN.npz, raw/holes_episode_NNN.npz
    <root>/<cell>/dataset/episode_NNN_segKK_clean_contact.npz
Default root: <this folder>/orientation_gains. Or give folders with --cell NAME=PATH (repeatable; the order of the
flags is the order of the tables). The reference cell is --ref (default: the first cell, "demo").

Outputs (--out, default <this folder>/comparison_orientation_gains):
    tables_by_cell.md   accuracy, FP, FN, lag per cell / scope / model (pooled over the cell's episodes)
    per_episode.md      the same per episode (the spread between the episodes is the only noise estimate there is)
    verdict.md          robust / degraded against the reference cell (rule below)
    signals.md          raw-signal check: what the gains changed (force / torque / angular twist RMS per cell)
    comparison.csv      all numbers

Verdict rule ("robust" = similar or better in accuracy, FP, FN and lag): for every metric the cell must be better than
the reference or worse by at most a margin. --margin-mode fixed (default): the margin is the placeholder value
--floor-acc 5 points, --floor-rate 3 per 100 frames, --floor-lag 2 frames (choose your own). --margin-mode spread: the
margin is max(|difference between the reference cell's episodes|, floor); teleop episodes differ in motion, so that
spread can be very wide. A lag that is "never" (onsets missed that the reference
detected) is degraded. FP / FN are rates per 100 frames, so cells with different lengths compare. A gain in one metric
does not cancel a loss in another.

Usage (repo root, car_assembly env, GPU):
    python src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam/score_orientation_gains.py
    python .../score_orientation_gains.py --cell demo=<dir> --cell default=<dir> --out <dir>
"""
import argparse
import csv
import importlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_REPO_ROOT = HERE.parents[6]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(HERE.parents[2] / "grasping_pose/reward_model/place_large_cam"))
import score_grasp_pose_models as sg   # noqa: E402  (metric helpers, F/T and vision scorers)
from src.ptr.rewards.place.classifier_common import causal_highpass_wrench   # noqa: E402
from src.ptr.rewards.place.insertion_gru import WRENCH_HIGHPASS_ALPHA   # noqa: E402

fusion, new_acc, metric_row = sg.fusion, sg.new_acc, sg.metric_row
RUNS = _REPO_ROOT / "data/place_large_cam/runs_training2_nopose"
SPLIT = _REPO_ROOT / "data/place_large_cam/runs_training2_camsplit"
DEFAULT_ROOT = HERE / "orientation_gains"
DEFAULT_CELLS = ["demo", "wrench2", "pose16", "default"]
CELL_NOTES = {"demo": "rot wrench 4, pose/vel 4/8 (training demos)", "wrench2": "rot wrench 2, pose/vel 4/8",
              "pose16": "rot wrench 4, pose/vel 16/16", "default": "rot wrench 2, pose/vel 16/16 (robot default)",
              "wrench2pose16": "rot wrench 2, pose/vel 16/16 (robot default)",
              "trans4_8": "trans pose/vel 4/8 (zeta 2), rotation = demo gains",
              "trans4_16": "trans pose/vel 4/16 (zeta 4), rotation = demo gains",
              "trans16_32": "trans pose/vel 16/32 (zeta 4), rotation = demo gains"}
MODELS = ["ft_hole", "ft", "split_vision", "vft_3cam"]
LABELS = {"ft_hole": "F/T (per-hole outputs)", "ft": "F/T (whole-task output)",
          "split_vision": "Vision, split (A: left wrist, B: head)", "vft_3cam": "Vision + F/T, 3 cameras",
          "split_ft": "Vision + F/T, split (A: left wrist + F/T, B: head + F/T)"}
SCOPES = ["hole A", "hole B", "whole task"]
METRICS = ["accuracy", "fp_rate", "fn_rate", "lag"]   # higher is better only for accuracy


def latest(parent: Path) -> Path:
    return sorted(parent.glob("vision_ft_gru_w1_noft_nopose_*"))[-1]


def latest_any(parent: Path) -> Path:
    return sorted(parent.glob("vision_ft_gru_w1_nopose_*"))[-1]


def cell_str(r: dict) -> str:
    if r["frames"] == 0:
        return "-"
    lag = "never" if np.isnan(r["lag_onset"]) else f"{r['lag_onset']:.1f}"
    return f"{r['accuracy_pct']:.1f}%, {r['fp_frames']}, {r['fn_frames']}, {lag}{'*' if r['onset_missed'] else ''}"


def rates(r: dict, n_on: int) -> dict:
    """The four verdict metrics of a metric_row; lag is inf when onsets were missed and none detected."""
    n = max(r["frames"], 1)
    lag = r["lag_onset"]
    if n_on == 0 and r["onset_missed"] == 0:
        lag = np.nan          # no onset in the data: lag not applicable
    elif np.isnan(lag):
        lag = np.inf          # onsets exist but none detected
    return {"accuracy": r["accuracy_pct"], "fp_rate": 100 * r["fp_frames"] / n, "fn_rate": 100 * r["fn_frames"] / n,
            "lag": lag, "missed": r["onset_missed"]}


def signal_stats(clip_path: Path, a: int, b: int) -> dict:
    """RMS of the high-passed force / torque and of the logged twist over one clip (what the gains change)."""
    d = np.load(clip_path, allow_pickle=True)
    w = causal_highpass_wrench(d["wrench_at_TCP"], alpha=WRENCH_HIGHPASS_ALPHA).reshape(-1, 6)
    tw = d["arm_action_without_compliance"]
    return {"n": len(tw), "f_sq": float((w[:, :3] ** 2).sum()), "t_sq": float((w[:, 3:] ** 2).sum()), "w_n": len(w),
            "v_sq": float((tw[:, :3] ** 2).sum()), "om_sq": float((tw[:, 3:] ** 2).sum())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder with one sub-folder per cell")
    ap.add_argument("--cell", action="append", default=None, metavar="NAME=PATH",
                    help="explicit cell folder (repeatable); overrides --root")
    ap.add_argument("--cell-episodes", action="append", default=None, metavar="NAME=EP,EP",
                    help="score only these episodes (e.g. 002,003) in this cell (repeatable); overrides --episodes for it")
    ap.add_argument("--runs-set", choices=["training2", "training2.1"], default="training2",
                    help="which trained models to score: training2 (the first four runs) or training2.1 (retrained on "
                         "training2 + training2.1, runs_training2.1_*)")
    ap.add_argument("--with-split-ft", action="store_true",
                    help="(--runs-set training2.1 only) also score the per-hole Vision + F/T pair (A: left wrist + F/T, "
                         "B: head + F/T) as a fifth model")
    ap.add_argument("--ref", default=None, help="reference cell (default: the first cell)")
    ap.add_argument("--out", type=Path, default=HERE / "comparison_orientation_gains")
    ap.add_argument("--score-cache", type=Path, default=None, help="vision score cache (default <out>/scores)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", nargs="*", default=None, help="score only these episodes (e.g. episode_000 episode_001) in every cell")
    ap.add_argument("--margin-mode", choices=["fixed", "spread"], default="fixed",
                    help="fixed: the margin of each metric is the --floor value (default; teleop episodes differ in motion, "
                         "so the spread between two episodes is not a noise estimate); spread: max(|reference episode "
                         "spread|, floor)")
    ap.add_argument("--floor-acc", type=float, default=5.0, help="accuracy margin, points (placeholder, choose it)")
    ap.add_argument("--floor-rate", type=float, default=3.0, help="FP / FN margin, per 100 frames (placeholder)")
    ap.add_argument("--floor-lag", type=float, default=2.0, help="lag margin, frames (placeholder)")
    args = ap.parse_args()

    if args.cell:
        cells = {c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in args.cell}
    else:
        cells = {c: args.root / c for c in DEFAULT_CELLS if (args.root / c / "dataset").exists()}
    if not cells:
        raise SystemExit(f"no cell folders found under {args.root} (need <cell>/raw and <cell>/dataset)")
    ref = args.ref or next(iter(cells))
    if ref not in cells:
        raise SystemExit(f"--ref {ref} is not one of {list(cells)}")
    fusion.cfg = importlib.import_module(f"src.ptr.config.{sg.TASK}_config")
    cache_root = args.score_cache or args.out / "scores"

    if args.runs_set == "training2.1":
        runs = _REPO_ROOT / "data/place_large_cam/runs_training2.1_nopose"
        split = _REPO_ROOT / "data/place_large_cam/runs_training2.1_camsplit"
        run_a, run_b = latest(split / "holeA_left_wrist"), latest(split / "holeB_head")
        run_vft = runs / "vision_ft_gru_w1_nopose_20261105_164441"
        run_ft, run_fth = runs / "stateful_gru_wrench_enc_20261105_163837", runs / "stateful_gru_wrench_enc_20261105_163844"
        run_sfa = latest_any(split / "ft_holeA_left_wrist")
        run_sfb = latest_any(split / "ft_holeB_head")
    else:
        run_a, run_b = latest(SPLIT / "holeA_left_wrist"), latest(SPLIT / "holeB_head")
        run_vft = RUNS / "vision_ft_gru_w1_nopose_20261102_113939"
        run_ft, run_fth = RUNS / "stateful_gru_wrench_enc_20261031_112217", RUNS / "stateful_gru_wrench_enc_20261102_113607"
    P = lambda r: sg.VisionFtGruPredictor(str(r), device=args.device)  # noqa: E731
    pred_a, pred_b, pred_vft = P(run_a), P(run_b), P(run_vft)
    with_sf = args.runs_set == "training2.1" and args.with_split_ft
    if with_sf:
        pred_sfa, pred_sfb = P(run_sfa), P(run_sfb)
        MODELS.append("split_ft")
    ft_net, ft_scaler = sg.load_ft(run_ft)
    fth_net, fth_scaler = sg.load_ft(run_fth)

    # acc[(cell, episode or None, scope, model)]; None = pooled over the cell
    cell_eps = {c.split("=", 1)[0]: c.split("=", 1)[1].split(",") for c in (args.cell_episodes or [])}
    acc, onsets, sig, episodes = {}, {}, {}, {c: [] for c in cells}

    def get(key):
        return acc.setdefault(key, new_acc())

    for cell, root in cells.items():
        for clip_path in sorted((root / "dataset").glob("episode_*_seg*_clean_contact.npz")):
            episode = re.match(r"(episode_\d+)_seg\d+_", clip_path.name).group(1)
            if cell in cell_eps:
                if episode[-3:] not in cell_eps[cell]:
                    continue
            elif args.episodes and episode not in args.episodes:
                continue
            if episode not in episodes[cell]:
                episodes[cell].append(episode)
            raw_path = root / "raw" / f"{episode}.npz"
            raw_ts = np.load(raw_path, allow_pickle=True)["timestamp"].reshape(-1)
            index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
            clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
            raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
            a, b = int(raw_idx.min()), int(raw_idx.max())
            gt = np.load(root / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32)
            cache = cache_root / cell
            sa, sb = sg.vision_scores(pred_a, run_a, raw_path, cache), sg.vision_scores(pred_b, run_b, raw_path, cache)
            preds = {"ft": sg.ft_scores(clip_path, raw_idx, len(raw_ts), ft_net, ft_scaler),
                     "ft_hole": sg.ft_scores(clip_path, raw_idx, len(raw_ts), fth_net, fth_scaler),
                     "split_vision": np.stack([sa[:, 0], sb[:, 1]], axis=1),
                     "vft_3cam": sg.vision_scores(pred_vft, run_vft, raw_path, cache)}
            if with_sf:
                sfa, sfb = sg.vision_scores(pred_sfa, run_sfa, raw_path, cache), sg.vision_scores(pred_sfb, run_sfb, raw_path, cache)
                preds["split_ft"] = np.stack([sfa[:, 0], sfb[:, 1]], axis=1)
            views = {"hole A": (gt[:, 0], lambda p: p[:, 0]), "hole B": (gt[:, 1], lambda p: p[:, 1]),
                     "whole task": (gt.mean(axis=1), lambda p: p.mean(axis=1))}
            for scope, (g_all, pick) in views.items():
                g = g_all[a:b + 1]
                n = len(g)
                steady = np.array([sg.STEADY <= i < n - sg.STEADY and
                                   bool((g[i - sg.STEADY:i + sg.STEADY + 1] == g[i]).all()) for i in range(n)])
                for m in MODELS:
                    if scope != "whole task" and preds[m].shape[1] == 1:
                        continue
                    x = pick(preds[m])[a:b + 1]
                    for key in ((cell, None, scope, m), (cell, episode, scope, m)):
                        fusion._accumulate(get(key), x, g, steady)
            s = signal_stats(clip_path, a, b)
            for key in ((cell, None), (cell, episode)):
                t = sig.setdefault(key, dict(n=0, f_sq=0.0, t_sq=0.0, w_n=0, v_sq=0.0, om_sq=0.0))
                for k in t:
                    t[k] += s[k]

    rows = {k: metric_row(v) for k, v in acc.items()}
    n_on = {k: len(v["on"]) for k, v in acc.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    head = "(cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)"

    # tables
    def table(episode_of_cell):
        md = []
        for scope in SCOPES:
            md += [f"**place_large_cam orientation gains, {scope}** {head}",
                   "| Model | " + " | ".join(f"{c}{'' if e is None else ' ' + e[-3:]}" for c, e in episode_of_cell) + " |",
                   "|---|" + "---|" * len(episode_of_cell)]
            for m in MODELS:
                if scope != "whole task" and m == "ft":
                    continue
                md.append(f"| {LABELS[m]} | " + " | ".join(cell_str(rows[(c, e, scope, m)]) for c, e in episode_of_cell) + " |")
            md.append("")
        return md
    (args.out / "tables_by_cell.md").write_text("\n".join(
        [f"{c}: {CELL_NOTES.get(c, '')}  ({len(episodes[c])} episodes)" for c in cells] + [""] +
        table([(c, None) for c in cells])) + "\n")
    (args.out / "per_episode.md").write_text("\n".join(table([(c, e) for c in cells for e in episodes[c]])) + "\n")

    # verdict
    ref_eps = episodes[ref]
    floors = {"accuracy": args.floor_acc, "fp_rate": args.floor_rate, "fn_rate": args.floor_rate, "lag": args.floor_lag}
    vmd = [f"Reference cell: {ref} ({len(ref_eps)} episodes). robust = for each metric better than the reference or worse "
           "by at most the margin; margin = max(|reference episode spread|, floor).", "",
           f"Margin mode {args.margin_mode}; floors: accuracy {args.floor_acc} points, FP / FN {args.floor_rate} per 100 frames, lag {args.floor_lag} frames.", ""]
    csv_rows = []
    for scope in SCOPES:
        vmd += [f"**{scope}**", "| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |", "|---|---|---|---|---|---|---|"]
        for m in MODELS:
            if scope != "whole task" and m == "ft":
                continue
            rref = rates(rows[(ref, None, scope, m)], n_on[(ref, None, scope, m)])
            margin = {}
            for k in METRICS:
                vals = [rates(rows[(ref, e, scope, m)], n_on[(ref, e, scope, m)])[k] for e in ref_eps]
                vals = [v for v in vals if np.isfinite(v)]
                spread = float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0
                margin[k] = floors[k] if args.margin_mode == "fixed" else max(spread, floors[k])
            for c in cells:
                if c == ref:
                    continue
                rc = rates(rows[(c, None, scope, m)], n_on[(c, None, scope, m)])
                bad = []
                if rc["accuracy"] < rref["accuracy"] - margin["accuracy"]:
                    bad.append("accuracy")
                for k in ("fp_rate", "fn_rate"):
                    if rc[k] > rref[k] + margin[k]:
                        bad.append(k.split("_")[0].upper())
                if np.isfinite(rref["lag"]) or np.isinf(rc["lag"]):
                    if np.isinf(rc["lag"]) and not np.isinf(rref["lag"]):
                        bad.append("lag (missed)")
                    elif np.isfinite(rc["lag"]) and np.isfinite(rref["lag"]) and rc["lag"] > rref["lag"] + margin["lag"]:
                        bad.append("lag")
                verdict = "robust" if not bad else "degraded: " + ", ".join(bad)
                f = lambda v: "-" if np.isnan(v) else ("never" if np.isinf(v) else f"{v:.1f}")  # noqa: E731
                vmd.append(f"| {LABELS[m]} | {c} | {verdict} | {rref['accuracy']:.1f}, {rc['accuracy']:.1f}, {margin['accuracy']:.1f} | "
                           f"{rref['fp_rate']:.1f}, {rc['fp_rate']:.1f}, {margin['fp_rate']:.1f} | "
                           f"{rref['fn_rate']:.1f}, {rc['fn_rate']:.1f}, {margin['fn_rate']:.1f} | "
                           f"{f(rref['lag'])}, {f(rc['lag'])}, {margin['lag']:.1f} |")
                csv_rows.append({"scope": scope, "model": m, "cell": c, "verdict": verdict,
                                 **{f"ref_{k}": rref[k] for k in METRICS}, **{f"cell_{k}": rc[k] for k in METRICS},
                                 **{f"margin_{k}": margin[k] for k in METRICS}})
        vmd.append("")
    (args.out / "verdict.md").write_text("\n".join(vmd) + "\n")
    if csv_rows:
        with open(args.out / "comparison.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)

    # raw-signal check
    smd = ["Raw-signal check, RMS over the clip frames (force / torque: high-passed wrench at the TCP; twist: logged "
           "arm_action_without_compliance, rows 0-2 linear and 3-5 angular). If a cell's signals do not differ from the "
           "reference, a model change there is not caused by the gains.", "",
           "| Cell / episode | frames | force RMS | torque RMS | linear twist RMS | angular twist RMS |", "|---|---|---|---|---|---|"]
    for c in cells:
        for e in [None] + episodes[c]:
            t = sig[(c, e)]
            smd.append(f"| {c}{'' if e is None else ' ' + e[-3:]} | {t['n']} | {np.sqrt(t['f_sq'] / (3 * t['w_n'])):.3f} | "
                       f"{np.sqrt(t['t_sq'] / (3 * t['w_n'])):.3f} | {np.sqrt(t['v_sq'] / (3 * t['n'])):.4f} | "
                       f"{np.sqrt(t['om_sq'] / (3 * t['n'])):.4f} |")
    (args.out / "signals.md").write_text("\n".join(smd) + "\n")
    print((args.out / "verdict.md").read_text())
    print((args.out / "signals.md").read_text())
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
