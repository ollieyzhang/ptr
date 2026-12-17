"""Fig 2 (input-modality / sensor-fusion comparison) + its metric table for place_large_cam.

The place_large_cam counterpart of plot_clip_comparison.py's fig2 and plot_metric_tables.py's
table 2, for exactly the three models trained on data/place_large_cam/episodes/training:

  pose + twist + F/T (no vision)      insertion_gru.py run with ONE success output
  pose + vision (one-step, no F/T)    vision_ft_gru.py --no-use-ft run
  pose + vision (one-step) + F/T      vision_ft_gru.py run

All three are StatefulGRU models and all see the relative pose. fig3 compares that single-output
F/T model with the per-hole one (insertion_gru.py --per-hole; its P is the mean of hole A and B).
Ground truth is
mean(A placed, B placed) from ``raw/holes_<episode>.npz``. The two vision models' scores come
from ``vision_ft_gru.py score`` (written to <results-dir>/vision_ft_gru_scores); the F/T model is
run here on each clip.

Writes, to <results-dir> (default <eval-dir>/eval_results):
    images/fig2_fusion_comparison_<episode>_<seg>.png   one per clip
    images/fig3_ft_sensor_holeAB_comparison_<episode>_<seg>.png   F/T single output vs per-hole
    images/fig4_pose_ablation_<episode>_<seg>.png       the pose + vision + F/T model vs the same
                                                        without relative pose vs with pose noise
    tables_fig4_pose.md, images/table3_pose_ablation.png   the metrics of those three
    tables_fig2.md                                      the metric table
    images/table2_input_modality.png                    the metric bar charts
(--only episode_009 episode_010 episode_013_seg01: the table and charts cover just the clips whose
 name starts with one of these, and get the suffix _selected; the figures are still made for every clip)

Usage (repo root, car_assembly env with the CUDA libs on LD_LIBRARY_PATH):
    python -m src.ptr.rewards.place.plot_large_cam_fusion \\
        --eval-dir data/place_large_cam/episodes/evaluation_teleop
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

import importlib

from src.ptr.config import place_large_cam_config as cfg   # main() swaps it for --task
from src.ptr.rewards.place.classifier_common import (FeatureScaler, causal_highpass_wrench,
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _build_model
from src.ptr.rewards.place.plot_clip_comparison import THRESHOLD, _plot
from src.ptr.rewards.place.plot_metric_tables import (COLOURS2, STEADY, _mean, plot_table,
                                                      table_md)

REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS = REPO_ROOT / "data/place_large_cam/runs"
FT_RUN_DIR = RUNS / "stateful_gru_wrench_enc_20261024_114044"        # single success output
FT_HOLE_RUN_DIR = RUNS / "stateful_gru_wrench_enc_20261023_215130"   # per-hole (A, B) outputs
NOFT_RUN = "vision_ft_gru_w1_noft_20261023_215513"
FT_RUN = "vision_ft_gru_w1_20261023_215635"
NOPOSE_RUN = "vision_ft_gru_w1_nopose_20261024_120734"       # vision + twist + F/T, no relative pose
POSENOISE_RUN = "vision_ft_gru_w1_posenoise_20261024_120902"  # as FT_RUN, +-1 cm / +-5 deg yaw noise on the pose

LABEL_FT = "pose + twist + F/T (no vision, single success output) [GRU]"
LABEL_FT_HOLE = "pose + twist + F/T (no vision, mean of A and B) [GRU]"
LABEL_NOFT = "pose + vision (one-step, no F/T) [GRU]"
LABEL_FT_VISION = "pose + vision (one-step) + F/T [GRU]"
# name -> prediction key, in the order of the figure panels / table rows
TABLE2 = {"F/T only (pose+twist+F/T)": "ft_only", "Pose + vision [GRU]": "w1_noft",
          "Pose + vision + F/T [GRU]": "w1_ft"}
# single success output vs hole A/B outputs (mean of A and B), for each input modality
TABLE4 = {"F/T: single output": "ft_only", "F/T: hole A/B": "ft_hole",
          "Pose + vision: single output": "noft_single", "Pose + vision: hole A/B": "w1_noft",
          "Pose + vision + F/T: single output": "ft_single", "Pose + vision + F/T: hole A/B": "w1_ft"}
COLOURS4 = ["#1f9eb7", "#1f5fb7", "#f28e2b", "#c25e00", "#9b59b6", "#5b2c83"]
TABLE3 = {"Pose + vision + F/T": "w1_ft", "Vision + twist + F/T (no pose)": "nopose",
          "Pose (+-1 cm, 5 deg noise) + vision + F/T": "posenoise"}


def _vision_score(results_dir: Path, run: str, episode: str) -> np.ndarray:
    path = results_dir / "vision_ft_gru_scores" / f"vision_ft_gru_{run}_scores_{episode}.npz"
    return np.load(path)["score"].mean(axis=1)


def _ft_prediction(clip_path: Path, raw_idx: np.ndarray, n_raw: int, model, scaler) -> np.ndarray:
    """F/T model P(success) on the raw frame grid, NaN outside the clip; mean over its outputs (A/B or one)."""
    ep = load_twist_wrench_episode(
        clip_path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=True,
        demonstrated_chassis_t_eef_target=cfg.RESET_DEFAULT.demonstrated_chassis_t_eef_target)
    z = scaler.transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()  # (T, K)
    pred = np.full(n_raw, np.nan)
    pred[raw_idx] = probs.mean(axis=1)
    return pred


def _accumulate(m: dict, p: np.ndarray, g: np.ndarray, steady: np.ndarray) -> None:
    """Add one clip's frames to a model's running metrics (plot_metric_tables.compute_metrics' rules)."""
    y, pos, n = g >= 1, p >= THRESHOLD, len(g)
    m["n"] += n
    m["ok"] += int((pos == y).sum())
    m["mae"] += float(np.abs(p - g).sum())
    m["mae_bin"] += float(np.abs(p - y).sum())   # vs the binary "both holes in" target
    m["fp"] += int((pos & ~y).sum())
    m["fn"] += int((~pos & y).sum())
    for i in range(1, n):
        if y[i] and not y[i - 1]:
            w = np.where(pos[i:])[0]
            m["on"].append(int(w[0])) if len(w) else m.__setitem__("on_miss", m["on_miss"] + 1)
        if y[i - 1] and not y[i]:
            w = np.where(~pos[i:])[0]
            m["off"].append(int(w[0])) if len(w) else m.__setitem__("off_miss", m["off_miss"] + 1)
        if steady[i] and steady[i - 1]:
            m["jit"].append(abs(p[i] - p[i - 1]))
            m["steady"] += 1
            m["flips"] += int(pos[i] != pos[i - 1])


def _plot_single_vs_hole(preds: dict, gt: np.ndarray, lo: int, hi: int, title: str, out: Path) -> None:
    """One panel per input modality: ground truth, the single-output model, the hole A/B (mean) model."""
    import matplotlib.pyplot as plt
    x = np.arange(lo, hi + 1)
    rows = [("pose + twist + F/T (no vision)", "ft_only", "ft_hole"),
            ("pose + vision (no F/T)", "noft_single", "w1_noft"),
            ("pose + vision + F/T (all info)", "ft_single", "w1_ft")]
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 9), sharex=True)
    for ax, (name, k_single, k_hole) in zip(axes, rows):
        ax.step(x, gt[lo:hi + 1], where="mid", color="tab:green", linewidth=1.8,
                label="ground truth mean(A placed, B placed)")
        ax.plot(x, preds[k_single][lo:hi + 1], color="tab:red", linewidth=1.4, label="single success output")
        ax.plot(x, preds[k_hole][lo:hi + 1], color="tab:blue", linewidth=1.4, label="hole A/B outputs (mean)")
        ax.axhline(THRESHOLD, color="gray", linestyle="--", linewidth=1, label=f"success_prob_threshold ({THRESHOLD})")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("P(success)")
        ax.set_title(name)
        ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlim(lo, hi)
    axes[-1].set_xlabel("raw episode frame index")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="place_large_cam", choices=["place_large_cam", "place_middle_cam"],
                    help="whose demonstrated_chassis_t_eef_target the relative pose uses (default place_large_cam)")
    ap.add_argument("--eval-dir", required=True, help="folder with raw/ and dataset/")
    ap.add_argument("--results-dir", default=None, help="default: <eval-dir>/eval_results")
    ap.add_argument("--pad", type=int, default=15, help="frames shown around the clip")
    ap.add_argument("--still-steps", type=int, default=0,
                    help="shade the first N raw frames of every figure as the still phase (zero command), e.g. 20 for "
                         "the hold-then-random gain-robustness trials; 0 = none (default)")
    ap.add_argument("--runs-dir", default=None,
                    help="folder of the models to score (default data/place_large_cam/runs); with it the "
                         "run names below must be given and the pose ablation (fig4/table 3) is skipped")
    ap.add_argument("--ft-run", default=None, help="F/T single-output run folder name in --runs-dir")
    ap.add_argument("--ft-hole-run", default=None, help="F/T per-hole run folder name in --runs-dir")
    ap.add_argument("--noft-run", default=None, help="pose + vision (no F/T) run folder name")
    ap.add_argument("--ft-vision-run", default=None, help="pose + vision + F/T run folder name")
    ap.add_argument("--noft-single-run", default=None,
                    help="pose + vision (no F/T) SINGLE-output run folder name: adds fig5 + table 4 "
                         "(single output vs hole A/B for each modality)")
    ap.add_argument("--ft-vision-single-run", default=None, help="pose + vision + F/T single-output run")
    ap.add_argument("--only", nargs="+", default=None, metavar="PREFIX",
                    help="table/charts over only the clips whose name (e.g. episode_013_seg01) starts "
                         "with one of these; outputs get the suffix _selected")
    args = ap.parse_args()
    global cfg
    cfg = importlib.import_module(f"src.ptr.config.{args.task}_config")
    eval_dir = Path(args.eval_dir)
    results_dir = Path(args.results_dir) if args.results_dir else eval_dir / "eval_results"
    out_dir = results_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    def load_ft(run_dir: Path):
        ckpt = torch.load(run_dir / "model_final.pt", map_location="cpu", weights_only=False)
        net = _build_model(ckpt["input_dim"], ckpt.get("output_dim", 1))
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()
        return net, FeatureScaler.load(run_dir / "scaler.pkl")

    ablation = args.runs_dir is None
    if ablation:
        ft_dir, ft_hole_dir, noft_run, ft_run = FT_RUN_DIR, FT_HOLE_RUN_DIR, NOFT_RUN, FT_RUN
    else:
        runs = Path(args.runs_dir)
        names = [args.ft_run, args.ft_hole_run, args.noft_run, args.ft_vision_run]
        if not all(names):
            ap.error("--runs-dir needs --ft-run, --ft-hole-run, --noft-run and --ft-vision-run")
        ft_dir, ft_hole_dir, noft_run, ft_run = runs / names[0], runs / names[1], names[2], names[3]
    model, scaler = load_ft(ft_dir)
    model_hole, scaler_hole = load_ft(ft_hole_dir)

    single = bool(args.noft_single_run and args.ft_vision_single_run)
    keys = sorted(set(TABLE2.values()) | (set(TABLE3.values()) if ablation else set())
                  | (set(TABLE4.values()) if single else set()))
    still = (0, args.still_steps - 1) if args.still_steps > 0 else None
    acc = {k: dict(n=0, ok=0, mae=0.0, mae_bin=0.0, fp=0, fn=0, on=[], on_miss=0, off=[], off_miss=0,
                   jit=[], flips=0, steady=0) for k in keys}
    for clip_path in sorted((eval_dir / "dataset").glob("episode_*_seg*_clean_contact.npz")):
        episode, seg = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name).groups()
        tag = f"{episode}_{seg}"
        raw_ts = np.load(eval_dir / "raw" / f"{episode}.npz", allow_pickle=True)["timestamp"].reshape(-1)
        n_raw = raw_ts.shape[0]
        index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
        clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
        raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
        a, b = int(raw_idx.min()), int(raw_idx.max())
        lo, hi = max(0, a - args.pad), min(n_raw - 1, b + args.pad)
        gt = np.load(eval_dir / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)

        preds = {"ft_only": _ft_prediction(clip_path, raw_idx, n_raw, model, scaler),
                 "w1_noft": _vision_score(results_dir, noft_run, episode),
                 "w1_ft": _vision_score(results_dir, ft_run, episode)}
        if single:
            preds["ft_hole"] = _ft_prediction(clip_path, raw_idx, n_raw, model_hole, scaler_hole)
            preds["noft_single"] = _vision_score(results_dir, args.noft_single_run, episode)
            preds["ft_single"] = _vision_score(results_dir, args.ft_vision_single_run, episode)
            _plot_single_vs_hole(preds, gt, lo, hi, f"{tag}: single success output vs hole A/B outputs, "
                                 "for each input modality", out_dir / f"fig5_single_vs_holeAB_{tag}.png")
        if ablation:
            preds["nopose"] = _vision_score(results_dir, NOPOSE_RUN, episode)
            preds["posenoise"] = _vision_score(results_dir, POSENOISE_RUN, episode)
        _plot([(LABEL_FT, preds["ft_only"], "tab:cyan"),
               (LABEL_NOFT, preds["w1_noft"], "tab:orange"),
               (LABEL_FT_VISION, preds["w1_ft"], "tab:purple")],
              gt, lo, hi, f"{tag}: modality comparison under StatefulGRU (pose always present)",
              out_dir / f"fig2_fusion_comparison_{tag}.png", (12, 9), 140, still=still)

        ft_hole = _ft_prediction(clip_path, raw_idx, n_raw, model_hole, scaler_hole)
        _plot([(LABEL_FT, preds["ft_only"], "tab:cyan"),
               (LABEL_FT_HOLE, ft_hole, "tab:blue")],
              gt, lo, hi, f"{tag}: F/T sensor model -- single success output vs hole A/B outputs",
              out_dir / f"fig3_ft_sensor_holeAB_comparison_{tag}.png", (12, 6.5), 140, still=still)

        if ablation:
            _plot([(LABEL_FT_VISION, preds["w1_ft"], "tab:purple"),
                   ("vision + twist + F/T, NO relative pose [GRU]", preds["nopose"], "tab:green"),
                   ("pose (+-1 cm, +-5 deg yaw noise) + vision + F/T [GRU]", preds["posenoise"], "tab:red")],
                  gt, lo, hi, f"{tag}: effect of the relative pose (removed / noisy) with vision + F/T",
                  out_dir / f"fig4_pose_ablation_{tag}.png", (12, 9), 140, still=still)

        if args.only and not any(tag.startswith(prefix) for prefix in args.only):
            continue
        # Each clip is scored over its own frame range only (the F/T model predicts nothing outside it).
        g = gt[a:b + 1]
        n = len(g)
        steady = np.array([STEADY <= i < n - STEADY
                           and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all()) for i in range(n)])
        for k in keys:
            _accumulate(acc[k], preds[k][a:b + 1], g, steady)

    suffix = "_selected" if args.only else ""
    only = f", clips {args.only}" if args.only else ""
    md = table_md(f"Table 2 -- input modality (fig 2; all GRU), {args.task}{only}", TABLE2, acc)
    (results_dir / f"tables_fig2{suffix}.md").write_text("\n".join(md) + "\n")
    if ablation:
        md3 = table_md(f"Table 3 -- relative pose removed / noisy (fig 4; all GRU), {args.task}{only}",
                       TABLE3, acc)
        (results_dir / f"tables_fig4_pose{suffix}.md").write_text("\n".join(md3) + "\n")
        print("\n".join(md3))
    print("\n".join(md))
    if single:
        md4 = table_md(f"Table 4 -- single success output vs hole A/B outputs, per input modality "
                       f"(fig 5; all GRU), {args.task}{only}", TABLE4, acc)
        md4 += ["", "MAE vs the binary 'both holes in' target (the table's MAE column is vs mean(A, B)):", "",
                "| Model | MAE vs binary GT |", "|---|---|"]
        md4 += [f"| {name} | {acc[k]['mae_bin'] / acc[k]['n']:.3f} |" for name, k in TABLE4.items()]
        (results_dir / f"tables_fig5_single_vs_holeAB{suffix}.md").write_text("\n".join(md4) + "\n")
        print("\n".join(md4))
    sub = f"threshold {THRESHOLD}, {acc[keys[0]]['n']} frames over the clips of {eval_dir.name}{only}"
    plot_table(TABLE2, COLOURS2, acc, f"Table 2 - input modality (all GRU), {args.task}; {sub}",
               out_dir / f"table2_input_modality{suffix}.png")
    if single:
        plot_table(TABLE4, COLOURS4, acc, f"Table 4 - single output vs hole A/B, {args.task}; {sub}",
                   out_dir / f"table4_single_vs_holeAB{suffix}.png")
    if ablation:
        plot_table(TABLE3, COLOURS2, acc,
                   f"Table 3 - relative pose removed / noisy (all GRU), {args.task}; {sub}",
                   out_dir / f"table3_pose_ablation{suffix}.png")


if __name__ == "__main__":
    main()
