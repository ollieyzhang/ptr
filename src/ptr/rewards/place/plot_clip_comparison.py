"""Per-segment comparison figures for an evaluation folder (place_middle_cam).

For every clip in ``<eval-dir>/dataset`` writes four figures to
``<results-dir>/images`` (default ``<eval-dir>/eval_results``), zoomed to the clip's raw-frame range (+ ``--pad``):

  fig1: pure-vision models with relative pose -- one-step MLP, 5-step TCN, and one-step
        GRU (the same model as fig2's 2nd panel).
  fig1_vision_w_o_pose_info: the one-step vision MLP without vs with relative pose.
  fig2: modality comparison under StatefulGRU -- pose+F/T+twist (no vision, single success
        output), then
        pose+vision (no F/T), pose+vision+F/T one-step.
  fig3: F/T sensor only (pose+twist+F/T, no vision) -- single success output vs the
        per-hole model's mean of hole A and hole B.

Ground truth is mean(A placed, B placed) from ``raw/holes_<episode>.npz``; every
prediction is the mean over holes. Needs the score files the ``score``
subcommands of image_head / image_tcn / vision_ft_gru write into the
results dir (see SCORE_SOURCES), and a StatefulGRU run for the F/T arm.

Usage (repo root):
    .venv/bin/python3 -m src.ptr.rewards.place.plot_clip_comparison \\
        --eval-dir data/place_middle_cam/episodes/evaluation_teleop2
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.ptr.config import place_middle_cam_config as cfg
from src.ptr.rewards.place.classifier_common import (FeatureScaler, causal_highpass_wrench,
                                                     load_twist_wrench_episode)
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _build_model

REPO_ROOT = Path(__file__).resolve().parents[4]
# F/T-only model: one combined success output, no per-hole (A/B) split.
FT_RUN_DIR = REPO_ROOT / "data/place_middle_cam/runs/stateful_gru_wrench_enc_20261022_165736"
# F/T-only per-hole model: outputs hole A and hole B (fig3 plots their mean).
FT_HOLE_RUN_DIR = REPO_ROOT / "data/place_middle_cam/runs/stateful_gru_wrench_enc_20261022_175545"
THRESHOLD = 0.85

# (score subfolder of the results dir, file name template with {ep})
SCORE_SOURCES = {
    "vision": ("raw_vision_scores", "vision_scores_{ep}.npz"),
    "vision_pose": ("raw_vision_pose_scores", "vision_scores_{ep}.npz"),
    "vision_tcn": ("vision_tcn_scores", "vision_tcn_image_tcn_20261022_193236_scores_{ep}.npz"),
    "w1_noft": ("vision_ft_gru_scores",
                "vision_ft_gru_vision_ft_gru_w1_noft_20261022_192908_scores_{ep}.npz"),
    "w1_ft": ("vision_ft_gru_scores",
              "vision_ft_gru_vision_ft_gru_w1_20261022_190738_scores_{ep}.npz"),
    "w5_ft": ("vision_ft_gru_scores",
              "vision_ft_gru_vision_ft_gru_w5_20261022_191806_scores_{ep}.npz"),
}


def _score(results_dir: Path, key: str, episode: str) -> np.ndarray:
    folder, name = SCORE_SOURCES[key]
    return np.load(results_dir / folder / name.format(ep=episode))["score"].mean(axis=1)


def _ft_only_prediction(clip_path: Path, raw_idx: np.ndarray, T: int, model, scaler) -> np.ndarray:
    ep = load_twist_wrench_episode(
        clip_path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA),
        twist_source=TWIST_SOURCE, use_pose=True,
        demonstrated_chassis_t_eef_target=cfg.RESET_DEFAULT.demonstrated_chassis_t_eef_target)
    z = scaler.transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()  # (T, K)
    probs = probs.mean(axis=1)  # per-hole (A, B) outputs -> their mean; a single output stays as is
    pred = np.full(T, np.nan)
    pred[raw_idx] = probs
    return pred


def _plot(arms, gt, lo, hi, title, out, figsize, dpi, still=None, gt_label="ground truth mean(A placed, B placed)"):
    """``still`` = (first, last) raw frame of a still phase (zero command) to shade in every panel, or None."""
    x = np.arange(lo, hi + 1)
    fig, axes = plt.subplots(len(arms), 1, figsize=figsize, sharex=True)
    for ax, (label, pred, color) in zip(np.atleast_1d(axes), arms):
        if still is not None and still[0] <= hi and still[1] >= lo:
            ax.axvspan(max(still[0], lo) - 0.5, min(still[1], hi) + 0.5, color="0.85", alpha=0.8,
                       label=f"still phase (zero command, steps {still[0]}-{still[1]})")
        ax.step(x, gt[lo:hi + 1], where="mid", color="tab:green", linewidth=1.8,
                label=gt_label)
        ax.plot(x, pred[lo:hi + 1], color=color, linewidth=1.4, label=label)
        ax.axhline(THRESHOLD, color="gray", linestyle="--", linewidth=1,
                   label=f"success_prob_threshold ({THRESHOLD})")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("P(success)")
        ax.set_title(label)
        ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlim(lo, hi)
    axes[-1].set_xlabel("raw episode frame index")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="folder with raw/ and dataset/")
    ap.add_argument("--results-dir", default=None,
                    help="scores are read from / images/ written to here "
                         "(default: <eval-dir>/eval_results)")
    ap.add_argument("--pad", type=int, default=15, help="frames shown around the clip")
    ap.add_argument("--ft-run-dir", default=str(FT_RUN_DIR))
    args = ap.parse_args()
    eval_dir = Path(args.eval_dir)
    results_dir = Path(args.results_dir) if args.results_dir else eval_dir / "eval_results"
    out_dir = results_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    def load_ft(run_dir):
        run_dir = Path(run_dir)
        ckpt = torch.load(run_dir / "model_final.pt", map_location="cpu", weights_only=False)
        net = _build_model(ckpt["input_dim"], ckpt.get("output_dim", 1))
        net.load_state_dict(ckpt["model_state_dict"])
        net.eval()
        return net, FeatureScaler.load(run_dir / "scaler.pkl")

    model, scaler = load_ft(args.ft_run_dir)
    model_hole, scaler_hole = load_ft(FT_HOLE_RUN_DIR)

    for clip_path in sorted((eval_dir / "dataset").glob("episode_*_seg*_clean_contact.npz")):
        m = re.match(r"(episode_\d+)_(seg\d+)_", clip_path.name)
        episode, seg = m.group(1), m.group(2)
        tag = f"{episode}_{seg}"
        raw_ts = np.load(eval_dir / "raw" / f"{episode}.npz", allow_pickle=True)["timestamp"].reshape(-1)
        T = raw_ts.shape[0]
        index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
        clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
        raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
        lo, hi = max(0, int(raw_idx.min()) - args.pad), min(T - 1, int(raw_idx.max()) + args.pad)
        gt = np.load(eval_dir / "raw" / f"holes_{episode}.npz")["hole_filled"].astype(np.float32).mean(axis=1)

        _plot([("vision (one-step) + relative pose [MLP, per-frame]", _score(results_dir, "vision_pose", episode), "tab:purple"),
               ("vision (5-step) + relative pose [TCN]", _score(results_dir, "vision_tcn", episode), "tab:red"),
               ("vision (one-step) + relative pose [GRU]", _score(results_dir, "w1_noft", episode), "tab:blue")],
              gt, lo, hi, f"{tag}: pure-vision classifier -- effect of temporal awareness (no F/T)",
              out_dir / f"fig1_vision_comparison_{tag}.png", (12, 9), 130)

        _plot([("vision (one-step, no pose) [MLP, per-frame]", _score(results_dir, "vision", episode), "tab:orange"),
               ("vision (one-step) + relative pose [MLP, per-frame]", _score(results_dir, "vision_pose", episode), "tab:purple")],
              gt, lo, hi, f"{tag}: pure-vision classifier -- with vs without relative pose",
              out_dir / f"fig1_vision_w_o_pose_info_{tag}.png", (12, 6.5), 130)

        ft_only = _ft_only_prediction(clip_path, raw_idx, T, model, scaler)
        _plot([("pose + twist + F/T (no vision, single success output) [GRU]", ft_only, "tab:cyan"),
               ("pose + vision (one-step, no F/T) [GRU]", _score(results_dir, "w1_noft", episode), "tab:orange"),
               ("pose + vision (one-step) + F/T [GRU]", _score(results_dir, "w1_ft", episode), "tab:purple")],
              gt, lo, hi, f"{tag}: modality comparison under StatefulGRU (pose always present)",
              out_dir / f"fig2_fusion_comparison_{tag}.png", (12, 9), 140)

        ft_hole = _ft_only_prediction(clip_path, raw_idx, T, model_hole, scaler_hole)
        _plot([("pose + twist + F/T (no vision, single success output) [GRU]", ft_only, "tab:cyan"),
               ("pose + twist + F/T (no vision, mean of A and B) [GRU]", ft_hole, "tab:blue")],
              gt, lo, hi, f"{tag}: F/T sensor model -- single success output vs hole A/B outputs",
              out_dir / f"fig3_ft_sensor_holeAB_comparison_{tag}.png", (12, 6.5), 140)


if __name__ == "__main__":
    main()
