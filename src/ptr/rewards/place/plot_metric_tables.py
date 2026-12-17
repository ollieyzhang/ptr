"""Metric tables + bar charts for the fig1 / fig2 model comparisons (place_middle_cam).

Evaluates every model of fig1 (temporal awareness: MLP / TCN / GRU, all vision + relative
pose) and fig2 (input modality: F/T only / pose+vision / pose+vision+F/T, all GRU) over the
clips in ``<eval-dir>/dataset`` and writes, to ``<results-dir>`` (default
``<eval-dir>/eval_results``):

    tables_fig1_fig2.md                     the two tables (suffix _ep0_ep2 with --episodes 0 2)
    images/table1_temporal_awareness.png    bar charts: accuracy, false-positive frames,
    images/table2_input_modality.png        false-negative frames, lag (onset / offset)

Each clip is scored over its own frame range only (the F/T-only model predicts nothing
outside it). Positive = ground truth mean(A, B) >= 1 (both holes inserted); a frame is
predicted positive when P >= THRESHOLD. Lag counts frames (5 Hz, 1 frame = 0.2 s) from the
ground truth turning on / off until P first crosses THRESHOLD / drops below it; onsets the
model never reaches are counted as misses. "Steady" frames: ground truth constant for
STEADY frames on each side -- noise is measured there only.

Usage (repo root):
    .venv/bin/python3 -m src.ptr.rewards.place.plot_metric_tables \\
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

from src.ptr.rewards.place.classifier_common import FeatureScaler
from src.ptr.rewards.place.insertion_gru import _build_model
from src.ptr.rewards.place.plot_clip_comparison import FT_RUN_DIR, _ft_only_prediction, _score

THRESHOLD = 0.85
STEADY = 5

# name -> score key (see plot_clip_comparison.SCORE_SOURCES; "ft_only" is computed live)
TABLE1 = {"MLP, one-step (per-frame)": "vision_pose", "TCN, 5-step window": "vision_tcn",
          "GRU, one-step (whole-episode memory)": "w1_noft"}
TABLE2 = {"F/T only (pose+twist+F/T)": "ft_only", "Pose + vision [GRU]": "w1_noft",
          "Pose + vision + F/T [GRU]": "w1_ft"}

# Validated categorical slots (dataviz reference palette, light mode): blue / orange / aqua /
# magenta. The pose + vision GRU is blue in both charts.
BLUE, ORANGE, AQUA, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"
COLOURS1 = [ORANGE, AQUA, BLUE]
COLOURS2 = [MAGENTA, BLUE, AQUA]
SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"


def compute_metrics(eval_dir: Path, results_dir: Path, keys: list[str],
                    episodes: list[int] | None = None) -> dict:
    ckpt = torch.load(FT_RUN_DIR / "model_final.pt", map_location="cpu", weights_only=False)
    model = _build_model(ckpt["input_dim"], ckpt.get("output_dim", 1))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = FeatureScaler.load(FT_RUN_DIR / "scaler.pkl")

    acc = {k: dict(n=0, ok=0, mae=0.0, fp=0, fn=0, on=[], on_miss=0, off=[], off_miss=0,
                   jit=[], flips=0, steady=0) for k in keys}
    for clip in sorted((eval_dir / "dataset").glob("episode_*_seg*_clean_contact.npz")):
        ep = re.match(r"(episode_\d+)_", clip.name).group(1)
        if episodes is not None and int(ep.split("_")[1]) not in episodes:
            continue
        ts = np.load(eval_dir / "raw" / f"{ep}.npz", allow_pickle=True)["timestamp"].reshape(-1)
        index_of_ts = {int(t): i for i, t in enumerate(ts)}
        clip_ts = np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)
        raw_idx = np.array([index_of_ts[int(t)] for t in clip_ts])
        a, b = raw_idx.min(), raw_idx.max()
        gt = np.load(eval_dir / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(float).mean(axis=1)
        preds = {k: _score(results_dir, k, ep) for k in keys if k != "ft_only"}
        if "ft_only" in keys:
            preds["ft_only"] = _ft_only_prediction(clip, raw_idx, len(ts), model, scaler)

        g = gt[a:b + 1]
        y = g >= 1
        n = len(g)
        steady = np.array([STEADY <= i < n - STEADY
                           and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all()) for i in range(n)])
        for k in keys:
            p = preds[k][a:b + 1]
            pos = p >= THRESHOLD
            m = acc[k]
            m["n"] += n
            m["ok"] += int((pos == y).sum())
            m["mae"] += float(np.abs(p - g).sum())
            m["fp"] += int((pos & ~y).sum())
            m["fn"] += int((~pos & y).sum())
            for i in range(1, n):
                if y[i] and not y[i - 1]:
                    w = np.where(pos[i:])[0]
                    if len(w):
                        m["on"].append(int(w[0]))
                    else:
                        m["on_miss"] += 1
                if y[i - 1] and not y[i]:
                    w = np.where(~pos[i:])[0]
                    if len(w):
                        m["off"].append(int(w[0]))
                    else:
                        m["off_miss"] += 1
                if steady[i] and steady[i - 1]:
                    m["jit"].append(abs(p[i] - p[i - 1]))
                    m["steady"] += 1
                    m["flips"] += int(pos[i] != pos[i - 1])
    return acc


def _mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def table_md(title: str, names: dict, acc: dict) -> list[str]:
    head = ("| Model | Accuracy @0.85 | MAE vs GT | False-positive frames | False-negative frames | "
            "Lag in frames (onset / offset) | Noise: mean abs frame-to-frame change | "
            "Noise: threshold flips per 100 steady frames |\n|---|---|---|---|---|---|---|---|")
    lines = [f"**{title}**", head]
    for name, k in names.items():
        m = acc[k]
        miss = f" ({m['on_miss']} onset missed)" if m["on_miss"] else ""
        lines.append(f"| {name} | {100 * m['ok'] / m['n']:.1f}% | {m['mae'] / m['n']:.3f} | {m['fp']} | "
                     f"{m['fn']} | {_mean(m['on']):.1f} / {_mean(m['off']):.1f}{miss} | "
                     f"{_mean(m['jit']):.3f} | {100 * m['flips'] / m['steady']:.1f} |")
    return lines


def _bars(ax, labels, values, colours, fmt, notes=None, hatch=None):
    x = np.arange(len(values))
    bars = ax.bar(x, values, width=0.62, color=colours, edgecolor=SURFACE, linewidth=2, hatch=hatch)
    top = max(max(values), 1e-9)
    for i, (xi, v) in enumerate(zip(x, values)):
        txt = fmt(v) + (f"\n{notes[i]}" if notes and notes[i] else "")
        ax.text(xi, v + 0.02 * top, txt, ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_ylim(0, top * 1.28)
    return bars


def plot_table(names: dict, colours: list[str], acc: dict, title: str, out: Path) -> None:
    keys = list(names.values())
    labels = list(names.keys())
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6), facecolor=SURFACE)
    panels = [("Accuracy @0.85  (higher is better)", [100 * acc[k]["ok"] / acc[k]["n"] for k in keys], "{:.1f}%"),
              ("False-positive frames  (lower is better)", [acc[k]["fp"] for k in keys], "{:d}"),
              ("False-negative frames  (lower is better)", [acc[k]["fn"] for k in keys], "{:d}")]
    for ax, (ttl, vals, f) in zip(axes[:3], panels):
        _bars(ax, labels, vals, colours, lambda v, f=f: f.format(int(v) if "d" in f else v))
        ax.set_title(ttl, fontsize=10.5, color=INK, loc="left")
    axes[0].set_ylim(0, 112)

    # lag: onset (solid) and offset (hatched) side by side, one bar per model in each group
    ax = axes[3]
    width = 0.24
    top = 1e-9
    for j, (kind, hatch) in enumerate((("on", None), ("off", "///"))):
        for i, k in enumerate(keys):
            v = _mean(acc[k][kind])
            v = 0.0 if np.isnan(v) else v
            top = max(top, v)
            x = j + (i - 1) * width * 1.1
            ax.bar(x, v, width=width, color=colours[i], edgecolor=SURFACE, linewidth=2, hatch=hatch)
            miss = acc[k][f"{kind}_miss"]
            ax.text(x, v + 0.02 * max(top, 1), f"{v:.1f}" + (f"\n+{miss} miss" if miss else ""),
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["onset (GT turns on)", "offset (GT turns off)"], fontsize=9, color=INK2)
    ax.set_ylim(0, max(top, 1) * 1.45)
    ax.set_title("Lag in frames, 1 frame = 0.2 s  (lower is better)", fontsize=10.5, color=INK, loc="left")

    for ax in axes:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c9c8c2")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.yaxis.grid(True, color="#ecebe6", linewidth=0.8)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10,
               labelcolor=INK, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title, fontsize=12, color=INK, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="folder with raw/ and dataset/")
    ap.add_argument("--results-dir", default=None, help="default: <eval-dir>/eval_results")
    ap.add_argument("--episodes", type=int, nargs="+", default=None,
                    help="only these episode numbers (e.g. 0 2); outputs get an _ep0_ep2 suffix")
    args = ap.parse_args()
    eval_dir = Path(args.eval_dir)
    results_dir = Path(args.results_dir) if args.results_dir else eval_dir / "eval_results"
    out_dir = results_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = sorted(set(TABLE1.values()) | set(TABLE2.values()))
    acc = compute_metrics(eval_dir, results_dir, keys, args.episodes)
    suffix = "_" + "_".join(f"ep{e}" for e in args.episodes) if args.episodes else ""
    only = f", episodes {args.episodes}" if args.episodes else ""

    md = (table_md("Table 1 -- temporal awareness (fig 1; vision + relative pose, no F/T)", TABLE1, acc)
          + [""] + table_md("Table 2 -- input modality (fig 2; all GRU)", TABLE2, acc))
    (results_dir / f"tables_fig1_fig2{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    sub = f"threshold {THRESHOLD}, {acc[keys[0]]['n']} frames over the clips of {eval_dir.name}{only}"
    plot_table(TABLE1, COLOURS1, acc, f"Table 1 - temporal awareness (vision + relative pose, no F/T); {sub}",
               out_dir / f"table1_temporal_awareness{suffix}.png")
    plot_table(TABLE2, COLOURS2, acc, f"Table 2 - input modality (all GRU); {sub}",
               out_dir / f"table2_input_modality{suffix}.png")


if __name__ == "__main__":
    main()
