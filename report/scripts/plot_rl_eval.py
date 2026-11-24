#!/usr/bin/env python3
"""Evaluation of the online-RL policies: success with the mobile base at the training position and after it was moved.

One dot per evaluation (k successes out of n trials) with a Wilson 95% interval. Hollow diamonds show the success
rate at the end of training (autonomous, last 30 episodes, from the actor CSV) as a separate quantity: it is
judged by the learned success classifier and is NOT an evaluation result.

Evaluation counts are typed in EVAL below. They were told by Yan on 2026-11-11 (not computed from logs) and are copied
from src/ptr/training/place_rl_main_ckpts/*/SETUP.md. "approx" = the source says "about" / "around"; the exact count is
unknown. Replace k and set approx=False when the exact count is known.

Usage (repo root):
    .venv/bin/python report/scripts/plot_rl_eval.py
Outputs: report/images/rl/policy/eval_base_moved.{pdf,png}, _data.csv, _caption.txt  (--out to change)
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CKPT = REPO / "src/ptr/training/place_rl_main_ckpts"
sys.path.insert(0, str(REPO / "src/ptr/tests"))
import plot_onlinerl_loop as pol  # noqa: E402  (reuses the episode summary of the actor CSVs; also sets its own rcParams)

BLUE, RED, GRAY = "#4477AA", "#EE6677", "#555555"      # Paul Tol "bright", as in the other report figures
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "cm", "text.usetex": False,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.5, "grid.linewidth": 0.4, "lines.linewidth": 1.0, "legend.frameon": False,
    "ytick.direction": "in", "ytick.right": True, "ytick.major.width": 0.5, "xtick.major.width": 0.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
}

# label, run folder (for the training reference), training base, base moved. (k, n, approx) or None = not tested.
EVAL = [
    dict(label="Small v4\n+ position noise", run="place_small/place_small_20260910v4", train=None, moved=(10, 10, False)),
    dict(label="Small v4\n+ yaw 10°", run="place_small/place_small_20260910v4", train=None, moved=(5, 10, False), no_ref=True),
    dict(label="Small v9\n(random start)", run="place_small/place_small_jumpstart_20260924v9", train=(9, 10, True), moved=(9, 10, True)),
    dict(label="Medium v6.1", run="place_middle/place_middle_jumpstart_20261016v6.1", train=(7, 10, False), moved=(3, 10, False)),
    dict(label="Large v2.1", run="place_large/place_large_jumpstart_20261010v2.1", train=(6, 10, True), moved=(0, 10, False)),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def training_success(run: str, last: int = 30) -> dict:
    """Success rate over the last `last` episodes of the run (all actor CSV phases): autonomous and raw."""
    paths = pol.find_run_csvs(CKPT / run, "onlinerl_actor")
    data, _, _ = pol.load_csv_sequence(paths)
    _, _, _, success, intervened, _, _ = pol._episode_summary(data)
    ended = success[-last:]
    auto = (success & ~intervened)[-last:]
    return dict(n=int(ended.size), autonomous=float(auto.mean()), raw=float(ended.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "report/images/rl/policy")
    ap.add_argument("--last", type=int, default=30, help="episodes at the end of training for the training reference")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows, ref_cache = [], {}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.0, 3.4))
        dx = 0.17
        for i, e in enumerate(EVAL):
            if e["run"] not in ref_cache:
                ref_cache[e["run"]] = training_success(e["run"], a.last)
            for cond, off, color, marker, name in (("train", -dx, BLUE, "o", "Training base"), ("moved", dx, RED, "s", "Base moved")):
                v = e[cond]
                if v is None:
                    ax.text(i + off, 0.04, "not\ntested", ha="center", va="bottom", fontsize=6.5, color=GRAY)
                    rows.append(dict(run=e["run"], case=e["label"].replace("\n", " "), condition=name, k="", n="", approx="", lo="", hi=""))
                    continue
                k, n, approx = v
                lo, hi = wilson(k, n)
                eb = ax.errorbar(i + off, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt=marker, color=color, markersize=4.5,
                                 markeredgecolor="white", markeredgewidth=0.4, elinewidth=1.0, capsize=2.5, capthick=0.8,
                                 zorder=3, label=name)
                if approx:                                  # dashed interval = count reported as "about" / "around"
                    for lc in eb[2]:
                        lc.set_linestyle((0, (3, 2)))
                ax.text(i + off + 0.045, k / n, ("≈" if approx else "") + f"{k}/{n}", fontsize=6.5, va="center", ha="left", color=color)
                rows.append(dict(run=e["run"], case=e["label"].replace("\n", " "), condition=name, k=k, n=n, approx=approx,
                                 lo=round(lo, 3), hi=round(hi, 3)))
            if not e.get("no_ref"):
                r = ref_cache[e["run"]]
                ax.plot(i, r["autonomous"], marker="D", markersize=4.5, markerfacecolor="white", markeredgecolor=GRAY,
                        markeredgewidth=0.9, linestyle="none", zorder=2, label="End of training (last %d episodes)" % a.last)
                rows.append(dict(run=e["run"], case=e["label"].replace("\n", " "), condition="End of training (autonomous)",
                                 k=round(r["autonomous"] * r["n"]), n=r["n"], approx=False, lo="", hi="", raw_success=round(r["raw"], 3)))
        ax.set_xticks(range(len(EVAL)))
        ax.set_xticklabels([e["label"] for e in EVAL])
        ax.set_xlim(-0.6, len(EVAL) - 0.4)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_yticklabels([f"{int(v * 100)}" for v in np.linspace(0, 1, 6)])
        ax.set_ylabel("Success rate (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.axvline(1.5, color=GRAY, linewidth=0.4, linestyle=":")       # small v4 / the rest
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        order = [k for k in uniq if k == "Training base"] + [k for k in uniq if k == "Base moved"] + [k for k in uniq if k.startswith("End")]
        ax.legend([uniq[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
        fig.tight_layout()
        fig.savefig(a.out / "eval_base_moved.pdf", bbox_inches="tight")
        fig.savefig(a.out / "eval_base_moved.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fields = ["run", "case", "condition", "k", "n", "approx", "lo", "hi", "raw_success"]
    with open(a.out / "eval_base_moved_data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (a.out / "eval_base_moved_caption.txt").write_text(
        "Evaluation of the online-RL policies with the mobile base at the training position (blue) and after the base was moved (red). "
        "Each dot is k successes in n = 10 trials with its Wilson 95% interval; dashed bars and the prefix ≈ mark counts reported as "
        "'about' or 'around'. Hollow diamonds are the autonomous success rate over the last "
        f"{a.last} training episodes, judged by the learned success classifier (not an evaluation). "
        "Small v4 was evaluated only after a base move, with added position noise (x 0.01 m, y 0.02 m) or yaw noise (10 deg); "
        "its base-fixed result was not measured. Small v4 was trained from a fixed start, small v9 from random starts "
        "(x, y, yaw); medium used the demonstration compliance gains and the others the default gains. "
        "Checkpoint, evaluation dates and exact counts are not recorded. TODO: confirm counts and checkpoint.\n")
    print("wrote", a.out / "eval_base_moved.png")


if __name__ == "__main__":
    main()
