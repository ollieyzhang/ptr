#!/usr/bin/env python3
"""Radar plots of reward-model robustness: accuracy, false positives, false negatives, responsiveness.

One panel per test condition, one polygon per model. Every axis is a score from 0 to 100 and **100 = best**
(outer ring), so a larger area is a better model.

    top     Accuracy score        = 100 * (1 - (100 - accuracy) / ERR_CAP)
    right   FN score              = 100 * (1 - FN share of frames / ERR_CAP)
    bottom  Responsiveness score  = lag mapped to 0-100 (rule below)
    left    FP score              = 100 * (1 - FP share of frames / ERR_CAP)
ERR_CAP (--err-cap, default 20) is the share of wrong frames that counts as 0; use 100 for plain percent.

Responsiveness (onset lag in frames, 5 Hz):
    lag <= LAG_DEFAULT -> 100   (the unavoidable lag of the GRU network is removed)
    lag >= LAG_MAX     ->   0
    in between         -> linear;   "never detected" -> 0

Input: the markdown result tables already written by the scorers. A cell looks like
"85.2%, 22, 43, 6.0" = accuracy, FP frames, FN frames, onset lag (a trailing * = some onsets missed).
The number of frames is not in the tables; it is recovered as N = (FP + FN) / (1 - accuracy), so FP and FN shares
carry the rounding error of the accuracy (0.1 point). Mapped values are saved next to each figure (_scores.csv).

Style: the rcParams below copy SciencePlots (garrettj403/SciencePlots, MIT) `science` + `no-latex`
(inward ticks, thin lines, no legend frame, serif STIX text, Computer Modern math) and its `bright` cycle,
which is Paul Tol's colour-blind-safe set. No LaTeX install and no extra package needed. Models also differ
by marker and line style, so the figure survives black-and-white print.

Usage (repo root, repo .venv has matplotlib):
    .venv/bin/python report/scripts/plot_reward_radar.py                 # all presets
    .venv/bin/python report/scripts/plot_reward_radar.py --preset markers --lag-default 4 --lag-max 25
    .venv/bin/python report/scripts/plot_reward_radar.py --md FILE --section "whole task" --cols unshifted "no markers" --name my_fig
Outputs: report/images/radar_<name>.{pdf,png}, _scores.csv, _caption.txt (paste into the LaTeX caption).
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
EXPS = REPO / "src/ptr/exps/robustness"
GRASP = EXPS / "grasping_pose/reward_model"

# Paul Tol "bright" (colour-blind safe), same hex as SciencePlots `bright`: blue, red, green.
# family -> (legend label, colour, marker, line style)
FAMILY = {"ft": ("F/T only", "#4477AA", "o", "-"),
          "vision": ("Vision only", "#EE6677", "s", "--"),
          "vft": ("Vision + F/T", "#228833", "^", "-.")}
INK, INK2, GRID = "#000000", "#444444", "#b0b0b0"
DISKS = {"gray": "#f1f1f1", "blue": "#eaf1f8", "pink": "#fbeef0", "none": None}   # gray: no clash with any series colour

# SciencePlots `science` + `no-latex`, sized for a 7 pt journal column (Nature uses 7 pt text).
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "text.usetex": False,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.5, "grid.linewidth": 0.5, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
}

PRESETS = {
    "grasp": dict(md=GRASP / "place_large_cam/results_grasp_shifts_training2.1.md", section="grasping-pose shifts, whole task",
                  cols=["unshifted", "y 25.5 mm", "z_orn 10.23 deg", "All shifts pooled"], title="Large object: grasp-pose shifts"),
    "markers": dict(md=EXPS / "color_markers/reward_model/place_large_cam/results_markers_training2.1.md", section="color markers, whole task",
                    cols=["unshifted (markers)", "no markers"], title="Large object: color markers removed"),
    "gains": dict(md=EXPS / "compliant_gains/reward_model/place_large_cam/note.md", section="Results, whole task",
                  cols=["demo", "wrench2pose16", "trans4_8", "trans16_32"], exclude=["whole task"], title="Large object: compliant gains"),
    "cross": dict(md=GRASP / "comparison_cross_object_training2.1/results_cross_object_training2.1.md",
                  section="large-object models on middle-object demos", cols=["Unshifted (moving episodes 0, 1)", "Grasp shifts pooled", "No markers"],
                  title="Trained on large, tested on medium"),
}

CELL = re.compile(r"^([\d.]+)%,\s*(\d+),\s*(\d+),\s*(never|[\d.]+)(\*?)$")
AXES = ["Accuracy", "FN score", "Responsiveness", "FP score"]            # top, right, bottom, left
LABEL_POS = [("center", "bottom"), ("left", "center"), ("center", "top"), ("right", "center")]


def family(name: str) -> str:
    has_ft, has_vis = "F/T" in name, "Vision" in name
    return "vft" if has_ft and has_vis else "vision" if has_vis else "ft"


def read_table(md: Path, section: str) -> dict[str, dict[str, dict]]:
    """{column: {row name: {acc, fp, fn, lag, missed}}} for the first table whose title line contains `section`."""
    out, cols, inside = {}, None, False
    for ln in md.read_text().splitlines():
        if not inside:
            inside = section in ln and (ln.startswith("**") or ln.startswith("#"))
            continue
        if not ln.startswith("|"):
            if out:
                break
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cols is None:
            cols = cells[1:]
            continue
        if set(cells[0]) <= set("-: "):
            continue
        for col, c in zip(cols, cells[1:]):
            m = CELL.match(c)
            if m:
                out.setdefault(col, {})[cells[0]] = dict(acc=float(m[1]), fp=int(m[2]), fn=int(m[3]),
                                                         lag=np.nan if m[4] == "never" else float(m[4]), missed=bool(m[5]) or m[4] == "never")
    if not out:
        raise SystemExit(f"no table with '{section}' in {md}")
    return out


def scores(cell: dict, lag_default: float, lag_max: float, err_cap: float) -> dict:
    """Each axis: 100 = no error / no extra lag, 0 = error share >= err_cap (% of frames) or lag >= lag_max."""
    err = 100 - cell["acc"]
    n_err = cell["fp"] + cell["fn"]
    n = n_err / (err / 100) if err > 0 and n_err else None          # frames, recovered from the accuracy
    fp_rate = 100 * cell["fp"] / n if n else 0.0
    fn_rate = 100 * cell["fn"] / n if n else 0.0
    lag = cell["lag"]
    resp = 0.0 if np.isnan(lag) else 100 * float(np.clip((lag_max - lag) / (lag_max - lag_default), 0, 1))
    s = lambda rate: 100 * float(np.clip(1 - rate / err_cap, 0, 1))   # noqa: E731
    return {"Accuracy": s(err), "FN score": s(fn_rate), "Responsiveness": resp, "FP score": s(fp_rate)}


def caption(lag_default, lag_max, err_cap, models, cols) -> str:
    return (f"Radar plots of the reward-model scores for {', '.join(cols)}. Each axis is a score from 0 (centre) to 100 (outer ring); "
            f"larger area is better. Accuracy, FN score and FP score fall linearly from 100 (no wrong frames) to 0 ({err_cap:g}% of frames wrong); "
            f"responsiveness is 100 for an onset lag of at most {lag_default:g} frames (the delay of the GRU itself) and 0 for {lag_max:g} frames "
            f"or more or if success is never detected (5 Hz). Models: {', '.join(FAMILY[f][0] for f in dict.fromkeys(family(m) for m in models))}. "
            "TODO: add n (episodes, frames) per panel and the number of training seeds.")


def draw(table, cols, models, title, out_stem, lag_default, lag_max, err_cap, disk, footnote, show_title):
    theta = np.deg2rad([0, 90, 180, 270])
    closed = np.append(theta, theta[0])
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, len(cols), figsize=(max(3.1 * len(cols), 3.6), 3.5), subplot_kw=dict(projection="polar"))
        axs = np.atleast_1d(axs)
        rows = []
        for i, (ax, col) in enumerate(zip(axs, cols)):
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_ylim(0, 100)
            ax.set_yticks([25, 50, 75, 100])
            ax.set_yticklabels(["25", "50", "75", "100"], color=INK2)
            ax.set_rlabel_position(45)
            ax.set_xticks(theta)
            ax.set_xticklabels([])
            for t, lab, (ha, va) in zip(theta, AXES, LABEL_POS):      # own labels: tick labels cannot be aligned per axis
                ax.text(t, 111, lab, ha=ha, va=va, color=INK, fontsize=7.5, clip_on=False)
            ax.grid(color=GRID, linewidth=0.5)
            ax.spines["polar"].set_linewidth(0.5)
            ax.spines["polar"].set_color(INK2)
            if DISKS[disk]:
                ax.fill(np.linspace(0, 2 * np.pi, 200), [100] * 200, color=DISKS[disk], zorder=0, linewidth=0)
            for name in models:
                cell = table[col].get(name)
                if cell is None:
                    continue
                label, color, marker, ls = FAMILY[family(name)]
                sc = scores(cell, lag_default, lag_max, err_cap)
                v = [sc[a] for a in AXES]
                ax.fill(closed, v + v[:1], color=color, alpha=0.12, linewidth=0, zorder=2)
                ax.plot(closed, v + v[:1], color=color, linestyle=ls, marker=marker, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
                rows.append({"panel": col, "model": name, **{a: round(sc[a], 1) for a in AXES}, "lag_frames": cell["lag"],
                             "onset_missed": cell["missed"], "acc_raw": cell["acc"], "fp_frames": cell["fp"], "fn_frames": cell["fn"]})
            ax.set_title(f"({chr(97 + i)}) {col}", fontsize=8, pad=20)         # (a), (b), ... panel letters
        fams = list(dict.fromkeys(family(m) for m in models))
        handles = [plt.Line2D([], [], color=FAMILY[f][1], linestyle=FAMILY[f][3], marker=FAMILY[f][2], label=FAMILY[f][0]) for f in fams]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.02), handlelength=2.6, columnspacing=1.8)
        if show_title:
            fig.suptitle(title, fontsize=9, y=1.02)
        if footnote:
            fig.text(0.5, -0.09, f"Outer ring = best. Error scores reach 0 at {err_cap:g}% of frames wrong; responsiveness: lag <= {lag_default:g} frames = 100, "
                     f">= {lag_max:g} frames or never = 0.", ha="center", va="top", color=INK2, fontsize=6)
        fig.tight_layout()
        fig.savefig(f"{out_stem}.pdf")
        fig.savefig(f"{out_stem}.png", dpi=300)
        plt.close(fig)
    with open(f"{out_stem}_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path(f"{out_stem}_caption.txt").write_text(caption(lag_default, lag_max, err_cap, models, cols) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS) + ["all"], default="all")
    ap.add_argument("--md", type=Path, help="custom: result markdown file")
    ap.add_argument("--section", help="custom: text of the table title line")
    ap.add_argument("--cols", nargs="*", help="custom: columns (panels) to draw")
    ap.add_argument("--exclude", nargs="*", default=[], help="skip rows whose name contains one of these")
    ap.add_argument("--title", help="custom: figure title (drawn only with --show-title)")
    ap.add_argument("--name", default="custom", help="custom: output file stem is radar_<name>")
    ap.add_argument("--lag-default", type=float, default=2.0, help="frames of lag that count as 100 responsive (GRU network lag)")
    ap.add_argument("--lag-max", type=float, default=25.0, help="frames of lag that count as 0 responsive (20 or 25)")
    ap.add_argument("--err-cap", type=float, default=20.0,
                    help="%% of frames wrong that counts as 0 on accuracy / FP / FN axes (100 = plain percent, polygons crowd the rim)")
    ap.add_argument("--disk", choices=list(DISKS), default="gray", help="colour of the disk behind the polygons (the 100-score area)")
    ap.add_argument("--show-title", action="store_true", help="draw a figure title (papers normally use the caption instead)")
    ap.add_argument("--footnote", action="store_true", help="print the scoring rule under the figure (for slides)")
    ap.add_argument("--out", type=Path, default=REPO / "report/images")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = {a.name: dict(md=a.md, section=a.section, cols=a.cols, exclude=a.exclude, title=a.title or a.section)} if a.md else \
        {k: v for k, v in PRESETS.items() if a.preset in ("all", k)}
    for key, p in jobs.items():
        table = read_table(p["md"], p["section"])
        cols = [c for c in (p["cols"] or list(table)) if c in table]
        names = [n for c in cols for n in table[c] if not any(x in n for x in p.get("exclude", []))]
        models = list(dict.fromkeys(names))
        stem = a.out / f"radar_{key}"
        draw(table, cols, models, p["title"], stem, a.lag_default, a.lag_max, a.err_cap, a.disk, a.footnote, a.show_title)
        print(f"{key}: {len(cols)} panels, {len(models)} models -> {stem}.png")


if __name__ == "__main__":
    main()
