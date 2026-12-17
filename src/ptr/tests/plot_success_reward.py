#!/usr/bin/env python3
"""
Plot a 1test_success_reward.py CSV -- task-agnostic.

Reads a ``success_reward_<robot>_<task>_<arm>_<timestamp>.csv`` + its
``.meta.json`` sidecar (for ``task``), then renders one panel per entry in that
task's ``PICK_PLOT_SPEC``/``PLACE_PLOT_SPEC`` (imported from
``1test_success_reward.py`` -- the SAME declaration that script's CSV writer
uses, not a second copy that could drift). Adding a task or a column never
needs a new plotting function here: it's just a new spec entry there.

Panel "kind"s this renderer understands (see 1test_success_reward.py's
PICK_PLOT_SPEC docstring comment for the exact field names each expects):
  "lines": each named column as its own line, optionally shaded where a
           boolean column is True.
  "twin":  an optional left-axis line + an optional dashed right-axis line,
           optionally shaded on the left axis.

Saved as a PNG next to the source CSV (same ``outputs/`` folder as the data),
not shown interactively -- this must work headless on a robot PC with no
display (see ``matplotlib.use("Agg")`` below).

Usage:
    uv run python src/ptr/tests/plot_success_reward.py                       # latest CSV
    uv run python src/ptr/tests/plot_success_reward.py --csv path/to/it.csv
"""
import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless-safe -- no display required on a robot PC
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_reward_test_module():
    """Import 1test_success_reward.py -- its filename starts with a digit, so it
    isn't a valid module name for a normal `import` statement; load it by path
    instead. Reuses that script's PICK_FIELDNAMES/PICK_PLOT_SPEC/etc. as the
    single source of truth for what a CSV contains and how to plot it, rather
    than a second, independently-maintained copy here."""
    path = Path(__file__).resolve().parent / "1test_success_reward.py"
    spec = importlib.util.spec_from_file_location("_reward_test_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_reward_test = _load_reward_test_module()

_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

TASK_SPECS = {
    "pick": (_reward_test.PICK_FIELDNAMES, _reward_test.PICK_PLOT_SPEC,
             _reward_test.PICK_BOOL_FIELDNAMES),
    "place": (_reward_test.PLACE_FIELDNAMES, _reward_test.PLACE_PLOT_SPEC,
              _reward_test.PLACE_BOOL_FIELDNAMES),
}
# 1test_success_reward.py saves --task place_<size> into the CSV/.meta.json; they all share
# the place columns/panels ("place" above stays for CSVs recorded before the rename).
for _size in ("small", "middle", "large"):
    TASK_SPECS[f"place_{_size}"] = TASK_SPECS["place"]


def _to_bool(s):
    return str(s).strip().lower() in ("true", "1", "yes")


def _to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load_csv(path: Path, fieldnames: list, bool_fieldnames: set) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows.")
    data = {}
    for col in fieldnames:
        if col in bool_fieldnames:
            data[col] = np.array([_to_bool(r[col]) for r in rows])
        else:
            data[col] = np.array([_to_float(r[col]) for r in rows])
    return data


def _shade_where(ax, t, mask, color, label):
    """axvspan over every contiguous run where `mask` is True."""
    if not mask.any():
        return
    idx = np.where(mask)[0]
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    for i, (s, e) in enumerate(zip(starts, ends)):
        ax.axvspan(t[s], t[e], color=color, alpha=0.15, label=label if i == 0 else None)


def _render_panel(ax, t, data, spec: dict) -> None:
    kind = spec["kind"]
    if kind == "lines":
        for col in spec["lines"]:
            ax.plot(t, data[col], label=col)
        if spec.get("shade"):
            _shade_where(ax, t, data[spec["shade"]], "tab:green", spec["shade"])
        ax.set_ylabel(spec.get("ylabel", ""))
        ax.legend(loc="upper right", fontsize=8)
    elif kind == "twin":
        if spec.get("left"):
            ax.plot(t, data[spec["left"]], color="tab:purple", label=spec["left"])
        ax2 = ax.twinx()
        if spec.get("right"):
            ax2.plot(t, data[spec["right"]], color="tab:gray", linestyle="--", label=spec["right"])
            ax2.set_ylim(-0.05, 1.05)
        if spec.get("shade"):
            _shade_where(ax, t, data[spec["shade"]], "tab:green", spec["shade"])
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = (ax2.get_legend_handles_labels() if spec.get("right") else ([], []))
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
        ax.set_ylabel(spec.get("ylabel_left", ""))
        ax2.set_ylabel(spec.get("ylabel_right", ""))
    else:
        raise ValueError(f"Unknown panel kind {kind!r} in spec {spec!r}")
    ax.set_title(spec["panel"])


def plot(data: dict, plot_spec: list, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(len(plot_spec), 1, figsize=(11, 3 * len(plot_spec)), sharex=True)
    axes = np.atleast_1d(axes)
    t = data["t"]
    for ax, panel_spec in zip(axes, plot_spec):
        _render_panel(ax, t, data, panel_spec)
    axes[-1].set_xlabel("t (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_csv(csv_path: Path, task: str | None = None, out_path: Path | None = None) -> Path:
    """Render ``csv_path`` (a 1test_success_reward.py CSV) to a PNG.

    ``task`` defaults to reading the ``.meta.json`` sidecar's ``"task"`` field
    (written by 1test_success_reward.py next to every CSV) -- pass it directly
    if that sidecar is missing. Returns the PNG path.
    """
    csv_path = Path(csv_path)
    if task is None:
        meta_path = csv_path.with_suffix(".meta.json")
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No .meta.json next to {csv_path} to read task from -- pass task= explicitly.")
        task = json.loads(meta_path.read_text())["task"]
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r} (expected one of {sorted(TASK_SPECS)}).")
    fieldnames, plot_spec, bool_fieldnames = TASK_SPECS[task]

    data = load_csv(csv_path, fieldnames, bool_fieldnames)
    out_path = Path(out_path) if out_path is not None else csv_path.with_suffix(".png")
    plot(data, plot_spec, csv_path.stem, out_path)
    return out_path


def find_latest_csv() -> Path:
    matches = sorted(_OUTPUTS_DIR.glob("success_reward_*.csv"), key=lambda p: p.stat().st_mtime)
    if not matches:
        raise SystemExit(f"No success_reward_*.csv found in {_OUTPUTS_DIR}. "
                         f"Run 1test_success_reward.py first.")
    return matches[-1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=None,
                   help="Path to a success_reward_*.csv (default: the most "
                        "recently modified one in outputs/).")
    p.add_argument("--task", default=None, choices=sorted(TASK_SPECS),
                   help="Override the task (default: read from the CSV's "
                        ".meta.json sidecar).")
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv) if args.csv else find_latest_csv()
    out_path = plot_csv(csv_path, task=args.task)
    print(f"[plot] {csv_path} -> {out_path}")


if __name__ == "__main__":
    main()
