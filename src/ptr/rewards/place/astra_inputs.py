#!/usr/bin/env python3
"""Inputs for the Astra (VLM) success judge, matched to the vision+F/T GRU's per-tick inputs.

Per 5 Hz tick the GRU (vision_ft_gru.py) sees: the current-frame ROI crops of the three
cameras, the pose_diff twist, the causal-high-passed 200 Hz wrench window, and the pose in the
EEF-target frame. Here the same signals are drawn as ONE small plot of the last ``HORIZON``
ticks (5 ticks = 1 s, the TCN-style horizon; the VLM has no hidden state), next to the crops.

The plot axes are FIXED (never autoscaled) so a size means the same thing on every tick; the
limits are rounded p1..p99 ranges of the place_large_cam ``training2`` demos (the pose x range
is wider than the +-3 cm safety box on purpose: episodes start outside it).

This module only builds images; it sends nothing. See astra_judge.py for the (gated) API call.

Preview (writes PNGs, no API call), from the repo root:
    .venv/bin/python3 -m src.ptr.rewards.place.astra_inputs \\
        --episode data/place_large_cam/episodes/evaluation_teleop_training2/raw/episode_000.npz \\
        --ticks 20 60 100
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, timestamp
from src.ptr.rewards.place.image_head import _TASK_CONFIGS
from src.ptr.rewards.place.image_tcn import (
    TWIST_SOURCE, WRENCH_SAMPLES_PER_STEP, load_ft_pose_block)
from src.ptr.rewards.place.insertion_gru import WRENCH_HIGHPASS_ALPHA

HORIZON = 5            # ticks (5 Hz -> 1 s)
STEP_S = 0.2
AXES = ("x", "y", "z")
RPY = ("roll", "pitch", "yaw")
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")   # one colour per axis, same in every panel

# (title, unit, half-range or (lo, hi)) -- fixed for every tick
LIMITS = {
    "force": ("Force (high-pass)", "N", (-20.0, 20.0)),
    "torque": ("Torque (high-pass)", "N*m", (-2.0, 2.0)),
    # tight linear axes: seating is a mm-scale difference; farther values clip at the edge
    # (the panel title carries the exact current values)
    "pos": ("Pose position", "mm", (-25.0, 25.0)),
    "rot": ("Pose rotation", "deg", (-6.0, 6.0)),
    "lin": ("Linear velocity", "m/s", (-0.03, 0.03)),
    "ang": ("Angular velocity", "rad/s", (-0.15, 0.15)),
}


def task_config(task: str) -> tuple[dict, tuple]:
    """(ROI crop boxes per camera, demonstrated_chassis_t_eef_target) of a place_*_cam task."""
    mod = importlib.import_module(_TASK_CONFIGS[task])
    return dict(mod.VISION_DEFAULT.rois), mod.RESET_DEFAULT.demonstrated_chassis_t_eef_target


def load_signals(raw_path: Path, demonstrated_chassis_t_eef_target) -> dict:
    """Per-tick signals of one RAW episode npz, same recipe as the GRU's features:
    twist (T,6), high-passed wrench (T,40,6), pose (T,6) in the EEF-target frame."""
    f = load_ft_pose_block(Path(raw_path), demonstrated_chassis_t_eef_target)
    n = WRENCH_SAMPLES_PER_STEP * 6
    return {"twist": f[:, :6], "wrench": f[:, 6:6 + n].reshape(len(f), WRENCH_SAMPLES_PER_STEP, 6),
            "pose": f[:, 6 + n:]}


def _panel(ax, key, t_axis, series, labels, markers: bool, now: str = ""):
    title, unit, (lo, hi) = LIMITS[key]
    for y, lab, c in zip(series.T, labels, COLORS):
        ax.plot(t_axis, y, color=c, lw=2.4, marker="o" if markers else None, ms=7, label=lab)
    ax.axhline(0.0, color="#999999", lw=0.6)
    ax.set_ylim(lo, hi)
    ax.set_xlim(-HORIZON * STEP_S, 0.0)
    ax.set_title(f"{title} [{unit}]{now}", fontsize=18, loc="left")
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.25)


def _now(v, names, fmt: str) -> str:
    return "\nnow: " + " ".join(f"{n}={fmt.format(x)}" for n, x in zip(names, v))


def render_horizon_plot(sig: dict, t: int, horizon: int = HORIZON, size_px=(1400, 1100),
                        pose: bool = True) -> np.ndarray:
    """RGB uint8 image of the last ``horizon`` ticks ending at tick ``t`` (causal: nothing after t).
    Fewer ticks are drawn at the start of an episode. Time axis: -1 s .. 0 (= now).
    ``pose=False`` drops the two pose panels (twist + wrench only, 2x2)."""
    t0 = max(0, t - horizon + 1)
    n = t - t0 + 1
    tick_t = (np.arange(t0, t + 1) - t) * STEP_S                      # (n,)
    wr = sig["wrench"][t0:t + 1].reshape(-1, 6)                       # 200 Hz samples
    wr_t = (np.arange(len(wr)) - len(wr) + 1) * (STEP_S / WRENCH_SAMPLES_PER_STEP)
    pose_, twist = sig["pose"][t0:t + 1], sig["twist"][t0:t + 1]

    dpi = 100
    rows = 3 if pose else 2
    h_px = size_px[1] if pose else round(size_px[1] * 2 / 3)
    fig, axs = plt.subplots(rows, 2, figsize=(size_px[0] / dpi, h_px / dpi), dpi=dpi, sharex=True)
    _panel(axs[0, 0], "force", wr_t, wr[:, :3], AXES, False)
    _panel(axs[0, 1], "torque", wr_t, wr[:, 3:], AXES, False)
    if pose:
        _panel(axs[1, 0], "pos", tick_t, pose_[:, :3] * 1000.0, AXES, True, _now(pose_[-1, :3] * 1000.0, AXES, "{:+.1f}"))
        _panel(axs[1, 1], "rot", tick_t, np.degrees(pose_[:, 3:]), RPY, True, _now(np.degrees(pose_[-1, 3:]), "rpy", "{:+.1f}"))
    _panel(axs[-1, 0], "lin", tick_t, twist[:, :3], AXES, True)
    _panel(axs[-1, 1], "ang", tick_t, twist[:, 3:], RPY, True)
    for ax in axs[-1]:
        ax.set_xlabel("time before now [s]", fontsize=16)
    fig.suptitle(f"last {n} ticks (0.2 s each), now = right edge\n"
                 "blue = x / roll   orange = y / pitch   green = z / yaw", fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if pose else 0.90))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def crop_views(data, t: int, rois: dict) -> dict:
    """Current-frame ROI crops {camera: RGB uint8} -- the GRU's vision block, as pixels."""
    return {c: data[c][t][y0:y1, x0:x1] for c, (x0, y0, x1, y1) in rois.items()}


def _preview(raw_path: Path, ticks: list[int], out_dir: Path, task: str) -> None:
    import cv2
    rois, target = task_config(task)
    sig = load_signals(raw_path, target)
    # keep only the three ROI cameras in memory
    data = np.load(raw_path, allow_pickle=True)
    holes = np.load(raw_path.parent / f"holes_{raw_path.stem}.npz")["hole_filled"]
    frames = {c: data[c] for c in rois}
    T = len(sig["pose"])
    print(f"{raw_path.name}: T={T} ticks, hole_filled {holes.shape}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in ticks:
        t = min(t, T - 1)
        plot = render_horizon_plot(sig, t)
        crops = crop_views(frames, t, rois)
        h = plot.shape[0] // 3
        strip = [cv2.resize(c, (round(c.shape[1] * h / c.shape[0]), h)) for c in crops.values()]
        row = np.concatenate(strip, axis=1)
        w = max(row.shape[1], plot.shape[1])
        pad = lambda a: np.pad(a, ((0, 0), (0, w - a.shape[1]), (0, 0)), constant_values=255)
        img = np.concatenate([pad(row), pad(plot)], axis=0)
        gt = holes[min(t, len(holes) - 1)]
        cv2.putText(img, f"tick {t}  GT holes (A,B)={gt.tolist()}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(img, f"tick {t}  GT holes (A,B)={gt.tolist()}", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        path = out_dir / f"{raw_path.stem}_t{t:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True, help="RAW episode npz (has holes_<name>.npz beside it)")
    ap.add_argument("--ticks", type=int, nargs="+", default=[20, 60, 100])
    ap.add_argument("--task", default="place_large_cam", choices=sorted(_TASK_CONFIGS))
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out = Path(args.output_dir or _REPO_ROOT / "data" / "astra_runs" / f"preview_{timestamp()}")
    _preview(Path(args.episode), args.ticks, out, args.task)


if __name__ == "__main__":
    main()
