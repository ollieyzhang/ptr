#!/usr/bin/env python3
"""
SCORE and PLOT the reward-model robustness dataset of one or more compliant-gain setups, from the
ONLINE predictions (what the live success classifier said during each trial). Nothing is predicted
offline: no checkpoint, no torch.

Input, per setup, in reward_model/<task>/<setup>/ (made by rip_gain_robustness_logs.sh):
    merged/episode_NNN.npz     one episode per robot log: your SPACE labels (`success`), the measured twist,
                               the wrench window, the tank values; merged/episodes.tsv says which log (name,
                               absolute start time) each episode came from
    online_pre/<log name>.npz  the live classifier's prediction of that log (saved by collect_gain_robustness.py
                               on the robot PC and rsynced by the rip script): robot_ts, p_online, classifier_trip
The online prediction of an episode is found by its log's name and lined up with the episode's steps by
absolute time (nearest step within --tol seconds). There is no manifest: the gain config is the setup folder
and the ground truth is the `success` array (1 while you held SPACE = the part is seated).

What it does, per setup
  - episode level: the online classifier tripped (its sustained-success decision) vs a labelled success
    (>= `window` labelled steps) -> TP / FP / FN / TN, detection rate and false-trip rate with Wilson 95%
    intervals, detection delay (first label -> first trip; the classifier needs contact evidence, so a delay
    is normal and is the baseline to compare setups with);
  - step level: AUROC / AP of P vs the label, false-positive rate on unlabelled steps, miss rate on labelled
    steps (over the steps that have a prediction);
  - input shift: median / 95th percentile of the per-step peak force and twist norm (what the gains changed);
  - tank (when the episodes carry passivity_* keys): active fraction, gamma, effective damping ratio (the gains
    are read from the setup name: nominal, soft, stiff);
  - Writes <setup>/score/summary.json + summary.csv, and ONE FIGURE PER EPISODE in <setup>/score/episodes/
    episode_NNN.png: four panels (linear velocity, angular velocity, force, torque; x / y / z in red / green /
    blue) with two light colors in the background of all of them: amber = your SPACE label (ground truth),
    purple = the online classifier considers the task a success (its recorded decision). summary.json also lists
    both first steps per episode. --overview adds p_vs_time.png (all episodes' online P in one figure).
With several setups it also writes a comparison (summary.csv + p_vs_time.png) to
<reward_model>/<task>/comparison/ (or --out; its figure needs --overview). Episodes without a prediction (no matching online file) are
counted and left out of the prediction metrics; their labels and signals are still plotted.

In the --overview plot, blue curves are labelled-success episodes and red ones have no label.

Usage:
    uv run python src/ptr/exps/robustness/compliant_gains/reward_model/score_gain_robustness.py nominal
    uv run python .../score_gain_robustness.py nominal soft stiff --task place_small     # compare setups
"""
import argparse
import csv
import importlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[6]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

REWARD_MODEL_DIR = Path(__file__).resolve().parent


def _say(msg: str, color: str) -> None:
    print(f"\033[{color}m  {msg}\033[0m")


def info(msg): _say(msg, "96")
def ok(msg): _say(f"[PASS] {msg}", "92")
def warn(msg): _say(f"[warn] {msg}", "93")


# ======================================================================================
# Small statistics helpers (numpy / scipy only)
# ======================================================================================
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def roc_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    """Area under the ROC curve (rank form, ties averaged). None if only one class is present."""
    from scipy.stats import rankdata
    pos = y > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float | None:
    """Average precision (mean precision at each positive, scores sorted high to low). None without positives."""
    pos = y > 0.5
    if not pos.any():
        return None
    order = np.argsort(-score, kind="stable")
    hits = pos[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def gain_scales(setup: str) -> tuple[float, float, float] | None:
    """(wrench, velocity, pose) scale of a setup folder name: nominal -> 1,1,1; soft -> pose x0.5; stiff -> pose
    x1.5 (KEEP IN SYNC with TEST_CONFIGS in collect_gain_robustness.py). Also understands the older folder names
    P2 / P0p5 (pose scale), W.. / V.. (wrench / velocity scale, '.' written as 'p'). None for any other name."""
    named = {"nominal": (1.0, 1.0, 1.0), "soft": (1.0, 1.0, 0.5), "stiff": (1.0, 1.0, 1.5)}
    if setup in named:
        return named[setup]
    m = re.fullmatch(r"([WVP])(\d+(?:p\d+)?)", setup)
    if not m:
        return None
    v = float(m.group(2).replace("p", "."))
    return (v if m.group(1) == "W" else 1.0, v if m.group(1) == "V" else 1.0, v if m.group(1) == "P" else 1.0)


# ======================================================================================
# Data
# ======================================================================================
@dataclass
class Episode:
    name: str
    twist: np.ndarray                    # (T, 6) measured TCP-frame twist
    wrench: np.ndarray                   # (T, N, 6) wrench window, TCP frame, 200 Hz samples
    label: np.ndarray                    # (T,) 1 while SPACE was held
    t: np.ndarray                        # (T,) seconds since the episode's first step
    log: str = ""                        # name of the robot log this episode came from
    start_ns: int | None = None          # absolute robot-clock time of the first step
    tank_energy: np.ndarray | None = None
    tank_gamma: np.ndarray | None = None
    tank_gamma_max: np.ndarray | None = None
    tank_active: np.ndarray | None = None
    p: np.ndarray = field(default_factory=lambda: np.zeros(0))          # online P per step, NaN = no prediction
    trip: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # online sustained-success decision per step
    on_hold: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))   # the scripted hold period, per step
    has_online: bool = False
    coverage: float = 0.0                # fraction of steps that got a prediction
    threshold: float = 0.8
    window: int = 5

    @property
    def labelled_success(self) -> bool:
        """>= window consecutive SPACE-held steps."""
        run = best = 0
        for v in self.label > 0.5:
            run = run + 1 if v else 0
            best = max(best, run)
        return best >= self.window

    @property
    def tripped(self) -> bool:
        return bool(self.trip.any())

    def detection_delay_s(self) -> float | None:
        """Time from the first labelled step to the first online trip (negative = fired before the label)."""
        if not (self.has_online and self.tripped and self.labelled_success):
            return None
        return float(self.t[int(np.argmax(self.trip))] - self.t[int(np.argmax(self.label > 0.5))])

    def peak_force(self) -> np.ndarray:
        return np.linalg.norm(self.wrench[:, :, :3], axis=2).max(axis=1)     # (T,) N

    def twist_norm(self) -> np.ndarray:
        return np.linalg.norm(self.twist[:, :3], axis=1)                    # (T,) m/s


def load_index(merged_dir: Path) -> dict[int, tuple[str, int]]:
    """episode id -> (log name, absolute start time in ns), from merged/episodes.tsv."""
    path = merged_dir / "episodes.tsv"
    if not path.exists():
        return {}
    index = {}
    for line in path.read_text().splitlines()[1:]:
        episode, log, start_ns, _steps = line.split("\t")
        index[int(episode)] = (log, int(start_ns))
    return index


def load_episode(path: Path) -> Episode:
    z = np.load(path)
    twist = np.nan_to_num(z["arm_action_without_compliance_tcp"].astype(np.float32))
    wrench = np.nan_to_num(z["wrench_at_TCP"].astype(np.float32))
    n = len(twist)
    if wrench.ndim != 3 or wrench.shape[0] != n or wrench.shape[2] != 6:
        raise SystemExit(f"{path.name}: wrench_at_TCP has shape {wrench.shape}, expected ({n}, samples, 6)")

    def per_step(key):
        return z[key].astype(float).reshape(n, -1)[:, 0] if key in z.files else None

    stamp = z["timestamp"].astype(np.float64).reshape(n, -1)[:, 0]
    return Episode(path.stem, twist, wrench, z["success"].astype(np.float32).reshape(n, -1)[:, 0],
                   (stamp - stamp[0]) * 1e-9, tank_energy=per_step("passivity_energy"),
                   tank_gamma=per_step("passivity_gamma"), tank_gamma_max=per_step("passivity_gamma_max"),
                   tank_active=per_step("passivity_active_fraction"))


def attach_online(ep: Episode, online_dir: Path, index: dict, tol_s: float, default_threshold: float,
                  default_window: int) -> None:
    """Line the online prediction of ``ep``'s log up with its steps (nearest online step within tol_s)."""
    ep.threshold, ep.window = default_threshold, default_window
    ep.p = np.full(len(ep.t), np.nan)
    ep.trip = np.zeros(len(ep.t), bool)
    ep.on_hold = np.zeros(len(ep.t), bool)
    episode_id = int(re.search(r"(\d+)$", ep.name).group(1))
    if episode_id not in index:
        return
    ep.log, ep.start_ns = index[episode_id]
    path = online_dir / f"{ep.log}.npz"
    if not path.exists():
        return
    z = np.load(path)
    if "threshold" in z.files and np.isfinite(float(z["threshold"])):
        ep.threshold = float(z["threshold"])
    if "window" in z.files and int(z["window"]) > 0:
        ep.window = int(z["window"])
    online_ns = z["robot_ts"].astype(np.float64)
    if len(online_ns) == 0:
        return
    step_ns = ep.start_ns + ep.t * 1e9
    nearest = np.abs(step_ns[:, None] - online_ns[None, :]).argmin(axis=1)
    close = np.abs(step_ns - online_ns[nearest]) <= tol_s * 1e9
    ep.p[close] = z["p_online"][nearest[close]]
    ep.trip[close] = z["classifier_trip"][nearest[close]]
    if "on_hold" in z.files:        # steps of the scripted zero-velocity hold at the end of the trial (older collect script)
        ep.on_hold[close] = z["on_hold"][nearest[close]]
    ep.has_online = bool(close.any())
    ep.coverage = float(close.mean())


def load_dataset(data_root: Path, tol_s: float, default_threshold: float, default_window: int) -> list[Episode]:
    merged, online = data_root / "merged", data_root / "online_pre"
    files = sorted(merged.glob("episode_*.npz"))
    if not files:
        raise SystemExit(f"no episode_*.npz in {merged}. Run rip_gain_robustness_logs.sh for this setup first.")
    index = load_index(merged)
    if not index:
        warn(f"{merged / 'episodes.tsv'} is missing: the episodes cannot be linked to their logs, so none of them "
             f"gets an online prediction. Re-rip this setup's logs with the current rip script to create the index.")
    episodes = [load_episode(f) for f in files]
    for ep in episodes:
        attach_online(ep, online, index, tol_s, default_threshold, default_window)
    return episodes


# ======================================================================================
# Metrics
# ======================================================================================
def summarize(setup: str, eps: list[Episode], nominal_pose: float, nominal_velocity: float) -> dict:
    scored = [e for e in eps if e.has_online]
    tp = sum(e.tripped and e.labelled_success for e in scored)
    fp = sum(e.tripped and not e.labelled_success for e in scored)
    fn = sum((not e.tripped) and e.labelled_success for e in scored)
    tn = sum((not e.tripped) and not e.labelled_success for e in scored)
    n_pos, n_neg = tp + fn, fp + tn
    peak_f = np.concatenate([e.peak_force() for e in eps])
    twist_n = np.concatenate([e.twist_norm() for e in eps])
    out = {
        "setup": setup, "episodes": len(eps), "episodes_with_label": sum(e.labelled_success for e in eps),
        "episodes_with_online": len(scored), "episodes_without_online": len(eps) - len(scored),
        "online_coverage_mean": float(np.mean([e.coverage for e in scored])) if scored else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "detection_rate": tp / n_pos if n_pos else None,
        "detection_rate_ci95": wilson(tp, n_pos) if n_pos else None,
        "false_trip_rate": fp / n_neg if n_neg else None,
        "false_trip_rate_ci95": wilson(fp, n_neg) if n_neg else None,
        "peak_force_n_median": float(np.median(peak_f)), "peak_force_n_p95": float(np.percentile(peak_f, 95)),
        "twist_norm_median": float(np.median(twist_n)), "twist_norm_p95": float(np.percentile(twist_n, 95)),
    }
    out["episodes_detail"] = [{
        "episode": e.name, "log": e.log, "steps": len(e.label), "labelled_success": e.labelled_success,
        "has_online": e.has_online, "online_tripped": e.tripped,
        "first_label_step": int(np.argmax(e.label > 0.5)) if (e.label > 0.5).any() else None,
        "first_online_trip_step": int(np.argmax(e.trip)) if e.tripped else None,
        "hold_first_step": int(np.flatnonzero(e.on_hold)[0]) if e.on_hold.any() else None,
        "hold_last_step": int(np.flatnonzero(e.on_hold)[-1]) if e.on_hold.any() else None,
        "online_steps_matched": int(np.isfinite(e.p).sum())} for e in eps]
    delays = [d for d in (e.detection_delay_s() for e in scored) if d is not None]
    out["detection_delay_s_median"] = float(np.median(delays)) if delays else None
    if scored:
        p_all = np.concatenate([e.p[np.isfinite(e.p)] for e in scored])
        y_all = np.concatenate([e.label[np.isfinite(e.p)] for e in scored])
        threshold = scored[0].threshold
        out.update({
            "threshold": threshold, "window": scored[0].window,
            "step_auroc": roc_auc(y_all, p_all), "step_ap": average_precision(y_all, p_all),
            "step_false_positive_rate": float((p_all[y_all < 0.5] > threshold).mean()) if (y_all < 0.5).any() else None,
            "step_miss_rate": float((p_all[y_all > 0.5] <= threshold).mean()) if (y_all > 0.5).any() else None,
        })
    if all(e.tank_gamma is not None for e in eps):
        gam = np.concatenate([e.tank_gamma for e in eps])
        gam_max = np.concatenate([e.tank_gamma_max if e.tank_gamma_max is not None else e.tank_gamma for e in eps])
        active = np.concatenate([e.tank_active if e.tank_active is not None else (e.tank_gamma > 0).astype(float)
                                 for e in eps])
        energy = np.concatenate([e.tank_energy for e in eps])
        out.update({"tank_active_fraction": float(active.mean()), "tank_gamma_mean": float(gam.mean()),
                    "tank_gamma_max": float(gam_max.max()), "tank_energy_min": float(energy.min())})
        scales = gain_scales(setup)
        if scales is not None:
            gv, gp = nominal_velocity * scales[1], nominal_pose * scales[2]
            out["zeta_eff_mean"] = float(((gv + gam) / (2 * gp ** 0.5)).mean())
        if not (np.any(gam != 0) or np.any(energy != 0)):
            warn("every tank value is exactly 0: these logs predate the tank fields or no passivity controller "
                 "ran. Tank metrics read 0% active.")
    return out


def print_table(summaries: list[dict]) -> None:
    def f(v, fmt="{:.2f}"):
        return "-" if v is None else fmt.format(v)
    print(f"\n{'setup':10s} {'eps':>3s} {'lab':>3s} {'pred':>4s} {'TP':>3s} {'FP':>3s} {'FN':>3s} {'TN':>3s} {'detect':>7s} "
          f"{'falseTrip':>9s} {'AUROC':>6s} {'stepFP':>7s} {'miss':>6s} {'F95[N]':>7s} {'delay[s]':>8s}")
    for s in summaries:
        print(f"{s['setup']:10s} {s['episodes']:3d} {s['episodes_with_label']:3d} {s['episodes_with_online']:4d} "
              f"{s['tp']:3d} {s['fp']:3d} {s['fn']:3d} {s['tn']:3d} {f(s['detection_rate']):>7s} "
              f"{f(s['false_trip_rate']):>9s} {f(s.get('step_auroc')):>6s} {f(s.get('step_false_positive_rate')):>7s} "
              f"{f(s.get('step_miss_rate')):>6s} {f(s['peak_force_n_p95'], '{:.1f}'):>7s} "
              f"{f(s['detection_delay_s_median']):>8s}")


def write_summaries(summaries: list[dict], out_dir: Path, extra: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({**extra, "setups": summaries}, indent=2, default=float))
    keys = sorted({k for s in summaries for k in s} - {"episodes_detail"})
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["setup"] + [k for k in keys if k != "setup"])
        w.writeheader()
        for s in summaries:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, tuple)) else v) for k, v in s.items()
                        if k != "episodes_detail"})


# ======================================================================================
# Plots
# ======================================================================================
def _steps(ep: Episode) -> np.ndarray:
    """x axis of the plots: the step index in the episode (the data is 5 steps per second)."""
    return np.arange(len(ep.label))


def _shade_labels(ax, ep: Episode) -> None:
    lab = ep.label > 0.5
    if lab.any():
        ax.fill_between(_steps(ep), 0, 1, where=lab, color="tab:green", alpha=0.10, step="mid",
                        transform=ax.get_xaxis_transform())


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every run of True in ``mask``."""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(mask) - start))
    return runs


def plot_probability(by_setup: dict[str, list[Episode]], path: Path) -> None:
    """Per setup, two stacked panels sharing the step axis:
    top    = the online P(success) of every episode (a triangle marks the step where the online classifier first
             said 'success'), your SPACE labels shaded green, the threshold dashed;
    bottom = one row per episode with two bars: green = SPACE held (your label), orange = the online classifier
             considers the task a success (its recorded sustained-success decision)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    names = list(by_setup)
    heights = []
    for name in names:
        heights += [3.0, max(1.1, 0.3 * len(by_setup[name]) + 0.4)]
    fig, axes = plt.subplots(2 * len(names), 1, figsize=(10, 0.75 * sum(heights) + 1.0), sharex=True,
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    axes = axes[:, 0]
    for k, name in enumerate(names):
        ax, strip = axes[2 * k], axes[2 * k + 1]
        eps = by_setup[name]
        threshold = None
        for ep in eps:
            color = "tab:blue" if ep.labelled_success else "tab:red"
            ax.plot(_steps(ep), ep.p, lw=1, alpha=0.85, color=color)
            _shade_labels(ax, ep)
            if ep.has_online:
                threshold = ep.threshold
            if ep.tripped:
                i = int(np.argmax(ep.trip))
                ax.plot(i, ep.p[i], "v", color=color, ms=6)
        if threshold is not None:
            ax.axhline(threshold, color="k", ls="--", lw=0.8)
        if not any(ep.has_online for ep in eps):
            ax.text(0.5, 0.5, "no online predictions", transform=ax.transAxes, ha="center", color="gray")
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(f"{name}\nonline P(success)")
        for row, ep in enumerate(eps):
            strip.broken_barh(_runs(ep.label > 0.5), (row + 0.08, 0.4), facecolors="tab:green")
            strip.broken_barh(_runs(ep.trip), (row + 0.52, 0.4), facecolors="tab:orange")
        strip.set_ylim(len(eps), 0)
        strip.set_yticks([r + 0.5 for r in range(len(eps))])
        strip.set_yticklabels([ep.name.replace("episode_", "") for ep in eps], fontsize=7)
        strip.set_ylabel("episode")
    axes[-1].set_xlabel("step in episode   [P curves: blue = labelled success, red = no label; triangle = first online success]")
    axes[1].legend(handles=[Patch(color="tab:green", label="your label: SPACE held"),
                            Patch(color="tab:orange", label="online prediction: task is a success")],
                   loc="upper right", fontsize=7, ncol=2, frameon=True)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


GROUND_TRUTH_COLOR = "#f2b134"   # light amber: your SPACE label (the ground truth)
ONLINE_COLOR = "#7e57c2"         # light purple: the online classifier's P(success), its actual value
ONLINE_TEXT_COLOR = "#5e35b1"    # darker purple for the right-hand axis of that value
XYZ_COLORS = (("x", "tab:red"), ("y", "tab:green"), ("z", "tab:blue"))   # RGB for x, y, z


def plot_episode(ep: Episode, path: Path, title: str) -> None:
    """One figure per episode, (4, 1) panels sharing the step axis: linear velocity, angular velocity, force and
    torque, each with x / y / z in red / green / blue (measured, TCP frame). Two light colors in the background
    of ALL panels: amber = your SPACE label (ground truth, on / off), purple = the online classifier's ACTUAL
    P(success) value (filled curve, read on the right-hand 0-1 axis; dashed = its decision threshold; one * on the
    curve at the first step where the online decision says the task is a success; one o on the curve = the first step of
    the on-hold period, when the online file records one). Velocity is
    one value per step; force and torque are the 200 Hz samples of the step window (each step's window covers
    the 0.2 s before it)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    steps = _steps(ep)
    n_samples = ep.wrench.shape[1]
    fine = (steps[:, None] - 1 + (np.arange(n_samples)[None, :] + 1) / n_samples).ravel()
    panels = (
        ("linear velocity (m/s)", steps, [ep.twist[:, k] for k in range(3)]),
        ("angular velocity (rad/s)", steps, [ep.twist[:, 3 + k] for k in range(3)]),
        ("force (N)", fine, [ep.wrench[:, :, k].ravel() for k in range(3)]),
        ("torque (N·m)", fine, [ep.wrench[:, :, 3 + k].ravel() for k in range(3)]),
    )
    fig, axes = plt.subplots(4, 1, figsize=(10, 9.5), sharex=True)
    has_p = bool(np.isfinite(ep.p).any())
    for ax, (ylabel, x, series) in zip(axes, panels):
        for (name, color), y in zip(XYZ_COLORS, series):
            ax.plot(x, y, lw=0.9, color=color, label=name)
        # background: a twin axis (0-1) drawn BEHIND the signals, carrying the label and the online P value
        bg = ax.twinx()
        bg.set_ylim(0, 1.12)                                 # headroom so the markers at P = 1 are not cut by the frame
        ax.set_zorder(bg.get_zorder() + 1)
        ax.patch.set_visible(False)
        if (ep.label > 0.5).any():
            bg.fill_between(steps, 0, 1.12, where=ep.label > 0.5, color=GROUND_TRUTH_COLOR, alpha=0.30, step="mid", lw=0)
        if has_p:
            finite = np.isfinite(ep.p)
            bg.fill_between(steps, 0, np.where(finite, ep.p, 0.0), where=finite, color=ONLINE_COLOR, alpha=0.25, lw=0)
            bg.plot(steps, ep.p, color=ONLINE_COLOR, lw=1.0, alpha=0.7)
            bg.axhline(ep.threshold, color=ONLINE_COLOR, ls="--", lw=0.8, alpha=0.6)
            decided = np.flatnonzero(ep.trip & finite)         # steps where the online classifier considers the task a success
            if len(decided):                                    # ONE star: the first of them
                bg.plot(decided[:1], ep.p[decided[:1]], ls="none", marker="*", ms=11, color=ONLINE_TEXT_COLOR,
                        zorder=5)
            held = np.flatnonzero(ep.on_hold & finite)             # the on-hold period: ONE o, at its first step
            if len(held):
                bg.plot(held[:1], ep.p[held[:1]], ls="none", marker="o", ms=9, mfc="none", mec="black", mew=1.8, zorder=6)
        bg.set_yticks([0, 0.5, 1])
        bg.tick_params(axis="y", colors=ONLINE_TEXT_COLOR, labelsize=7)
        bg.set_ylabel("online P(success)", color=ONLINE_TEXT_COLOR, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("step in episode")
    first_label = int(np.argmax(ep.label > 0.5)) if (ep.label > 0.5).any() else None
    first_trip = int(np.argmax(ep.trip)) if ep.tripped else None
    max_p = float(np.nanmax(ep.p)) if has_p else float("nan")
    held_steps = np.flatnonzero(ep.on_hold)
    hold_text = f"   |   on hold: steps {held_steps[0]}-{held_steps[-1]}" if len(held_steps) else ""
    online_text = ("no online prediction" if not ep.has_online else
                   (f"online P max {max_p:.2f}, success decision from step {first_trip}" if first_trip is not None
                    else f"online P max {max_p:.2f}, never decides success"))
    label_text = f"label from step {first_label}" if first_label is not None else "no label"
    fig.suptitle(f"{title}\n{label_text}   |   {online_text}{hold_text}", fontsize=10)
    handles = [Line2D([0], [0], color=c, lw=1.5, label=n) for n, c in XYZ_COLORS]
    handles += [Patch(color=GROUND_TRUTH_COLOR, alpha=0.30, label="your label: SPACE held (ground truth)"),
                Patch(color=ONLINE_COLOR, alpha=0.30, label="online prediction: P(success) value (dashed = threshold)"),
                Line2D([0], [0], ls="none", marker="*", ms=10, color=ONLINE_TEXT_COLOR,
                       label="* = first step where the online decision says the task is a success")]
    if ep.on_hold.any():
        handles.append(Line2D([0], [0], ls="none", marker="o", ms=9, mfc="none", mec="black", mew=1.8,
                              label="o = start of the on-hold period (zero-velocity hold, to the end of the trial)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ======================================================================================
# Main
# ======================================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setups", nargs="+", help="gain setup folder(s): nominal, soft, stiff (more than one = comparison)")
    parser.add_argument("--task", default="place_small", help="task folder (default: place_small)")
    parser.add_argument("--data-root", default=None,
                        help="replaces reward_model/<task>/<setup> (only with ONE setup, e.g. a NAS path)")
    parser.add_argument("--out", type=Path, default=None,
                        help="folder for the comparison of several setups (default: reward_model/<task>/comparison)")
    parser.add_argument("--overview", action="store_true",
                        help="also write p_vs_time.png: the online P(success) of all episodes of a setup in one figure "
                             "(and, with several setups, the comparison figure); off by default")
    parser.add_argument("--tol", type=float, default=0.15,
                        help="max time difference (s) between an episode step and the online step it is matched to")
    parser.add_argument("--nominal_pose", type=float, default=16.0, help="nominal pose gain (for zeta_eff)")
    parser.add_argument("--nominal_velocity", type=float, default=16.0, help="nominal velocity gain (for zeta_eff)")
    args = parser.parse_args()
    if args.data_root and len(args.setups) != 1:
        raise SystemExit("--data-root works with exactly one setup")

    threshold, window = 0.8, 5          # fallback only; the online files carry the values the robot used
    try:
        cfg = importlib.import_module(f"src.ptr.config.{args.task}_config").DEFAULT
        threshold, window = cfg.success_prob_threshold, cfg.success_window
    except Exception:   # noqa: BLE001 -- the config is only a fallback
        pass

    by_setup: dict[str, list[Episode]] = {}
    summaries = []
    for setup in args.setups:
        data_root = Path(args.data_root).expanduser() if args.data_root else REWARD_MODEL_DIR / args.task / setup
        eps = load_dataset(data_root, args.tol, threshold, window)
        n_online = sum(e.has_online for e in eps)
        info(f"{setup}: {len(eps)} episode(s) from {data_root / 'merged'}, {n_online} with an online prediction")
        for e in eps:
            if e.log and not e.has_online:
                warn(f"{e.name} (log {e.log}): no usable online prediction (file missing in online_pre/ or no step "
                     f"within {args.tol} s: a different clock?)")
            elif e.has_online and e.coverage < 0.5:
                warn(f"{e.name}: only {100 * e.coverage:.0f}% of the steps matched an online step; check the clocks")
        by_setup[setup] = eps
        s = summarize(setup, eps, args.nominal_pose, args.nominal_velocity)
        summaries.append(s)
        out_dir = data_root / "score"
        write_summaries([s], out_dir, {"task": args.task})
        for e in eps:
            plot_episode(e, out_dir / "episodes" / f"{e.name}.png",
                         f"{args.task} / {setup} / {e.name}" + (f" ({e.log})" if e.log else ""))
        if args.overview:
            plot_probability({setup: eps}, out_dir / "p_vs_time.png")
        ok(f"{setup}: wrote {out_dir} (one figure per episode in episodes/)")
    print_table(summaries)
    if len(args.setups) > 1:
        cmp_dir = args.out or REWARD_MODEL_DIR / args.task / "comparison"
        write_summaries(summaries, cmp_dir, {"task": args.task})
        if args.overview:
            plot_probability(by_setup, cmp_dir / "p_vs_time.png")
        ok(f"comparison -> {cmp_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
