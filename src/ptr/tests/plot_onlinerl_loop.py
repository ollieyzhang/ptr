#!/usr/bin/env python3
"""
Plot an online-RL actor CSV: autonomous success rate and intervention ratio over
training. Works on mmt_online_rl.py's ``onlinerl_actor_*.csv`` (and any CSV with the columns this reads):
``step, wall_time, reward, r_step, n_ep, intvn_per_100, route, terminated,
truncated``.

Produces a 2-panel figure (shared step axis), built by one ``plot()`` function so
future panels (reward, buffer growth, ...) just get added there:
  1. Success rate: BOTH the raw rate and the AUTONOMOUS rate, plotted together
     (raw dashed gray, autonomous solid green) so the gap between them is
     visible on one plot -- that gap IS the "propped up by intervention" story.
     Both are rolling fractions of the trailing N EPISODES (not steps). Raw
     counts any ``terminated`` episode ending as a success, regardless of
     intervention. Autonomous additionally requires ZERO intervention steps
     anywhere in that episode (no ``route == "demo"`` row) -- an episode that
     only succeeded because a human corrected it isn't evidence the POLICY can
     do it, and counting it as a plain success is exactly the misleading
     pattern that made early real-robot Place-run success numbers look better
     than the autonomous policy actually was. Both curves' window denominator
     is always the full N episodes (intervened ones count as 0 for the
     autonomous curve, not excluded), so an intervention-heavy stretch can't
     inflate either rate by shrinking its own denominator.
  2. Intervention: one red vertical line per intervened step (``route ==
     "demo"``, straight from the per-step column) -- NOT the logged
     ``intvn_per_100`` (a rolling <=100-step COUNT hardcoded to the actor's
     own deque(maxlen=100)); this is that same idea at window=1, i.e. exactly
     which steps were a human override, no smoothing/rolling to obscure it.
  3. Episode length (raw + smoothed) vs. the step each episode ended at -- a
     second, continuous (not binary success/fail) training-speed signal: a
     policy reaching the goal in fewer steps is getting more decisive even
     between success/failure flips.

A caption below reports total episode count and average steps/episode.

Also PRINTS (not plotted) a milestone table to stdout: the episode/step/estimated
wall-clock time of first autonomous success, first time the rolling AUTONOMOUS
success rate reaches each of ``--milestones`` (default 30/50/70/90%), and
"final convergence" -- the point after which the rate never drops below
``--converge_threshold`` (default 90%) again, distinct from merely touching that
number once (this curve is noisy; a milestone can be touched by a transient
spike well before the policy is actually reliable at that level). Wall-clock
here is an IDEALIZED estimate from ``--control_hz`` (default 5, i.e. each 5
actor steps = 1 second) -- NOT the CSV's own logged ``wall_time`` (which
includes reset/pause overhead) -- so it's a clean, comparable "how many actor
control-steps would this take" figure, not a claim about how long the actual
run took.

If a matching mmt_online_rl.py LEARNER csv can be found (same directory,
``onlinerl_learner_*.csv`` -- pass ``--learner_csv`` to override/point at one
explicitly), a SECOND figure is also produced, saved next to that learner CSV:
  4. SAC temperature (``actor.temperature``) vs. LEARNER step (a gradient-update
     counter, NOT the same axis as the actor panels above -- keeping this a
     separate figure with its own x-axis avoids implying a false alignment).
  5. Entropy (``actor.entropy``) vs. learner step, with ``--target_entropy``
     drawn as a reference line -- makes "the auto-tuner is chasing a floor it
     can't hold" visible directly, instead of requiring it to be explained.
  6. ``critic.predicted_qs`` and ``critic.target_qs`` vs. learner step, with the
     theoretical ceiling ``1/(1-discount)`` (reward in [0,1]) drawn as a
     reference line via ``--discount`` -- makes a Q-value collapse land as
     visibly dramatic rather than just a number in a table.
No learner CSV -> that second figure is skipped with a printed note, not an
error (older/other CSV formats without ``update_metrics_json`` won't have one).

Saved as PNGs next to their source CSVs, not shown interactively -- must work
headless on a robot PC with no display (see ``matplotlib.use("Agg")`` below).

Usage:
    uv run python src/ptr/tests/plot_onlinerl_loop.py                       # latest CSV
    uv run python src/ptr/tests/plot_onlinerl_loop.py --csv path/to/it.csv
    uv run python src/ptr/tests/plot_onlinerl_loop.py --success_window 50
    uv run python src/ptr/tests/plot_onlinerl_loop.py --learner_csv path/to/learner.csv

    # A crash-resumed run has MULTIPLE onlinerl_actor_*.csv/onlinerl_learner_*.csv
    # files in its --checkpoint_path dir (a fresh timestamped one per actor/learner
    # (re)start, see mmt_online_rl.py). --dir plots ALL of them as one continuous
    # timeline instead of just the latest phase:
    uv run python src/ptr/tests/plot_onlinerl_loop.py --dir src/ptr/training/outputs/place_small_20260908v3.1
"""
import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import textwrap

import matplotlib
matplotlib.use("Agg")   # headless-safe -- no display required on a robot PC
import matplotlib.pyplot as plt
import numpy as np

# Journal style: SciencePlots `science` + `no-latex` settings (garrettj403/SciencePlots, MIT) and Paul Tol's
# colour-blind-safe "bright" colours. Same values as report/scripts/plot_reward_radar.py.
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "text.usetex": False,
    "font.size": 16, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 14,   # doubled (was 8/8/8/7) for slides
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "axes.linewidth": 0.5, "grid.linewidth": 0.4, "lines.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
}
matplotlib.rcParams.update(STYLE)
C_BLUE, C_RED, C_GREEN, C_PURPLE, C_GRAY = "#4477AA", "#EE6677", "#228833", "#AA3377", "#555555"
FIG_W = 7.2   # inches, about two journal columns

_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def _task_name(run_dir_name):
    """Figure titles show the task only (e.g. place_middle_cam), not the whole run-folder name."""
    m = re.match(r"place_(?:small|middle|large)(?:_cam)?", run_dir_name)
    return m.group(0) if m else run_dir_name


def _to_bool(s):
    return str(s).strip().lower() in ("true", "1", "yes")


def _to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows.")
    return {
        "step": np.array([int(r["step"]) for r in rows]),
        "n_ep": np.array([int(r["n_ep"]) for r in rows]),
        "reward": np.array([_to_float(r["reward"]) for r in rows]),
        "r_step": np.array([_to_float(r["r_step"]) for r in rows]),
        "intvn_per_100": np.array([_to_float(r["intvn_per_100"]) for r in rows]),
        "route": np.array([r["route"] for r in rows]),
        "terminated": np.array([_to_bool(r["terminated"]) for r in rows]),
        "truncated": np.array([_to_bool(r["truncated"]) for r in rows]),
    }


def _metric(metrics, key):
    """One scalar out of a learner row's parsed update_metrics_json -- values
    come through as a plain float most of the time, but occasionally as a
    single-element list (jax array logging quirk); handle both."""
    v = metrics[key]
    return float(v[0] if isinstance(v, list) else v)


def load_learner_csv(path):
    """mmt_online_rl.py learner CSV: step, wall_time, replay_size, demo_size,
    n_ep, last_ep_return, last_ep_length, update_metrics_json. Pulls the four
    SAC diagnostics plotted by plot_learner() out of the per-row JSON blob."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no data rows.")
    metrics = [json.loads(r["update_metrics_json"]) for r in rows]
    return {
        "step": np.array([int(r["step"]) for r in rows]),
        "temperature": np.array([_metric(m, "actor.temperature") for m in metrics]),
        "entropy": np.array([_metric(m, "actor.entropy") for m in metrics]),
        "predicted_qs": np.array([_metric(m, "critic.predicted_qs") for m in metrics]),
        "target_qs": np.array([_metric(m, "critic.target_qs") for m in metrics]),
    }


def find_matching_learner_csv(actor_csv_path):
    """Best-effort: the most recently modified onlinerl_learner_*.csv next to
    `actor_csv_path`. Returns None (not an error) if there isn't one -- e.g. a
    single-process or older-format CSV with no separate learner file."""
    matches = sorted(Path(actor_csv_path).parent.glob("onlinerl_learner_*.csv"),
                     key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


_TS_RE = re.compile(r"(\d{8}_\d{6})$")


def _filename_timestamp(path):
    """Parse the trailing ``_YYYYMMDD_HHMMSS`` out of an
    onlinerl_actor/learner_<task>_<timestamp>.csv stem (see mmt_online_rl.py's
    run_id) -- the run's actual start time, unlike file mtime (which a copy/
    rsync between machines, e.g. the robot PC <-> a dev box, would bump).
    Falls back to mtime for a CSV that doesn't follow this naming (e.g. an
    older/other-script format), so sorting never hard-errors on a stray file."""
    m = _TS_RE.search(path.stem)
    if m:
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    return datetime.fromtimestamp(path.stat().st_mtime)


def find_run_csvs(run_dir, prefix):
    """Every ``<prefix>_*.csv`` in `run_dir` (e.g. prefix="onlinerl_actor"),
    sorted oldest-first by `_filename_timestamp` -- one file per actor/learner
    process (re)start of a crash-resumed run (see mmt_online_rl.py's
    _run_output_path), in the order those phases actually happened."""
    return sorted(Path(run_dir).glob(f"{prefix}_*.csv"), key=_filename_timestamp)


def load_csv_sequence(paths):
    """Load + concatenate multiple onlinerl_actor_*.csv phases (already sorted
    chronologically by the caller) into one continuous timeline.

    A fresh actor process's `step`/`n_ep` counters both restart at 0 (see
    actor()'s ``for step in tqdm.tqdm(range(FLAGS.actor_max_steps))`` and its
    local ``n_ep`` -- neither is crash-resume-persisted, unlike the learner's
    checkpointed step). Concatenating the raw arrays as-is would make every
    phase after the first overlap phase 1 back at the origin instead of
    continuing it, and would collide episode ids across phases (a rolling
    per-episode computation keys off `n_ep` alone). So every phase after the
    first has both fields shifted to start right after the previous phase's
    last value.

    Returns (data, resume_steps, resume_episodes): `resume_steps`/
    `resume_episodes` are the (already-shifted) step/episode-id value at the
    start of every phase from the second one onward -- exactly where a
    "training resumed" marker belongs on a step-axis panel vs. an
    episode-axis one, respectively (see plot()'s two different x-axes)."""
    combined = None
    step_offset = ep_offset = 0
    resume_steps, resume_episodes = [], []
    for path in paths:
        try:
            d = load_csv(path)
        except ValueError:   # header-only/empty CSV -- a phase that crashed
            print(f"[plot] {path} has no data rows -- skipping.")   # before logging anything (e.g. a
            continue                                                # failed launch); not a real phase
        d["step"] = d["step"] + step_offset
        d["n_ep"] = d["n_ep"] + ep_offset
        if combined is not None:
            resume_steps.append(int(d["step"][0]))
            resume_episodes.append(int(d["n_ep"][0]))
            combined = {k: np.concatenate([combined[k], d[k]]) for k in combined}
        else:
            combined = d
        step_offset = int(d["step"][-1]) + 1
        ep_offset = int(d["n_ep"][-1]) + 1
    return combined, resume_steps, resume_episodes


def load_learner_csv_sequence(paths):
    """Load + concatenate multiple onlinerl_learner_*.csv phases into one
    continuous timeline. Unlike the actor, a resumed learner's `step` already
    continues from the last checkpoint (see mmt_online_rl.py's _resume_step),
    so no offset is needed in the normal case -- but a phase is only shifted
    if its first raw step wouldn't otherwise continue strictly after the
    previous phase's last one, so this stays correct even if that ever isn't
    true (e.g. --checkpoint_path omitted for one phase). Returns (data,
    resume_steps), mirroring load_csv_sequence."""
    combined = None
    prev_max_step = None
    resume_steps = []
    for path in paths:
        try:
            d = load_learner_csv(path)
        except ValueError:   # header-only/empty CSV -- a phase that crashed
            print(f"[plot] {path} has no data rows -- skipping.")   # before logging anything
            continue
        if prev_max_step is not None:
            if d["step"][0] <= prev_max_step:
                d["step"] = d["step"] + (prev_max_step + 1 - d["step"][0])
            resume_steps.append(int(d["step"][0]))
        if combined is None:
            combined = d
        else:
            combined = {k: np.concatenate([combined[k], d[k]]) for k in combined}
        prev_max_step = int(d["step"][-1])
    return combined, resume_steps


def _mark_interventions(ax, steps, y=1.1, height=0.04):
    """Short red tick marks for each intervened step, at a fixed height `y`
    (ABOVE the data range, e.g. success rate's own [0, 1]) -- lets an
    intervention-heavy stretch be read directly off a curve panel (e.g.
    success rate) without covering the curve itself, unlike a full-height
    vline. Caller must widen its own ylim to fit `y` (this does not touch
    ylim, so multiple calls/other markers on the same axis don't fight over it)."""
    if not steps.size:
        return
    ax.vlines(steps, y - height / 2, y + height / 2, color=C_RED,
             linewidth=0.5, alpha=0.7, label="Intervened step")


def _mark_resumes(ax, resume_steps, labeled=False):
    """Draw a vertical 'training resumed' marker at each step in
    `resume_steps` -- only the FIRST gets a legend label (`labeled` tracks
    this across multiple axes/calls) so N resume points don't produce N
    identical legend entries."""
    for step in resume_steps:
        ax.axvline(step, color="black", linestyle=":", linewidth=0.8, alpha=0.7,
                  label=("Training resumed" if not labeled else None))
        labeled = True
    return labeled


def _episode_summary(data):
    """Per-episode (in n_ep order of first appearance) episode id, start/end
    step, success (terminated at that episode's last row), whether ANY row in
    that episode was an intervention (route == "demo"), the intervention
    RATIO (fraction of that episode's own steps with route == "demo", vs. the
    plain any/none `intervened` flag), and episode length. One entry per
    episode, including a still-in-progress final episode with no terminated/
    truncated row yet (excluded by the caller wherever only ENDED episodes
    matter). `start_step`/`end_step` are that episode's actual first/last
    logged step -- lets a caller draw a per-episode value (e.g.
    intvn_ratio) as a horizontal segment spanning EXACTLY the steps that
    belong to it, instead of a single point that hides which steps are whose."""
    ep_ids = []
    seen = set()
    for e in data["n_ep"]:
        if e not in seen:
            seen.add(e)
            ep_ids.append(e)
    start_step, end_step, success, intervened, intvn_ratio, length = [], [], [], [], [], []
    for e in ep_ids:
        mask = data["n_ep"] == e
        rows_terminated = data["terminated"][mask]
        rows_truncated = data["truncated"][mask]
        ended = rows_terminated[-1] or rows_truncated[-1]
        start_step.append(data["step"][mask][0])
        end_step.append(data["step"][mask][-1])
        success.append(bool(rows_terminated[-1]) if ended else False)
        is_demo = data["route"][mask] == "demo"
        intervened.append(bool(is_demo.any()))
        intvn_ratio.append(float(is_demo.mean()))
        length.append(int(mask.sum()))
    return (np.array(ep_ids), np.array(start_step), np.array(end_step),
            np.array(success, dtype=bool), np.array(intervened, dtype=bool),
            np.array(intvn_ratio), np.array(length))


def _rolling_mean(flags, window):
    """Trailing `window`-element rolling mean of a 0/1 array, one output per
    input element (shorter window at the very start)."""
    flags = flags.astype(np.float64)
    if flags.size == 0:
        return flags
    return np.array([flags[max(0, i - window + 1):i + 1].mean()
                      for i in range(flags.size)])


def _success_rate(data, window):
    """Rolling RAW success rate over the trailing `window` EPISODES: 1.0 if
    that episode ended via `terminated` (task success), REGARDLESS of whether
    a human intervened during it. Kept alongside `_autonomous_success_rate`
    (not replaced) specifically so the gap between the two is visible on one
    plot -- that gap IS the "propped up by intervention" story. Returns
    (ep_end_steps, rolling_rate), one point per episode end."""
    _, _, end_step, success, _, _, _ = _episode_summary(data)
    return end_step, _rolling_mean(success, window)


def _autonomous_success_rate(data, window):
    """Rolling AUTONOMOUS success rate over the trailing `window` EPISODES: 1.0
    for an episode that both succeeded (terminated) AND had zero intervention
    steps, 0.0 otherwise (a truncated episode, or a success propped up by a
    human correction). The window denominator is always `window` episodes
    (or fewer at the start) -- intervened episodes are NOT dropped from the
    denominator, so an intervention-heavy stretch can't inflate the rate.
    Returns (ep_end_steps, rolling_rate), one point per episode end."""
    _, _, end_step, success, intervened, _, _ = _episode_summary(data)
    return end_step, _rolling_mean(success & ~intervened, window)


def _format_seconds(s):
    """`s` (float seconds) -> "Xh Ym Zs", dropping leading zero units."""
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"


def compute_milestones(data, success_window, milestones=(0.3, 0.5, 0.7, 0.9),
                       converge_threshold=0.9, control_hz=5.0):
    """Milestone table: episode/step/idealized-wall-clock (step / control_hz)
    of (1) the first fully autonomous success (a single episode, not a rate),
    (2) the first episode at which the ROLLING AUTONOMOUS success rate
    (_autonomous_success_rate, same window as the plotted curve) reaches each
    of `milestones`, and (3) "final convergence": the first episode after
    which that rolling rate never drops below `converge_threshold` again --
    deliberately distinct from merely touching that threshold once, since a
    noisy curve can spike through a level well before the policy is reliably
    there. Returns a list of (label, episode_id or None, step or None,
    seconds or None) tuples -- None fields mean "not reached in this run"."""
    ep_ids, _, end_step, success, intervened, _, _ = _episode_summary(data)
    autonomous = success & ~intervened
    rows = []

    first_idx = np.flatnonzero(autonomous)
    if first_idx.size:
        i = first_idx[0]
        rows.append(("first autonomous success", ep_ids[i], end_step[i]))
    else:
        rows.append(("first autonomous success", None, None))

    rate = _rolling_mean(autonomous, success_window)
    for m in milestones:
        reached = np.flatnonzero(rate >= m)
        if reached.size:
            i = reached[0]
            rows.append((f"reaches {m:.0%} (rolling {success_window}-ep rate)",
                        ep_ids[i], end_step[i]))
        else:
            rows.append((f"reaches {m:.0%} (rolling {success_window}-ep rate)", None, None))

    below = rate < converge_threshold
    if below.any():
        last_below = np.flatnonzero(below)[-1]
        converge_i = last_below + 1 if last_below + 1 < rate.size else None
    else:
        converge_i = 0 if rate.size else None
    if converge_i is not None:
        rows.append((f"final convergence (never drops below {converge_threshold:.0%} again)",
                    ep_ids[converge_i], end_step[converge_i]))
    else:
        rows.append((f"final convergence (never drops below {converge_threshold:.0%} again)",
                    None, None))

    return [(label, ep, step, (step / control_hz) if step is not None else None)
            for label, ep, step in rows]


def print_milestones(milestones, total_steps, control_hz=5.0):
    """Print compute_milestones()'s table, plus total run time, to stdout."""
    print("\nMilestones (episode | actor step | idealized wall-clock @ "
         f"{control_hz:g} Hz control):")
    for label, ep, step, seconds in milestones:
        if ep is None:
            print(f"  {label:<55s} not reached")
        else:
            print(f"  {label:<55s} episode {ep:<6d} step {step:<8d} "
                 f"{_format_seconds(seconds)}")
    print(f"  {'total run':<55s} {'':<6}  step {total_steps:<8d} "
         f"{_format_seconds(total_steps / control_hz)}")


def _intervened_steps(data):
    """The actual step numbers where route == "demo" (a human intervened) --
    per-step ground truth from the `route` column, i.e. an intervention ratio
    with window=1 (each step is either 1 or 0, nothing rolled/averaged). NOT
    the logged `intvn_per_100` (a rolling <=100-step COUNT hardcoded to the
    actor's own deque(maxlen=100), see mmt_online_rl.py:527/559/565)."""
    return data["step"][data["route"] == "demo"]


def _smooth(y, window):
    """Centered moving average, edge-padded (not zero-padded) so it doesn't fake a
    dip toward 0 at the start/end of the series -- just a display smoother, doesn't
    change what's on disk."""
    if window <= 1 or y.size < 2:
        return y
    window = min(window, y.size)
    pad_lo = window // 2
    pad_hi = window - 1 - pad_lo
    padded = np.pad(y, (pad_lo, pad_hi), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def plot(data, title, out_path, success_window=30, length_smooth=25,
        resume_steps=(), resume_episodes=()):
    """Three panels: (a) success rate vs. step, (b) per-episode intervention ratio with the same two success
    curves vs. episode (one shared 0-1 axis, no twin axis), (c) episode length vs. episode.
    (b) and (c) are indexed by EPISODE, so they share x with each other but not with (a)."""
    fig = plt.figure(figsize=(FIG_W, 11.0))
    axes = [fig.add_subplot(3, 1, 1), fig.add_subplot(3, 1, 2), None]
    axes[2] = fig.add_subplot(3, 1, 3, sharex=axes[1])
    labeled = False
    win = f"{success_window}-episode window"

    ax = axes[0]
    ep_steps_raw, rate_raw = _success_rate(data, success_window)
    ep_steps_auto, rate_auto = _autonomous_success_rate(data, success_window)
    if ep_steps_raw.size:
        ax.plot(ep_steps_raw, rate_raw, color=C_GRAY, linestyle="--", label="Success rate (all)")
    if ep_steps_auto.size:
        ax.plot(ep_steps_auto, rate_auto, color=C_GREEN, linewidth=1.3,
                label="Autonomous success rate")
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    _mark_interventions(ax, _intervened_steps(data))
    labeled = _mark_resumes(ax, resume_steps, labeled)
    ax.set_ylabel("Success rate")
    ax.set_xlabel("Training step")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    ax.set_title("(a) Success rate versus training step", loc="left")

    ax = axes[1]
    ep_ids, _, _, success, intervened, ep_intvn_ratio, ep_lengths = _episode_summary(data)
    if ep_ids.size:
        # per-episode intervention ratio: raw points, deliberately not smoothed
        ax.scatter(ep_ids, ep_intvn_ratio, color=C_RED, s=5, alpha=0.7, linewidths=0,
                   label="Intervention ratio")
        ax.plot(ep_ids, _rolling_mean(success, success_window), color=C_GRAY, linestyle="--",
                label="Success rate (all)")
        ax.plot(ep_ids, _rolling_mean(success & ~intervened, success_window), color=C_GREEN, linewidth=1.3,
                label="Autonomous success rate")
    labeled = _mark_resumes(ax, resume_episodes, labeled)
    ax.set_ylim(-0.05, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Fraction")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    ax.set_title("(b) Intervention ratio and success rate versus episode", loc="left")

    ax = axes[2]
    if ep_ids.size:
        ax.plot(ep_ids, ep_lengths, color=C_BLUE, alpha=0.3, linewidth=0.6, label="Episode length")
        ax.plot(ep_ids, _smooth(ep_lengths.astype(np.float64), length_smooth), color=C_BLUE, linewidth=1.3,
                label="Moving average")
    _mark_resumes(ax, resume_episodes, labeled)
    ax.set_ylabel("Episode length (steps)")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    ax.set_title("(c) Episode length versus episode", loc="left")

    fig.suptitle(title, fontsize=18)
    note = (f"Total episodes: {ep_lengths.size}; mean episode length: {ep_lengths.mean():.1f} steps. Rolling windows: {win} for success rates, "
            f"{length_smooth} episodes for the moving average. Success = episode ended by the learned success classifier; "
            "autonomous = no intervention step in the episode.")
    fig.text(0.5, 0.004, textwrap.fill(note, 72), ha="center", va="bottom", fontsize=13, color=C_GRAY)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.12, hspace=0.62)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_learner(data, title, out_path, target_entropy=-3.0, discount=0.97,
                 resume_steps=()):
    """SAC temperature / entropy / Q-value diagnostics vs. LEARNER step (a gradient-update counter, not the
    actor step of plot()), so this is a separate figure."""
    fig, axes = plt.subplots(3, 1, figsize=(FIG_W, 7.0), sharex=True)
    labeled = False

    ax = axes[0]
    ax.plot(data["step"], data["temperature"], color=C_PURPLE)
    labeled = _mark_resumes(ax, resume_steps, labeled)
    if resume_steps:
        ax.legend(loc="best")
    ax.set_ylabel(r"Temperature $\alpha$")
    ax.grid(True, alpha=0.3)
    ax.set_title("(a) SAC temperature", loc="left")

    ax = axes[1]
    ax.plot(data["step"], data["entropy"], color=C_BLUE, label="Policy entropy")
    ax.axhline(target_entropy, color="black", linestyle="--", linewidth=0.8, label=f"Target entropy = {target_entropy:g}")
    labeled = _mark_resumes(ax, resume_steps, labeled)
    ax.set_ylabel("Entropy")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_title("(b) Policy entropy", loc="left")

    ax = axes[2]
    ceiling = 1.0 / (1.0 - discount)
    ax.plot(data["step"], data["predicted_qs"], color=C_BLUE, label="Predicted Q")
    ax.plot(data["step"], data["target_qs"], color=C_GREEN, linestyle="--", alpha=0.9, label="Target Q")
    ax.axhline(ceiling, color="black", linestyle=":", linewidth=0.8, label=f"Ceiling $1/(1-\\gamma)$ = {ceiling:.1f}")
    _mark_resumes(ax, resume_steps, labeled)
    ax.set_ylabel("Q-value")
    ax.set_xlabel("Learner step (gradient updates)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_title("(c) Predicted and target Q-values", loc="left")

    fig.suptitle(title, fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def find_latest_csv():
    matches = sorted(_OUTPUTS_DIR.glob("onlinerl_loop_*.csv"), key=lambda p: p.stat().st_mtime)
    if not matches:
        raise SystemExit(f"No onlinerl_loop_*.csv found in {_OUTPUTS_DIR}. "
                         f"Run training/mmt_online_rl.py first.")
    return matches[-1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=None,
                   help="Path to an onlinerl_loop_*.csv (default: the most "
                        "recently modified one in outputs/). Ignored if --dir "
                        "is given.")
    p.add_argument("--dir", default=None,
                   help="A --checkpoint_path dir (e.g. src/ptr/training/outputs/"
                        "place_small_20260908v3.1) holding MULTIPLE onlinerl_actor_*.csv/"
                        "onlinerl_learner_*.csv phases from a crash-resumed run -- "
                        "loads every one, sorted by the timestamp in its filename, "
                        "concatenated into one continuous timeline (each actor "
                        "phase's step/n_ep, which restart at 0 on every actor "
                        "process, are shifted to continue the previous phase's "
                        "instead of overlapping it -- see load_csv_sequence), with "
                        "a 'training resumed' marker at the start of every phase "
                        "after the first. Combined PNGs are saved as "
                        "<dir_name>_actor_combined.png/<dir_name>_learner_combined.png "
                        "inside `dir`. Overrides --csv/--learner_csv.")
    p.add_argument("--success_window", type=int, default=30,
                   help="Rolling window size, in EPISODES, for the success rate.")
    p.add_argument("--length_smooth", type=int, default=25,
                   help="Moving-average window size, in EPISODES, smoothing "
                        "the episode-length curve (1 = no smoothing).")
    p.add_argument("--learner_csv", default=None,
                   help="Path to the matching onlinerl_learner_*.csv (default: "
                        "auto-detect the most recent one next to --csv). Pass "
                        "'none' to skip the learner figure entirely.")
    p.add_argument("--target_entropy", type=float, default=-3.0,
                   help="Reference line on the entropy panel (SAC library "
                        "default is -action_dim/2; pass the actual value used.")
    p.add_argument("--discount", type=float, default=0.97,
                   help="Discount factor, for the Q-value ceiling reference "
                        "line 1/(1-discount) (reward assumed in [0,1]).")
    p.add_argument("--milestones", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9],
                   help="Rolling autonomous-success-rate thresholds to report "
                        "episode/step/time for (default: 0.3 0.5 0.7 0.9).")
    p.add_argument("--converge_threshold", type=float, default=0.9,
                   help="Final-convergence threshold: the rolling rate must "
                        "never drop below this again for the rest of the run.")
    p.add_argument("--control_hz", type=float, default=5.0,
                   help="Actor control frequency, for converting steps to an "
                        "idealized wall-clock time (step / control_hz seconds).")
    return p.parse_args()


def main():
    args = parse_args()

    if args.dir:
        run_dir = Path(args.dir)
        actor_paths = find_run_csvs(run_dir, "onlinerl_actor")
        if not actor_paths:
            raise SystemExit(f"No onlinerl_actor_*.csv found in {run_dir}.")
        data, resume_steps, resume_episodes = load_csv_sequence(actor_paths)
        n = len(actor_paths)
        title = f"{_task_name(run_dir.name)} (actor, {n} phase{'s' if n != 1 else ''})"
        out_path = run_dir / f"{run_dir.name}_actor_combined.png"
        plot(data, title, out_path, success_window=args.success_window,
             length_smooth=args.length_smooth, resume_steps=resume_steps,
             resume_episodes=resume_episodes)
        print(f"[plot] {n} actor CSV(s) in {run_dir} -> {out_path}")

        milestones = compute_milestones(
            data, success_window=args.success_window, milestones=args.milestones,
            converge_threshold=args.converge_threshold, control_hz=args.control_hz)
        print_milestones(milestones, total_steps=int(data["step"][-1]),
                         control_hz=args.control_hz)

        learner_paths = [] if (args.learner_csv and args.learner_csv.lower() == "none") \
            else find_run_csvs(run_dir, "onlinerl_learner")
        if not learner_paths:
            print("[plot] no onlinerl_learner_*.csv found -- skipping temperature/"
                  "entropy/Q-value figure.")
        else:
            ldata, lresume = load_learner_csv_sequence(learner_paths)
            m = len(learner_paths)
            lout_path = run_dir / f"{run_dir.name}_learner_combined.png"
            plot_learner(ldata, f"{_task_name(run_dir.name)} (learner, {m} phase{'s' if m != 1 else ''})",
                        lout_path, target_entropy=args.target_entropy,
                        discount=args.discount, resume_steps=lresume)
            print(f"[plot] {m} learner CSV(s) in {run_dir} -> {lout_path}")
        return

    csv_path = Path(args.csv) if args.csv else find_latest_csv()
    data = load_csv(csv_path)
    out_path = csv_path.with_suffix(".png")
    plot(data, csv_path.stem, out_path,
         success_window=args.success_window, length_smooth=args.length_smooth)
    print(f"[plot] {csv_path} -> {out_path}")

    milestones = compute_milestones(
        data, success_window=args.success_window, milestones=args.milestones,
        converge_threshold=args.converge_threshold, control_hz=args.control_hz)
    print_milestones(milestones, total_steps=int(data["step"][-1]),
                     control_hz=args.control_hz)

    if args.learner_csv and args.learner_csv.lower() == "none":
        learner_csv_path = None
    else:
        learner_csv_path = Path(args.learner_csv) if args.learner_csv \
            else find_matching_learner_csv(csv_path)
    if learner_csv_path is None:
        print("[plot] no matching learner CSV found -- skipping temperature/"
              "entropy/Q-value figure.")
    else:
        learner_data = load_learner_csv(learner_csv_path)
        learner_out_path = learner_csv_path.with_suffix(".png")
        plot_learner(learner_data, learner_csv_path.stem, learner_out_path,
                    target_entropy=args.target_entropy, discount=args.discount)
        print(f"[plot] {learner_csv_path} -> {learner_out_path}")


if __name__ == "__main__":
    main()
