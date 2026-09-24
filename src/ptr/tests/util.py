#!/usr/bin/env python3
"""Plotting/reporting utilities for src/ptr/tests/ diagnostic scripts.

Currently just the episode-reset "initial configuration" spread plot (see
reset_robot.py's --iterations, backed by _common.py::collect_reset_poses) --
kept in its own module (not inline in reset_robot.py, not merged into
_common.py) so it can be reused by any other script/notebook that wants to
visualize a set of already-collected gripper-tip poses -- e.g. re-plotting a
CSV this module already wrote, without re-running anything on the robot.
Task-agnostic: this module never imports a task's own config (e.g.
place_config.py) -- callers pass in whatever configured range they want
overlaid, already converted to mm/deg.
"""
import csv

import matplotlib
matplotlib.use("Agg")   # headless-safe -- no display required on a robot PC
import matplotlib.pyplot as plt
import numpy as np


def save_pose_csv(poses, out_path, *, jig_poses=None):
    """Write ``[iteration, x_mm, y_mm, yaw_deg]`` rows from an ``(N, 6)`` array
    of ``[x,y,z,rx,ry,rz]`` pose readings (meters/radians -- see
    ``MmtOnlineRlEnv.current_ee_pose()``), in the raw CHASSIS frame.

    ``jig_poses`` (optional, same shape/units): the SAME poses expressed in
    the demonstrated/"jig" (EEF-TARGET) frame instead -- see
    ``PlaceEnv.current_ee_pose_eef_target_frame()`` -- adds
    ``jig_x_mm``/``jig_y_mm``/``jig_yaw_deg`` columns alongside the chassis-
    frame ones, row-aligned by iteration."""
    poses = np.asarray(poses, np.float64)
    jig_poses = None if jig_poses is None else np.asarray(jig_poses, np.float64)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["iteration", "x_mm", "y_mm", "yaw_deg"]
        if jig_poses is not None:
            header += ["jig_x_mm", "jig_y_mm", "jig_yaw_deg"]
        writer.writerow(header)
        for i, pose in enumerate(poses):
            row = [i, f"{pose[0] * 1000:.3f}", f"{pose[1] * 1000:.3f}",
                  f"{np.degrees(pose[5]):.3f}"]
            if jig_poses is not None:
                jp = jig_poses[i]
                row += [f"{jp[0] * 1000:.3f}", f"{jp[1] * 1000:.3f}",
                       f"{np.degrees(jp[5]):.3f}"]
            writer.writerow(row)


def load_pose_csv(csv_path):
    """Load a CSV written by :func:`save_pose_csv` -- or anything else using
    the SAME ``x_mm``/``y_mm``/``yaw_deg``[/``jig_x_mm``/``jig_y_mm``/
    ``jig_yaw_deg``] column convention, e.g. mmt_online_rl.py::actor()/
    train_single_process()'s own per-episode ``onlinerl_*_initial_config_*.csv``
    (see that module's ``_initial_config_row``) -- back into ``(poses,
    jig_poses)`` arrays suitable for :func:`plot_initial_configuration_spread`.
    The leading id column (``iteration`` or ``episode``) is read positionally,
    not by name, so either source works.

    Each returned array is ``(N, 6)`` ``[x,y,z,rx,ry,rz]`` (meters/radians) --
    z/roll/pitch are left at 0 (neither writer records them; only x/y/yaw are
    meaningful for this plot). ``jig_poses`` is ``None`` if the CSV has no jig
    columns at all; rows with BLANK jig columns (e.g. no valid mobile-base
    calibration that episode) are simply dropped from ``jig_poses`` -- it can
    end up shorter than ``poses``, which plot_initial_configuration_spread
    doesn't require to match (the two rows are independent subplots)."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    poses = np.zeros((len(rows), 6), np.float64)
    for i, row in enumerate(rows):
        poses[i, 0] = float(row["x_mm"]) / 1000.0
        poses[i, 1] = float(row["y_mm"]) / 1000.0
        poses[i, 5] = np.radians(float(row["yaw_deg"]))

    if not rows or "jig_x_mm" not in rows[0]:
        return poses, None
    jig_rows = [r for r in rows if r["jig_x_mm"] not in ("", None)]
    if not jig_rows:
        return poses, None
    jig_poses = np.zeros((len(jig_rows), 6), np.float64)
    for i, row in enumerate(jig_rows):
        jig_poses[i, 0] = float(row["jig_x_mm"]) / 1000.0
        jig_poses[i, 1] = float(row["jig_y_mm"]) / 1000.0
        jig_poses[i, 5] = np.radians(float(row["jig_yaw_deg"]))
    return poses, jig_poses


def _render_xy_yaw_row(ax_xy, ax_yaw, poses, *, frame_label, xy_range_mm, yaw_range_deg,
                       origin_xy=None, origin_yaw=None):
    """Draw one (x/y scatter, yaw scatter) pair of panels for one frame's worth
    of ``(N, 6)`` ``[x,y,z,rx,ry,rz]`` pose readings onto already-created axes
    -- factored out of plot_initial_configuration_spread so the chassis-frame
    and (optional) jig-frame rows are drawn identically apart from what they
    center on, see below.

    ``origin_xy``/``origin_yaw``, if given, is a FIXED reference point/angle
    the ``xy_range_mm``/``yaw_range_deg`` box/band is centered on -- e.g.
    ``(0.0, 0.0)``/``0.0`` for a frame with a physically meaningful zero (the
    jig/EEF-target frame's own origin -- see
    ``pose_action_viewer_while_learning.py::XyYawPanel``, which centers its
    live view the SAME way, on ``DEMONSTRATED_CHASSIS_T_EEF_TARGET``'s own
    origin, NOT on whatever the live trail's own mean happens to be -- an
    off-center cluster is exactly the kind of thing this diagnostic should
    surface, not hide). ``None`` (the default) falls back to centering on
    this row's own OBSERVED MEAN instead -- appropriate for a frame with no
    such meaningful absolute zero (e.g. raw chassis-frame coordinates, which
    are arbitrary large numbers relative to the robot's own origin)."""
    n = len(poses)
    xy_mm = poses[:, :2] * 1000.0
    yaw_deg = np.degrees(poses[:, 5])
    center_xy = xy_mm.mean(axis=0) if origin_xy is None else np.asarray(origin_xy, np.float64)
    center_yaw = float(yaw_deg.mean()) if origin_yaw is None else float(origin_yaw)

    ax_xy.scatter(xy_mm[:, 0], xy_mm[:, 1], c=np.arange(n), cmap="viridis", zorder=3)
    for i, (x, y) in enumerate(xy_mm):
        ax_xy.annotate(str(i), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    if xy_range_mm is not None and (xy_range_mm[0] > 0 or xy_range_mm[1] > 0):
        rx, ry = xy_range_mm
        ax_xy.add_patch(plt.Rectangle(
            (center_xy[0] - rx, center_xy[1] - ry), 2 * rx, 2 * ry,
            fill=False, ls="--", ec="tab:red", lw=1.5, label="reference range"))
        ax_xy.legend(fontsize=8)
    # Origin marker distinct from the plain crosshair lines -- matches
    # XyYawPanel's cross at its own (fixed) origin (black here for visibility
    # on this module's white matplotlib background, vs. white-on-dark-canvas
    # there) -- so a FIXED origin and an auto-centered mean are visually
    # distinguishable at a glance.
    origin_color = "black" if origin_xy is not None else "gray"
    ax_xy.plot(*center_xy, marker="+", ms=14, mew=2, color=origin_color, zorder=4)
    ax_xy.axhline(center_xy[1], color=origin_color, lw=1.0 if origin_xy is not None else 0.5)
    ax_xy.axvline(center_xy[0], color=origin_color, lw=1.0 if origin_xy is not None else 0.5)
    ax_xy.set_xlabel("x (mm)")
    ax_xy.set_ylabel("y (mm)")
    ax_xy.set_title(f"gripper-tip x/y at reset ({frame_label})")
    ax_xy.set_aspect("equal", adjustable="datalim")

    ax_yaw.scatter(np.arange(n), yaw_deg, zorder=3)
    ax_yaw.axhline(center_yaw, color=("black" if origin_yaw is not None else "gray"),
                   lw=(1.5 if origin_yaw is not None else 0.5))
    if yaw_range_deg is not None and yaw_range_deg > 0:
        ax_yaw.axhline(center_yaw + yaw_range_deg, color="tab:red", ls="--", lw=1.5,
                      label="reference range")
        ax_yaw.axhline(center_yaw - yaw_range_deg, color="tab:red", ls="--", lw=1.5)
        ax_yaw.legend(fontsize=8)
    ax_yaw.set_xlabel("iteration")
    ax_yaw.set_ylabel("yaw (deg)")
    ax_yaw.set_title(f"gripper-tip yaw at reset ({frame_label})")


def plot_initial_configuration_spread(poses, out_path, *, jig_poses=None, title="",
                                      xy_range_mm=None, yaw_range_deg=None,
                                      jig_reference_xy_mm=None, jig_reference_yaw_deg=None):
    """Save a PNG from an ``(N, 6)`` array of ``[x,y,z,rx,ry,rz]`` pose readings
    (meters/radians -- see ``MmtOnlineRlEnv.current_ee_pose()``), in the raw
    CHASSIS frame: one row of panels, left = top-down x/y (mm) scatter (points
    colored/annotated by iteration index), right = yaw (deg) per iteration,
    both centered on this run's own OBSERVED MEAN (chassis coordinates have no
    meaningful absolute zero for this purpose).

    ``xy_range_mm`` (``(rx, ry)`` half-widths, mm) and ``yaw_range_deg`` (a
    scalar half-width, deg), if given, overlay the CONFIGURED random-bias
    range (e.g. place_config.py's ``PlaceResetConfig.random_target_bias_xyz_
    range``/``rpy_range``, converted by the caller) as a dashed box/band on
    that chassis-frame row -- exact there, since chassis frame IS the frame
    that range is actually defined/sampled in (see place_config.py's field
    comments). Leave ``None`` to skip.

    ``jig_poses`` (optional, same shape/units): the SAME poses expressed in
    the demonstrated/"jig" (EEF-TARGET) frame instead (see
    ``PlaceEnv.current_ee_pose_eef_target_frame()``) -- adds a SECOND row of
    panels below the chassis-frame one, following
    ``pose_action_viewer_while_learning.py::XyYawPanel``'s convention for that
    SAME frame: centered on the frame's own FIXED origin/0-yaw (NOT this run's
    mean -- an off-center cluster is a real signal worth seeing, not
    something to hide by re-centering), with ``jig_reference_xy_mm``/
    ``jig_reference_yaw_deg`` (that viewer's own ``--state_range``/
    ``--orientation_range``, i.e. ``PlaceEnv.STATE_RANGE``/``ORIENTATION_
    RANGE`` converted by the caller) drawn as the reference box/band around
    that fixed origin.

    IMPORTANT: don't reuse ``xy_range_mm``/``yaw_range_deg`` (the chassis-
    frame random-bias range) as ``jig_reference_xy_mm``/``jig_reference_yaw_
    deg`` -- the jig/EEF-target frame is ROTATED relative to chassis frame by
    a task-specific amount (for today's place setup, ~95 deg -- confirmed via
    ``DEMONSTRATED_CHASSIS_T_EEF_TARGET``'s own recorded orientation), so an
    axis-aligned chassis-frame box does NOT transfer directly onto the
    (differently-oriented) jig-frame panel's x/y axes."""
    poses = np.asarray(poses, np.float64)
    n_rows = 1 if jig_poses is None else 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(11, 5 * n_rows), squeeze=False)

    _render_xy_yaw_row(axes[0][0], axes[0][1], poses, frame_label="chassis frame",
                       xy_range_mm=xy_range_mm, yaw_range_deg=yaw_range_deg)
    if jig_poses is not None:
        jig_poses = np.asarray(jig_poses, np.float64)
        _render_xy_yaw_row(axes[1][0], axes[1][1], jig_poses, frame_label="jig/EEF-target frame",
                           xy_range_mm=jig_reference_xy_mm, yaw_range_deg=jig_reference_yaw_deg,
                           origin_xy=(0.0, 0.0), origin_yaw=0.0)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
