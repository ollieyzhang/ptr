#!/usr/bin/env python3
"""
Live-updating viewer for plot_onlinerl_loop.py's 6 plots (3 actor-panel +
3 learner-panel figures) -- meant to run on the LEARNER PC, alongside
run_learner.sh's background log-sync loop pulling the actor's CSV/meta.json
logs in from the robot PC, so this always has fresh data to show without
touching either machine's training process at all.

Uses OpenCV (cv2.imshow), NOT an interactive matplotlib backend -- same
reason as pose_action_viewer_while_learning.py/reward_viewer_while_learning.py
(see their own docstrings): an interactive matplotlib backend (TkAgg/
Qt5Agg/...) needs a system GUI toolkit package (e.g. python3-tk) that often
isn't installed and isn't otherwise a dependency this project needs, while
cv2 -- already a dependency for every other live viewer in this file's
family -- works out of the box.

Re-runs plot_onlinerl_loop.py --dir <run_dir> as a SEPARATE PROCESS every
--interval seconds, then loads and displays the resulting PNGs
(<dir_name>_actor_combined.png, <dir_name>_learner_combined.png -- together,
all 6 panels) side by side in one window. A plotting failure (e.g. CSVs
momentarily mid-rsync-write) just logs a warning and keeps showing the last
good image, same "never let rendering take down anything real" convention as
the other live viewers.

Usage:
    uv run python src/ptr/tests/plot_onlinerl_loop_live.py \\
        --dir src/ptr/training/outputs/place_small_residual_20260923v8

    uv run python src/ptr/tests/plot_onlinerl_loop_live.py \\
        --dir src/ptr/training/outputs/place_small_residual_20260923v8 --interval 30
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PLOT_SCRIPT = Path(__file__).resolve().parent / "plot_onlinerl_loop.py"

BLACK_BGR = (0, 0, 0)
WHITE_BGR = (255, 255, 255)
BG_BGR = (30, 30, 30)
_FALLBACK_SIZE = (1650, 1575)   # (width, height) -- matches plot()/plot_learner()'s
                                # own figsize=(11, 10.5) at dpi=150, used only when
                                # NEITHER png exists yet (very first cycle).


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True,
                   help="Same --dir as plot_onlinerl_loop.py -- a --checkpoint_path "
                        "directory being kept in sync (e.g. by run_learner.sh).")
    p.add_argument("--interval", type=float, default=60.0,
                   help="Seconds between refreshes (default: 60, matching "
                        "run_learner.sh's own default).")
    return p.parse_args()


def _refresh_plots(run_dir) -> bool:
    """Re-run plot_onlinerl_loop.py --dir <run_dir> as a subprocess. Returns
    True on success; on failure, prints the error and leaves whatever PNGs
    already exist on disk untouched (the caller just keeps showing those)."""
    result = subprocess.run(
        [sys.executable, str(_PLOT_SCRIPT), "--dir", str(run_dir)],
        capture_output=True, text=True, cwd=_REPO_ROOT)
    if result.returncode != 0:
        print(f"[live] plot_onlinerl_loop.py failed this cycle (showing last "
              f"good image):\n{result.stderr.strip()[-2000:]}")
    return result.returncode == 0


def _draw_text(canvas, text, org, scale, colour, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, text, org, font, scale, BLACK_BGR, thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, font, scale, colour, thickness, cv2.LINE_AA)


def _placeholder(size_wh, label):
    w, h = size_wh
    canvas = np.full((h, w, 3), BG_BGR, dtype=np.uint8)
    _draw_text(canvas, f"{label}: no PNG yet", (20, h // 2), 1.0, WHITE_BGR, 2)
    return canvas


def _compose(actor_png, learner_png, run_name, updated_at):
    """Load whichever of the two PNGs exist (cv2.imread, BGR) and hstack them,
    same height -- both come from plot()/plot_learner()'s own IDENTICAL
    figsize=(11, 10.5)/dpi=150, so they're already the same size when both
    exist; a missing one gets a placeholder sized to match whichever DOES
    exist (or _FALLBACK_SIZE if neither does yet)."""
    actor_img = cv2.imread(str(actor_png)) if actor_png.exists() else None
    learner_img = cv2.imread(str(learner_png)) if learner_png.exists() else None

    ref_shape = None
    for img in (actor_img, learner_img):
        if img is not None:
            ref_shape = (img.shape[1], img.shape[0])   # (w, h)
            break
    ref_shape = ref_shape or _FALLBACK_SIZE

    if actor_img is None:
        actor_img = _placeholder(ref_shape, "actor")
    if learner_img is None:
        learner_img = _placeholder(ref_shape, "learner")

    # The two figures may have different heights (plot_onlinerl_loop.py restyle):
    # scale both to the smaller height so hstack works.
    h_common = min(actor_img.shape[0], learner_img.shape[0])
    def _fit(img):
        if img.shape[0] == h_common:
            return img
        w_new = int(round(img.shape[1] * h_common / img.shape[0]))
        return cv2.resize(img, (w_new, h_common), interpolation=cv2.INTER_AREA)
    frame = np.hstack([_fit(actor_img), _fit(learner_img)])
    banner = np.full((36, frame.shape[1], 3), BG_BGR, dtype=np.uint8)
    _draw_text(banner, f"{run_name}  --  updated {updated_at}", (10, 25), 0.6, WHITE_BGR)
    return np.vstack([banner, frame])


def main():
    args = parse_args()
    run_dir = Path(args.dir).resolve()
    actor_png = run_dir / f"{run_dir.name}_actor_combined.png"
    learner_png = run_dir / f"{run_dir.name}_learner_combined.png"

    window = "plot_onlinerl_loop_live"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    print(f"[live] watching {run_dir}")
    print(f"[live] refreshing every {args.interval:.0f}s -- press 'q'/Esc in the "
          f"window, or Ctrl+C here, to stop")

    last_refresh = float("-inf")
    frame = None
    try:
        while True:
            now = time.time()
            if now - last_refresh >= args.interval:
                last_refresh = now
                try:
                    _refresh_plots(run_dir)
                    frame = _compose(actor_png, learner_png, run_dir.name, time.strftime("%H:%M:%S"))
                except Exception as e:   # never let one bad cycle (half-written PNG, ...) kill the viewer
                    print(f"[live] refresh failed this cycle, keeping last frame: {e!r}")

            if frame is not None:
                cv2.imshow(window, frame)
            # Paces this loop AND pumps the window's event loop -- same idiom
            # as pose_action_viewer_while_learning.py/reward_viewer_while_
            # learning.py -- called every iteration regardless of whether a
            # refresh happened this tick, so the window stays responsive to
            # being closed even mid-interval.
            key = cv2.waitKey(200) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()
        print("[live] window closed -- stopping.")


if __name__ == "__main__":
    main()
