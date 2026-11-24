#!/usr/bin/env python3
"""
Live reward viewer for ONLINE RL TRAINING, running in its OWN process.

Companion to ``1test_success_reward.py`` (manual-teleop reward debugging --
still the right tool for that, see its own docstring): THIS script instead
watches the reward tests/4test_onlinerl_loop.py or training/mmt_online_rl.py's
actor is ACTUALLY stepping and receiving, live, while training runs. It has
NO robot/ZZK connection of its own and NEVER recomputes the reward -- it only
draws whatever ``MmtOnlineRlEnv`` already computed and published this tick
(see envs/mmt_online_rl_env.py::_maybe_publish_render_frame and
rewards/reward_ipc.py's RewardVizPublisher/RewardVizSubscriber). That is what
keeps the training process's 5 Hz control loop unaffected by rendering/GUI
display, no matter how slow, absent, or crashed this viewer is.

Enable publishing on the training side with
``MmtEnvConfig(render_reward=True)`` (a task's __init__ needs to plumb this
through, e.g. a --visualize_reward CLI flag, or just hardcode it while
debugging). This viewer can be started before, during, or after the training
process -- it blocks/retries the connection either way (see
RewardVizSubscriber.recv()).

For pick, and for place in "dense" reward_mode (see
config/place_<size>_config.py::PlaceRewardConfig.reward_mode), the published
"reward" IS the success probability (SuccessReward's default
reward()==success_probability -- see rewards/base.py) -- the "P=" text/bar
reads exactly as a probability. Place's "sparse" reward_mode instead
publishes 1.0/0.0 (see PlaceSuccessClassifier.reward()), so the same field
there is a sparse indicator, not a probability -- the bar/tick still render
(clipped to [0,1] either way), just with a degenerate 0-or-1 fill. For reach
(GoalRegionReward overrides reward() with a distance-shaped value not
necessarily in [0,1]), the same display is only a rough visual, not a literal
probability.

The probability BAR's own green/red split and tick mark come from
``--task``'s own success_prob_threshold (src/ptr/config/{pick,place_<size>}_config.py),
NOT a fixed 0.5, and the force/torque BARS' full-scale values come from the same
config's force_max/torque_max -- matching 1test_success_reward.py's own --task
convention. These are the pieces of task config this otherwise task-agnostic
viewer reads directly rather than publishing them over the wire, since they are
fixed tuning constants of the task, not values that change tick to tick.
--force_max/--torque_max remain as optional overrides of the config values. Same
edit-config-then-restart convention as the rest of place_<size>_config.py/
pick_config.py applies here too: if you edit any of these AFTER training is
already running, restart this viewer (not just re-attach) so it re-imports the new
values -- otherwise it'll show the OLD ones the already-running training process
no longer actually uses.

Usage:
    uv run python src/ptr/tests/reward_viewer_while_learning.py --task place_large
    uv run python src/ptr/tests/reward_viewer_while_learning.py --task place_middle_cam
    uv run python src/ptr/tests/reward_viewer_while_learning.py --task place_large \
        --address /tmp/my_run.sock --record outputs/live_training.mp4
    # --force_max / --torque_max override the task config's bar scales, if ever needed.
"""
import argparse
import types
import signal
import sys
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config import (
    pick_config, place_large_cam_config, place_large_config, place_middle_cam_config, place_middle_config,
    place_small_config)
from src.ptr.rewards.reward_ipc import DEFAULT_ADDRESS, RewardVizSubscriber
from src.ptr.rewards.reward_render import render_frame, render_fusion_dashboard
from src.ptr.tests._common import info, ok


DASHBOARD_WINDOW_S = 30.0   # seconds of history in the fusion dashboard's plots
CAMERA_TITLES = {"rgb": "head", "rgb_left_wrist": "left wrist", "rgb_right_wrist": "right wrist"}

# Reward-tuning config per task (success_prob_threshold is read from it).
TASK_CONFIGS = {
    "pick": pick_config,
    "place_small": place_small_config,
    "place_middle": place_middle_config,
    "place_large": place_large_config,
    # The live reward is the fusion model (threshold 0.85 on min over holes), not the F/T-only DEFAULT.
    "place_large_cam": types.SimpleNamespace(DEFAULT=place_large_cam_config.FUSION_REWARD_DEFAULT),
    # place_middle_cam: the same fusion rule (threshold 0.85 on min over holes) with whichever per-hole model
    # FusionRewardConfig.run_dir names (the F/T-only model since 2026-11-18, or the vision + F/T one).
    "place_middle_cam": types.SimpleNamespace(DEFAULT=place_middle_cam_config.FUSION_REWARD_DEFAULT),
}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="place_small", choices=sorted(TASK_CONFIGS),
                   help="Which task's config to read the success_prob_threshold (probability "
                        "bar's green/red split) and force_max/torque_max (force/torque bar "
                        "scales) from (see "
                        "src/ptr/config/{pick,place_small,place_middle,place_large}_config.py) "
                        "-- must match whichever task is actually training and publishing.")
    p.add_argument("--address", default=DEFAULT_ADDRESS,
                   help="Unix socket the training process's RewardVizPublisher is "
                        "listening on -- must match the running task's "
                        "MmtEnvConfig.render_viz_address (default matches the "
                        "shared DEFAULT_ADDRESS both sides fall back to).")
    p.add_argument("--force_max", type=float, default=None,
                   help="|F| (N) that fills the force bar. Default: --task's config "
                        "force_max (same value 1test_success_reward.py uses); pass a "
                        "number only to override it.")
    p.add_argument("--torque_max", type=float, default=None,
                   help="|T| (N*m) that fills the torque bar. Default: --task's config "
                        "torque_max; pass a number only to override it.")
    p.add_argument("--record", default=None,
                   help="Path to also save an MP4 (default: off -- on-screen only).")
    p.add_argument("--fourcc", default="mp4v", help="VideoWriter FourCC codec.")
    return p.parse_args()


def resolve_display_params(args):
    """(threshold, force_max, torque_max) for this viewer: all read from --task's
    config DEFAULT (the single source of truth the task's env/reward also use),
    except that an explicit --force_max/--torque_max overrides the config value."""
    cfg = TASK_CONFIGS[args.task].DEFAULT
    force_max = cfg.force_max if args.force_max is None else args.force_max
    torque_max = cfg.torque_max if args.torque_max is None else args.torque_max
    return cfg.success_prob_threshold, force_max, torque_max


def main():
    args = parse_args()
    threshold, force_max, torque_max = resolve_display_params(args)
    info(f"task={args.task}: success_prob_threshold={threshold}, force bar={force_max} N, "
         f"torque bar={torque_max} N*m "
         f"({'config' if args.force_max is None and args.torque_max is None else 'config + CLI override'})")
    info(f"Connecting to reward viz publisher at {args.address} ...")
    info("(blocks/retries until the training process's "
         "MmtOnlineRlEnv(render_reward=True) is up -- start this viewer anytime.)")
    sub = RewardVizSubscriber(args.address)

    # sub.recv() blocks for however long the training process takes between
    # published ticks -- during a robot reset that can be many seconds (see
    # cfg.online_rl_reset_wait_seconds), since nothing gets published while
    # _compute_terminated() isn't running. Doing that blocking wait on a
    # background thread (same split RewardVizPublisher itself uses) keeps the
    # MAIN thread's cv2.waitKey/imshow loop pumping at a steady cadence the
    # whole time, so the window stays responsive (and the quit key still
    # works) instead of appearing frozen for the length of every reset.
    stats_lock = threading.Lock()
    latest = {"payload": None, "n_received": 0}

    def _receiver():
        while True:
            payload = sub.recv()
            with stats_lock:
                latest["payload"] = payload
                latest["n_received"] += 1

    threading.Thread(target=_receiver, daemon=True).start()

    window = "reward_viewer_while_learning"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    # Fusion payloads (place_large_cam, place_middle_cam): history for the dashboard's rolling plots.
    hist_t, hist_probs, hist_success = (deque(maxlen=int(DASHBOARD_WINDOW_S * 5)) for _ in range(3))
    writer = None
    n_drawn = 0
    last_timestamp = None

    try:
        while True:
            with stats_lock:
                payload = latest["payload"]

            # Only draw/record each unique published tick once, even though this
            # loop polls every ~30ms regardless of whether a new one has arrived
            # yet (that polling is what keeps the window responsive during a
            # long gap -- see the comment above).
            if payload is not None and payload.get("timestamp") != last_timestamp:
                last_timestamp = payload.get("timestamp")
                rgb = payload.get("rgb")
                fusion = payload.get("fusion")
                if fusion is not None:
                    held = bool(payload.get("terminated", False))
                    probs = np.asarray(fusion["hole_probs"], np.float64)
                    hist_t.append(float(last_timestamp) * 1e-9)
                    hist_probs.append(probs)
                    hist_success.append(held)
                    frame = render_fusion_dashboard(
                        [(CAMERA_TITLES.get(c, c), img, roi) for c, img, roi in fusion["cams"]],
                        hist_t, hist_probs, hist_success, fusion["hole_names"], threshold,
                        window_s=DASHBOARD_WINDOW_S,
                        header=("SUCCESS HELD" if held else "success not held") + "   " + "   ".join(
                            f"{n}={p:.2f}" for n, p in zip(fusion["hole_names"], probs)),
                        footer=f"min {probs.min():.2f}  reward {float(payload.get('reward', 0.0)):.2f}  "
                               f"(success: min >= {threshold:.2f} for {fusion['success_window']} steps)")
                    n_drawn += 1
                    cv2.imshow(window, frame)
                    if args.record is not None and writer is None:
                        out_path = Path(args.record)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*args.fourcc),
                                                 5.0, (w, h))
                        info(f"[record] -> {out_path}")
                    if writer is not None:
                        writer.write(frame)
                elif rgb is not None and getattr(rgb, "size", 0) > 0:
                    frame = render_frame(
                        np.asarray(rgb), float(payload.get("reward", 0.0)),
                        bool(payload.get("terminated", False)), payload.get("wrench6"),
                        payload.get("wrench_frame", "chassis"), force_max, torque_max,
                        threshold=threshold)
                    n_drawn += 1
                    cv2.imshow(window, frame)

                    if args.record is not None and writer is None:
                        out_path = Path(args.record)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*args.fourcc)
                        writer = cv2.VideoWriter(str(out_path), fourcc, 5.0, (w, h))
                        info(f"[record] -> {out_path}")
                    if writer is not None:
                        writer.write(frame)

            # Paces this loop AND pumps the window's event loop -- called every
            # iteration regardless of whether a new frame arrived.
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        if writer is not None:
            writer.release()
            ok(f"recorded -> {args.record}")
        cv2.destroyAllWindows()
        sub.close()
        with stats_lock:
            n_received = latest["n_received"]
        ok(f"viewer stopped -- received {n_received} payloads, drew {n_drawn} frames")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
