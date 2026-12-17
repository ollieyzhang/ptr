#!/usr/bin/env python3
"""Inference video of the ONLINE reward (PlaceFusionSuccessClassifier built from the task config's FUSION_REWARD_DEFAULT:
frozen vision-only attention + F/T, per hole) replayed over a RAW episode. Same picture as the live window of
tests/1test_success_reward.py: the three cameras on top (crop boxes drawn), the per-hole probabilities with the success
threshold below, then the success status. Each frame is rendered by reward_render.render_fusion_dashboard, so it looks like the live one.

The raw episode (full length) is streamed as live statuses at 5 Hz: timestamp in ns, the three camera frames, and the prepared twist and
40 x 6 wrench (same recipe as exps/.../vision_color_cue/test_fusion_classifier_resnet.py). The grace period (first 1 s) shows P = 0, as online.

Usage (repo root, car_assembly env):
  python src/ptr/rewards/place/fusion_inference_video.py --root data/<set>/episodes/<date> \
      --episode episode_000:middle episode_001:large --out-dir <dir> [--window-s 30]
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.ptr.config import place_large_cam_config as L, place_middle_cam_config as M  # noqa: E402
from src.ptr.envs.mmt_online_rl_env import CAMERA_KEYS  # noqa: E402
from src.ptr.rewards.place.classifier_common import load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE  # noqa: E402
from src.ptr.rewards.place.place_fusion_success_classifier import PlaceFusionSuccessClassifier  # noqa: E402
from src.ptr.rewards.reward_render import render_fusion_dashboard  # noqa: E402

CONFIGS = {"large": L, "middle": M}
RATE_HZ = 5.0
CAM_ORDER = ("rgb_left_wrist", "rgb", "rgb_right_wrist")


def build_classifier(obj: str) -> tuple[PlaceFusionSuccessClassifier, object]:
    fc = CONFIGS[obj].FUSION_REWARD_DEFAULT
    clf = PlaceFusionSuccessClassifier(
        run_dir=fc.run_dir, arm="right", device=fc.device, num_threads=fc.num_threads,
        success_prob_threshold=fc.success_prob_threshold, success_window=fc.success_window,
        grace_period_seconds=fc.grace_period_seconds, reward_mode=fc.reward_mode,
        policy_vision_run_dir=getattr(fc, "policy_vision_run_dir", None))
    # The status -> twist / wrench conversion is existing live code: feed the prepared values instead.
    clf.gripper_tip_twist = lambda obs, dt: obs["_twist"]
    clf.gripper_tip_wrench_buffer = lambda obs: obs["_wrench"]
    return clf, fc


def render_episode(raw: Path, obj: str, out: Path, window_s: float, fourcc: str = "mp4v") -> None:
    clf, fc = build_classifier(obj)
    view = clf._predictor
    ft = load_twist_wrench_episode(raw, wrench_transform=lambda w: w, twist_source=TWIST_SOURCE,
                                   use_pose=False)["features"].astype(np.float32)
    twist, wrench = ft[:, :6], ft[:, 6:].reshape(len(ft), 40, 6)
    z = np.load(raw, allow_pickle=True)
    cams = {c: z[c] for c in view.cameras}
    order = [c for c in CAM_ORDER if c in view.cameras] + [c for c in view.cameras if c not in CAM_ORDER]
    T = len(ft)
    history_len = int(window_s * RATE_HZ)
    hist_t, hist_p, hist_s = (deque(maxlen=history_len) for _ in range(3))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    t_start = time.time()
    for t in range(T):
        obs = {"timestamp": int(t * 1e9 / RATE_HZ), "_twist": twist[t], "_wrench": wrench[t],
               **{c: cams[c][t] for c in cams}}
        if t == 0:
            clf.reset(obs)
        holes = np.asarray(clf.hole_probabilities(obs), np.float64)
        decided = bool(clf.is_success(obs))
        prob, mean = float(holes.min()), float(clf.reward(obs))
        hist_t.append(t / RATE_HZ); hist_p.append(holes); hist_s.append(decided)
        header = ("SUCCESS HELD" if decided else "success not held") + "   " + "   ".join(
            f"{n}={p:.2f}" for n, p in zip(clf.hole_names, holes)) + f"   [{obj}  step {t + 1}/{T}]"
        footer = (f"min {prob:.2f}  mean {mean:.2f}  (success: min >= {fc.success_prob_threshold:.2f} for "
                  f"{clf.success_window} steps)   {raw.stem}")
        dash = render_fusion_dashboard(
            [(CAMERA_KEYS[c], obs.get(c), view.rois.get(c)) for c in order],
            hist_t, hist_p, hist_s, list(clf.hole_names), fc.success_prob_threshold,
            window_s=window_s, header=header, footer=footer)
        if writer is None:
            h, w = dash.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), RATE_HZ, (w, h))
        writer.write(dash)
        if (t + 1) % 50 == 0:
            print(f"  {raw.stem}: {t + 1}/{T} steps ({time.time() - t_start:.0f} s)", flush=True)
    writer.release()
    print(f"  saved {out}  ({T} steps, success held at {int(np.sum(hist_s))} of the last {len(hist_s)} steps)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with raw/episode_NNN.npz (stage-4 output)")
    ap.add_argument("--episode", nargs="+", required=True, help="episode_NNN:large|middle (which task's reward to run)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window-s", type=float, default=30.0, help="seconds of history in the probability plot")
    args = ap.parse_args()
    for spec in args.episode:
        name, obj = spec.split(":")
        print(f"{name} -> {obj} reward", flush=True)
        render_episode(Path(args.root) / "raw" / f"{name}.npz", obj,
                       Path(args.out_dir) / f"{name}_inference.mp4", args.window_s)


if __name__ == "__main__":
    main()
