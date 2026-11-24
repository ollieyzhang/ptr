#!/usr/bin/env python3
"""Replay test of the online reward built from the configs (place_large_cam_config / place_middle_cam_config FUSION_REWARD_DEFAULT) with PlaceFusionSuccessClassifier, on CPU.
Each evaluation episode is streamed as live statuses (timestamp in ns at 5 Hz, the three camera frames, prepared twist and 40 x 6 wrench replacing the status->twist/wrench
conversion, which is existing code). Checks: the hole probabilities equal the offline full-sequence scores of the same model (after the 1 s grace period), the success rule
(min(A, B) >= 0.85 for 5 steps), the dense_mean reward, vision_dim (the policy input of place_large_cam must stay 3 x 512 = 1536) and the time per step.
Usage (repo root, car_assembly env): python <this file>
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
from src.ptr.config import place_large_cam_config as L, place_middle_cam_config as M
from src.ptr.rewards.place.classifier_common import load_twist_wrench_episode
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE
from src.ptr.rewards.place.place_fusion_success_classifier import PlaceFusionSuccessClassifier

SETS = {"large": (L, REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"), "middle": (M, REPO / "data/place_middle_cam/episodes/evaluation_teleop2")}


def main():
    for obj, (cfgmod, root) in SETS.items():
        fc = cfgmod.FUSION_REWARD_DEFAULT
        clf = PlaceFusionSuccessClassifier(run_dir=fc.run_dir, arm="right", device=fc.device, num_threads=fc.num_threads, success_prob_threshold=fc.success_prob_threshold,
                                           success_window=fc.success_window, grace_period_seconds=fc.grace_period_seconds, reward_mode=fc.reward_mode,
                                           policy_vision_run_dir=getattr(fc, "policy_vision_run_dir", None))
        clf.gripper_tip_twist = lambda obs, dt: obs["_twist"]               # status -> twist / wrench conversion is existing code: feed prepared values
        clf.gripper_tip_wrench_buffer = lambda obs: obs["_wrench"]
        print(f"\n{obj}: run_dir {fc.run_dir} | holes {clf.hole_names} | cameras {clf._predictor.cameras} | vision_dim {clf.vision_dim} "
              f"| policy features from {'legacy ResNet18 run' if getattr(fc, 'policy_vision_run_dir', None) else 'the new attended vectors'}")
        for ep in ("episode_000", "episode_001"):
            raw = root / "raw" / f"{ep}.npz"
            z = np.load(raw, allow_pickle=True)
            ft = load_twist_wrench_episode(raw, wrench_transform=lambda w: w, twist_source=TWIST_SOURCE, use_pose=False)["features"].astype(np.float32)
            twist, wrench = ft[:, :6], ft[:, 6:].reshape(len(ft), 40, 6)
            lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
            cams = {c: z[c] for c in ("rgb", "rgb_left_wrist", "rgb_right_wrist")}
            offline = clf._predictor.score_episode(raw)
            T = len(ft); P, R, S, ms = [], [], [], []
            for t in range(T):
                obs = {"timestamp": t * 200_000_000, "_twist": twist[t], "_wrench": wrench[t], **{c: cams[c][t] for c in cams}}
                if t == 0:
                    clf.reset(obs)
                t0 = time.perf_counter()
                p = clf.hole_probabilities(obs); s = clf.is_success(obs); r = clf.reward(obs)
                ms.append((time.perf_counter() - t0) * 1e3); P.append(p.copy()); S.append(s); R.append(r)
            P, R, S, ms = np.array(P), np.array(R), np.array(S), np.array(ms)
            n = 5                                                           # after the 1 s grace period
            both = (P.min(1) >= 0.85)
            first = int(np.argmax(S)) if S.any() else None
            truth = np.where(lab.all(1))[0]
            print(f"  {ep}: {T} steps | max |P_stream - P_offline| after grace: A {np.abs(P[n:, 0] - offline[n:, 0]).max():.4f} B {np.abs(P[n:, 1] - offline[n:, 1]).max():.4f} "
                  f"| P is 0 during the grace period: {bool((P[:n] == 0).all())} | first is_success step {first} (both holes labelled in from step {int(truth[0]) if len(truth) else None}) "
                  f"| mean reward {R.mean():.3f}, reward == mean(A,B): {bool(np.allclose(R[n:], P[n:].mean(1), atol=1e-6))} "
                  f"| time per step median {np.median(ms[5:]):.0f} ms, p95 {np.percentile(ms[5:], 95):.0f}, max {ms[5:].max():.0f}")
            clf.reset({"timestamp": 0})


if __name__ == "__main__":
    main()
