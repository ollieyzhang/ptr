#!/usr/bin/env python3
"""Policy process for the Genesis simulator: runs one of our visuomotor policies (mmt_online_il_dp.py / mmt_online_il_reg.py) against the simulator's socket interface.

Started by ``mmt_sim.evaluation.sequence_policy_eval --policy-command`` (or by hand with ``--socket`` of a running ``policy_server``); no VLA Foundry code is involved. Run it with the genesis_gs_sim venv
(CUDA torch). The simulator publishes a status at about 5 Hz with the same arrays as the recorded demos, so the observation is built exactly like the training cache:

    status["rgb_left_wrist"], ["rgb_right_wrist"]  full frames -> the crops stored in the checkpoint (``crop_for_policy``)
    status["state"] (11 x 6): row 8 = right gripper tip in the chassis frame (xyz, rpy);  status["right_gripper_position"] = measured gripper
    state fed to the policy = tip pose in the insertion frame (checkpoint ``goal_xyz`` / ``goal_R``) as xyz + rot6d, + measured gripper

Every ``--exec_steps`` statuses (default 8, the executed part of the 16-step chunk) it predicts a chunk and sends the first ``--exec_steps`` steps as a timed trajectory anchored at the latest
observation (step k at ``(k + 1) * --dt`` s): absolute chassis-frame tip targets ``T_tip(t) @ T_rel[k]`` as xyz + rpy plus the commanded gripper. While the simulator reports the policy as paused
(episode warm-up) the observation history is refreshed and nothing is sent.
"""
from __future__ import annotations

import argparse
import collections
import signal
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (_REPO_ROOT, _REPO_ROOT / "libs/genesis_gs_sim"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mmt_sim.evaluation.remote_client import RemoteZzkClient  # noqa: E402  (pure stdlib)
from src.ptr.training.mmt_online_il import inv_T, pose10, pose10_to_T, tip_to_T  # noqa: E402
from src.ptr.training.mmt_online_il_policy import VisuomotorPolicy, crop_for_policy  # noqa: E402

RIGHT_TIP_ROW = 8                       # status["state"] row of the right gripper tip in the chassis frame
CHASSIS_REFERENCE_FRAME = 0


def observation_from_status(status: dict, policy: VisuomotorPolicy, goal_inv: np.ndarray, ft_status_key: str | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """-> (cropped images {cam: (3, H, W)}, raw policy state (10, or 16 with force/torque), chassis_T_tip (4, 4))."""
    state = np.asarray(status["state"], np.float64).reshape(11, 6)
    gripper = float(status["right_gripper_position"])
    tip = np.concatenate([[gripper], state[RIGHT_TIP_ROW]])               # [gripper, x, y, z, roll, pitch, yaw] like the recorded chassis_T_gripper_tip_pose row
    T = tip_to_T(tip)
    images = {c: crop_for_policy(np.asarray(status[c]), policy.crops[c]) for c in policy.cams}
    low = pose10(goal_inv @ T, gripper).astype(np.float32)
    if ft_status_key:                                                    # policies trained with --use_ft: same wrench the cache was built from (status carries the wrench arrays as flat 12)
        low = np.concatenate([low, np.asarray(status[ft_status_key], np.float32).reshape(2, 6)[1]])
    return images, low, T


def trajectory_from_chunk(raw_chunk: np.ndarray, chassis_T_tip: np.ndarray, n_steps: int, dt_s: float) -> tuple[list[dict], list[float]]:
    actions, times = [], []
    for k in range(n_steps):
        T = chassis_T_tip @ pose10_to_T(raw_chunk[k])
        rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
        actions.append({"right_arm": {"pose": [float(v) for v in (*T[:3, 3], *rpy)], "reference_frame": CHASSIS_REFERENCE_FRAME}, "right_gripper": float(raw_chunk[k, 9])})
        times.append((k + 1) * dt_s)
    return actions, times


class SegmentVideo:
    """Optional evaluation video: one mp4 per episode (a new file starts each time the simulator un-pauses the policy), head camera + both wrist cameras."""

    def __init__(self, directory: str | None, fps: float):
        self.dir, self.fps, self.writer, self.count = (Path(directory) if directory else None), fps, None, 0
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def start(self) -> None:
        self.close()
        self.count += 1

    def add(self, status: dict) -> None:
        if not self.dir or not self.count:
            return
        import cv2
        head = cv2.resize(np.asarray(status["rgb"]), (640, 512))
        left = cv2.resize(np.asarray(status["rgb_left_wrist"]), (320, 256))
        right = cv2.resize(np.asarray(status["rgb_right_wrist"]), (320, 256))
        frame = np.concatenate([head, np.concatenate([left, right], axis=0)], axis=1)
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.dir / f"episode_{self.count - 1:02d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (frame.shape[1], frame.shape[0]))
        self.writer.write(np.ascontiguousarray(frame[:, :, ::-1]))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release(); self.writer = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--ckpt", required=True, help="best.pt / last.pt of a diffusion run, or best.pt of a regression run")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ddim_steps", type=int, default=16)
    ap.add_argument("--exec_steps", type=int, default=8)
    ap.add_argument("--dt", type=float, default=0.2, help="seconds between chunk steps (the demos are 5 Hz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video_dir", help="write one mp4 per episode (head + wrist cameras) here")
    args = ap.parse_args()

    policy = VisuomotorPolicy(args.ckpt, args.device, args.ddim_steps, args.seed)
    if policy.cfg["kind"] != "tzkmc":
        raise SystemExit("this client is for the TZKMC place policies")
    goal = np.eye(4); goal[:3, :3], goal[:3, 3] = np.array(policy.cfg["goal_R"]), np.array(policy.cfg["goal_xyz"])
    goal_inv = inv_T(goal)
    ft_status_key = policy.cfg.get("ft_key") if policy.cfg.get("use_ft") else None
    if policy.cfg.get("use_ft") and ft_status_key is None:
        raise SystemExit("this checkpoint uses force/torque but its cache recorded no ft_key")
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True)); signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    client = RemoteZzkClient(args.socket, should_stop=lambda: stop["flag"])
    history: collections.deque = collections.deque(maxlen=policy.obs_steps)
    video, was_paused = SegmentVideo(args.video_dir, fps=5.0), True
    since_plan, plans, last_log = args.exec_steps, 0, time.time()      # plan on the first unpaused status
    with client:
        client.mark_policy_ready()
        print(f"sim_client: ready, checkpoint {args.ckpt}, cameras {policy.cams}", flush=True)
        while not stop["flag"]:
            try:
                status = client.receive_status()
            except Exception as exc:  # the simulator closed the socket
                print(f"sim_client: stopping ({exc})", flush=True)
                break
            images, state, T = observation_from_status(status, policy, goal_inv, ft_status_key)
            if not history:
                history.extend([(images, state)] * policy.obs_steps)
            else:
                history.append((images, state))
            paused = bool(status.get("policy_execution_paused", False))
            if was_paused and not paused:
                video.start()
            if not paused:
                video.add(status)
            was_paused = paused
            if paused:
                since_plan = args.exec_steps                           # replan from the refreshed history as soon as the pause ends
                continue
            since_plan += 1
            if since_plan < args.exec_steps:
                continue
            since_plan = 0
            hist_images = {c: np.stack([h[0][c] for h in history]) for c in policy.cams}
            chunk = policy.chunk(hist_images, np.stack([h[1] for h in history]))
            actions, times = trajectory_from_chunk(chunk, T, args.exec_steps, args.dt)
            client.send_timed_position_trajectory_command(actions, times, int(status["timestamp"]), tool_center_point="gripper_tip")
            plans += 1
            if time.time() - last_log > 10:
                last_log = time.time(); print(f"sim_client: {plans} plans sent", flush=True)
    video.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
