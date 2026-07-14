#!/usr/bin/env python3
"""
MMT_Zebase online RL training loop (robot I/O interfaces).

Adapts the flow-matching deployment code in
``vla_foundry/inference/robotics/mmt/mmt_inference_policy.py`` to an online RL
setting on the mobile manipulator via the ZZK API. This module currently
provides only the three interfaces needed to talk to the robot:

  1. ``__init__``                    — connect to the ZZK API, hold config.
  2. ``extract_obs_from_zzk_status`` — parse one raw status into a structured
     observation (images / cartesian poses / joints / force-torque / gripper).
  3. ``send_action``                 — send one time step of command.

The reward is task-agnostic here: the trainer holds an injected
:class:`src.ptr.rewards.base.SuccessReward` and calls it, so each task supplies
its own reward (e.g. ``PickSuccessClassifier``) without touching this file. The
policy (action generation) and RL algorithm are intentionally left as stubs;
wire them in on top of these interfaces.

ZZK status layout (see mmt_zebase field_layouts / zzk_api_client):
  state[0]  = local_T_chassis            state[2]  = chassis_T_left_arm_tip
  state[4]  = chassis_T_right_arm_tip     state[5]  = chest_T_left_arm_tip
  state[6]  = chest_T_right_arm_tip       state[7]  = chassis_T_left_gripper_tip
  state[8]  = chassis_T_right_gripper_tip state[9]  = chest_T_left_gripper_tip
  state[10] = chest_T_right_gripper_tip
  wrench / wrench_at_gripper_tip / wrench_at_gripper_tip_in_chassis: (2, 6)
      row 0 = left arm [fx fy fz tx ty tz], row 1 = right arm.

Usage:
    python src/ptr/training/mmt_online_rl.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir \
        --robot_hostname localhost --robot_port 8888
"""

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Make ``src.ptr...`` importable when this file is run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.base import SuccessReward

# --- ZZK status layout constants ----------------------------------------------
ZZK_STATE_ROWS = 11
ZZK_STATE_COLS = 6

# Named pose rows in the (11, 6) ZZK state matrix. Each value is [x, y, z, rx, ry, rz].
STATE_POSE_ROWS = {
    "local_T_chassis": 0,
    "chassis_T_left_arm_tip": 2,
    "chassis_T_right_arm_tip": 4,
    "chest_T_left_arm_tip": 5,
    "chest_T_right_arm_tip": 6,
    "chassis_T_left_gripper_tip": 7,
    "chassis_T_right_gripper_tip": 8,
    "chest_T_left_gripper_tip": 9,
    "chest_T_right_gripper_tip": 10,
}

# Wrench arrays are (2, 6): row 0 = left arm, row 1 = right arm.
WRENCH_ARM_ROW = {"left": 0, "right": 1}

# Raw status key -> friendly camera name.
CAMERA_KEYS = {
    "rgb": "head",
    "rgb_left_wrist": "left_wrist",
    "rgb_right_wrist": "right_wrist",
}


class OnlineRLTrainer:
    """Online RL on the mobile manipulator via the ZZK API.

    Holds the ZZK connection and provides observation parsing + single-step
    command sending. The policy and learning updates are layered on top.
    """

    def __init__(
        self,
        zzk_api_client_path: str,
        robot_hostname: str = "localhost",
        robot_port: int = 8888,
        device: str = "cuda",
        image_size: tuple[int, int] | None = None,
        cameras: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
        control_hz: float = 5.0,
        reward_fn: SuccessReward | None = None,
    ):
        """Connect to the robot and store runtime config.

        Args:
            zzk_api_client_path: Directory containing ``zzk_api_client.py`` and
                the ctypes ``.so`` library. Required.
            robot_hostname: Robot host/IP ('localhost', 'zzk0.local', ...).
            robot_port: ZZK API port.
            device: Torch device for the policy ('cuda' or 'cpu').
            image_size: (width, height) to resize RGB to, or ``None`` to pass
                the raw frames through unchanged.
            cameras: Which cameras to include in the observation.
            control_hz: Control loop rate for the velocity command path.
            reward_fn: Task success reward (a :class:`SuccessReward`). The
                trainer stays task-agnostic — swap this per task. If ``None``,
                :meth:`reward` returns 0.0.
        """
        self.robot_hostname = robot_hostname
        self.robot_port = robot_port
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.cameras = tuple(cameras)
        self.control_period = 1.0 / control_hz
        self.reward_fn = reward_fn
        self._missing_cameras_warned: set[str] = set()

        if not zzk_api_client_path:
            raise ValueError("zzk_api_client_path is required.")
        self.zzk_api_client_path = zzk_api_client_path

        # Import zzk_api_client dynamically from the provided directory.
        sys.path.insert(0, self.zzk_api_client_path)
        logging.info("Added zzk_api_client path to sys.path: %s", self.zzk_api_client_path)
        try:
            import zzk_api_client
        except ImportError:
            logging.error(
                "Failed to import zzk_api_client from %s. Make sure the path "
                "contains zzk_api_client.py and its ctypes .so library.",
                self.zzk_api_client_path,
            )
            raise

        self.zzk_client = zzk_api_client.ZzkApiClient(
            robot_hostname, port=robot_port, file_path=self.zzk_api_client_path
        )
        # Re-register the default SIGINT handler; the C extension may reset it,
        # and Python handlers cannot interrupt blocking receive_status() calls.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        logging.info("Connected to ZZK API at %s:%d", robot_hostname, robot_port)

    # -- 1. Observation processing --------------------------------------------
    @staticmethod
    def _parse_state(status: dict) -> np.ndarray | None:
        """Return the (11, 6) pose matrix from a ZZK status, or ``None``."""
        state = status.get("state")
        if state is None or getattr(state, "size", 0) == 0:
            logging.warning("No/empty state in ZZK status")
            return None
        state = np.asarray(state, dtype=np.float32)
        if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
            logging.warning(
                "Unexpected state size: got %s, expected %s",
                state.size, ZZK_STATE_ROWS * ZZK_STATE_COLS,
            )
            return None
        return state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize an RGB frame to ``self.image_size`` (w, h); passthrough if None.

        NOTE: for policy-input parity with training, replace this with the same
        resize/center-crop used by the trained model (e.g. vla_foundry's
        ``resize_and_crop_image``).
        """
        if self.image_size is None:
            return image
        try:
            import cv2
            return cv2.resize(image, self.image_size, interpolation=cv2.INTER_AREA)
        except ImportError:
            logging.warning("cv2 unavailable; returning raw image (no resize).")
            return image

    def _extract_images(self, status: dict) -> dict[str, np.ndarray]:
        """Pull the selected cameras from a ZZK status, resized."""
        images: dict[str, np.ndarray] = {}
        for raw_key, cam_name in CAMERA_KEYS.items():
            if cam_name not in self.cameras:
                continue
            image = status.get(raw_key)
            if image is not None and getattr(image, "size", 0) > 0:
                images[cam_name] = np.asarray(self._resize_image(image))
            else:
                if cam_name not in self._missing_cameras_warned:
                    logging.warning("Camera '%s' missing/empty in status.", cam_name)
                    self._missing_cameras_warned.add(cam_name)
                images[cam_name] = None
        return images

    @staticmethod
    def _extract_wrenches(status: dict) -> dict[str, dict[str, np.ndarray]]:
        """Extract the three (2,6) wrench arrays, split per arm into 6-vectors.

        Returns ``{frame: {"left": (6,), "right": (6,)}}`` for frames
        ``sensor`` / ``gripper_tip`` / ``gripper_tip_in_chassis``. Each 6-vector
        is [fx, fy, fz, tx, ty, tz].
        """
        frame_keys = {
            "sensor": "wrench",
            "gripper_tip": "wrench_at_gripper_tip",
            "gripper_tip_in_chassis": "wrench_at_gripper_tip_in_chassis",
        }
        out: dict[str, dict[str, np.ndarray]] = {}
        for frame, key in frame_keys.items():
            arr = status.get(key)
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=np.float32).reshape(2, 6)
            out[frame] = {
                "left": arr[WRENCH_ARM_ROW["left"]].copy(),
                "right": arr[WRENCH_ARM_ROW["right"]].copy(),
            }
        return out

    def extract_obs_from_zzk_status(self, status: dict) -> dict:
        """Parse one raw ZZK status into a structured observation.

        Returns a dict with:
          - ``images``:     {camera_name: (H, W, 3) uint8 | None}
          - ``cartesian``:  {pose_name: (6,) [x,y,z,rx,ry,rz]} from the state rows
          - ``joints``:     {"sensed_positions"/"sensed_velocities"/"target_*":
                             {part_name: (dof,)}}  (part->array dicts, passthrough)
          - ``gripper``:    {"left": scalar, "right": scalar}
          - ``wrench``:     {frame: {"left": (6,), "right": (6,)}}  force-torque
          - ``timestamp``:  int
        """
        obs: dict = {"timestamp": status.get("timestamp", 0)}

        # Images.
        obs["images"] = self._extract_images(status)

        # Cartesian end-effector / arm poses from the (11,6) state matrix.
        cartesian: dict[str, np.ndarray] = {}
        state = self._parse_state(status)
        if state is not None:
            for name, row in STATE_POSE_ROWS.items():
                cartesian[name] = state[row].copy()
        obs["cartesian"] = cartesian

        # Joint positions / velocities (part_name -> array dicts).
        obs["joints"] = {
            "sensed_positions": status.get("sensed_joint_positions", {}),
            "sensed_velocities": status.get("sensed_joint_velocities", {}),
            "target_positions": status.get("target_joint_positions", {}),
            "target_velocities": status.get("target_joint_velocities", {}),
        }

        # Gripper opening scalars.
        obs["gripper"] = {
            "left": status.get("left_gripper_position"),
            "right": status.get("right_gripper_position"),
        }

        # Force-torque (three reference frames, per arm).
        obs["wrench"] = self._extract_wrenches(status)

        return obs

    def get_observation(self) -> dict:
        """Receive the latest robot status and return a structured observation."""
        return self.extract_obs_from_zzk_status(self.zzk_client.receive_status())

    # -- 2. Command sending (single time step) --------------------------------
    def send_action(
        self,
        action: dict,
        observation_timestamp: int,
        tool_center_point: str = "gripper_tip",
    ) -> None:
        """Send one time step of command to the robot.

        Args:
            action: Named part actions for a single step, e.g.
                ``{"right_arm": [x, y, z, rx, ry, rz], "right_gripper": 0.05}``.
                Arms accept a 6-vector, or a 12-vector to enable compliance
                (last 6 = force/torque targets); grippers accept a scalar.
            observation_timestamp: Timestamp of the observation this action
                responds to (from ``obs["timestamp"]``); the server uses it to
                align commands with observations.
            tool_center_point: "gripper_tip" or "arm_tip".
        """
        # send_command takes a list (action horizon); one step = a 1-element list.
        self.zzk_client.send_command(
            [action], observation_timestamp, tool_center_point=tool_center_point
        )

    # -- RL scaffolding (stubs) -----------------------------------------------
    def reset(self) -> dict:
        """Reset for a new episode and return the first observation.

        TODO: move the arm to a home pose, open the gripper, and re-tare the
        F/T sensor so a force-based reward's |F| baseline starts near zero.
        """
        obs = self.get_observation()
        if self.reward_fn is not None:
            self.reward_fn.reset(obs)
        return obs

    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        """Apply one action, return (obs, reward, done, info).

        TODO: enforce the control rate, detect episode termination.
        """
        obs = self.get_observation()
        self.send_action(action, obs["timestamp"])
        time.sleep(self.control_period)
        next_obs = self.get_observation()
        reward = self.reward(next_obs, action)
        return next_obs, reward, False, {}

    def reward(self, obs: dict, action: dict | None = None) -> float:
        """Task-agnostic reward: delegate to the injected ``SuccessReward``.

        Returns 0.0 when no reward function is configured.
        """
        if self.reward_fn is None:
            return 0.0
        return float(self.reward_fn.reward(obs, action))


def main():
    parser = argparse.ArgumentParser(
        description="MMT online RL — robot I/O interface smoke test.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--zzk_api_client_path", type=str, required=True,
                        help="Directory with zzk_api_client.py and its .so library.")
    parser.add_argument("--robot_hostname", type=str, default="localhost")
    parser.add_argument("--robot_port", type=int, default=8888)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    # Task reward is injected here — the trainer itself stays task-agnostic.
    from src.ptr.rewards.pick_success_classifier_state import PickSuccessClassifier

    trainer = OnlineRLTrainer(
        zzk_api_client_path=args.zzk_api_client_path,
        robot_hostname=args.robot_hostname,
        robot_port=args.robot_port,
        device=args.device,
        reward_fn=PickSuccessClassifier(arm="right"),
    )

    # Smoke test: read one observation and report the reward signal.
    obs = trainer.reset()
    logging.info("cameras: %s", {k: (None if v is None else v.shape) for k, v in obs["images"].items()})
    logging.info("cartesian poses: %s", list(obs["cartesian"].keys()))
    logging.info("gripper: %s", obs["gripper"])
    right_ft = obs["wrench"].get("gripper_tip_in_chassis", {}).get("right")
    logging.info("right arm wrench (chassis): %s", right_ft)
    logging.info("reward=%.3f", trainer.reward(obs))

    # TODO send a time period of dummpy actions to verify the command path, then exit.

    # TODO Online RL loop implementation

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
