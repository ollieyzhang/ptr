#!/usr/bin/env python3
"""
MmtOnlineRlEnv — a gymnasium.Env over the MMT_Zebase mobile manipulator (ZZK API),
built to satisfy hil-serl's environment contract for online RL (RLPD/SAC).

This module is intentionally SELF-CONTAINED and does NOT import from
``vla_foundry_internal``. Where it reuses logic from the flow-matching deployment
code (``vla_foundry/inference/robotics/mmt/mmt_inference_policy.py``), that logic
is re-implemented inline and the source function is named in a comment so the
lineage is traceable. The ZZK I/O + observation parsing are adapted from the
project's own ``src/ptr/training/mmt_online_rl.py`` (``OnlineRLTrainer``), which
this env supersedes once validated.

hil-serl environment contract (what the actor loop in examples/train_rlpd.py uses)
----------------------------------------------------------------------------------
  * ``observation_space`` : gym.spaces.Dict — state-only:
        {"state": Box((obs_horizon, D), float32)}   (+ image keys if enabled)
  * ``action_space``      : Box((A,), float32) in [-1, 1] (SAC tanh output).
  * ``reset()``           -> (obs, info)                    [gymnasium 2-tuple]
  * ``step(a)``           -> (obs, reward, terminated, truncated, info)   [5-tuple]
  * teleop intervention is arbitrated SERVER-SIDE (SpaceMouse <-> ZZK API server); the
        env surfaces it: when ``status["policy_interrupted"]`` is set it recovers the
        human's action (the task's ``normalize_action`` applied to the status's
        ``executed_parts_reference_motions`` teleop-sourced samples) and emits
        ``info["intervene_action"]`` so the actor routes the transition to the demo
        buffer.
  * optional ``info["grasp_penalty"]``     -> only for a learned gripper (hybrid agent).

State representation (per-task, composable via MmtEnvConfig)
-----------------------------------------------------------
The flat state is concatenated in a FIXED order from the enabled components:
    [ EE pose | EE twist | gripper | F/T ]
Each component is toggled per task in MmtEnvConfig:
  * picking:  pose + gripper + F/T("mean")   (twist OFF) — object at a fixed pose;
              gripper FIXED (contact/magnetic grasp, not actuated).
  * assembly: pose + twist + F/T("window")                — twist REQUIRED.
EE **twist is never in the ZZK status** — it is computed here by finite-difference
of the gripper-tip pose (see ``_finite_diff_twist``). F/T is "last" (latest
sample), "mean" (average over the 40-step buffer), or "window" (full 40x6 series),
from ``*_arm_wrench_buffer``.
The gripper is fixed / scripted / learned via ``cfg.gripper_control``. The policy
action is a normalized arm **delta_pose** (+ a gripper dim only when learned).

TODO legend (each TODO says what to change and which subsystem it aligns with):
  TODO[gym-env]  — needed to fully satisfy the hil-serl / gymnasium contract.
  TODO[mmt-zebase] — robot-side semantics (ZZK status keys, command frames, homing).
  TODO[rl-agent] — alignment with the hil-serl SAC agent / normalization / reward.

Open TODOs (see inline for details):
  1. [mmt-zebase] F/T "window" mode needs ``*_arm_wrench_buffer`` exposed in
     receive_status() AND transformed to ``ft_frame`` (gravity-aligned). Until then
     "window" falls back to tiling the latest sample; "mean" mode (picking) works
     today off the single-sample ``wrench_at_gripper_tip_in_chassis``. EE twist is
     NOT in the status — computed via finite-diff in ``_finite_diff_twist``
     (proper SO(3) diff is a TODO there).
  2. [rl-agent] State normalization: F/T (N) and pose (m) differ by orders of
     magnitude. Plug in fixed stats (mean/std or min/max) into ``_normalize_state``
     for parity with the offline data; today it is identity.
  3. [rl-agent] Action denormalization parity: ``_denormalize_action`` currently
     does linear [-1,1] -> metric scaling. Align the scale with the training
     normalizer so train/deploy match (mirrors mmt_inference_policy.generate_actions
     denormalize + MmtActionMapper.build_position_command).
  4. Command path: cfg.command_mode selects _send_command (reference twist -> zzk
     send_command) or _send_position_command (reference pose -> zzk send_position_command,
     as fast as possible). Picking uses "velocity". Compliance DOES apply on the position
     path too, but via a DIFFERENT mechanism than velocity's 12-element F/T padding -- see
     _wrap_position_for_compliance (dict + "compliance" key; zzk_api_client.py's
     send_position_command requires a bare-list pose to be exactly 6 elements).
  5. TODO[mmt-zebase] ``reset()``: re-tare the F/T. Homing the base+arm (via
     :meth:`reset_base_arm`), the gripper, settling, and capturing the reward
     baseline are done; re-taring is not (see the note right after
     :meth:`_reset_robot`'s call in :meth:`reset`).
  6. TODO[gym-env] Termination/safety: ``_compute_terminated`` (task success via the
     reward classifier), ``_is_safe`` (workspace + force limits).
  7. Interventions (server-side): the env emits info["intervene_action"] when
     status["policy_interrupted"], recovering the human action via the task's
     ``normalize_action(env, status)`` (inverse of denormalize_action), which reads
     the teleop-sourced samples in status["executed_parts_reference_motions"]
     (see pick_config.normalize_action).
  8. TODO[rl-agent] Learned gripper: if the action includes a gripper dim, emit
     ``info["grasp_penalty"]`` and switch the training factory to the hybrid agent.
  9. TODO[gym-env] obs_horizon > 1 stacking (today horizon is 1; hil-serl's
     ChunkingWrapper handles this if you prefer to keep the env single-frame).
"""
from __future__ import annotations

import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import gymnasium as gym
    from gymnasium.spaces import Box, Dict as DictSpace
except ImportError as e:  # keep the import error explicit for setup debugging
    raise ImportError("MmtOnlineRlEnv requires gymnasium. `uv add gymnasium`.") from e

# Make ``src.ptr...`` importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.base import SuccessReward

# --- ZZK status layout constants (from OnlineRLTrainer / mmt_zebase field_layouts) ---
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
WRENCH_ARM_ROW = {"left": 0, "right": 1}
CAMERA_KEYS = {"rgb": "head", "rgb_left_wrist": "left_wrist", "rgb_right_wrist": "right_wrist"}


@dataclass
class MmtEnvConfig:
    """Static description of the observation/action layout — lets the env build
    its spaces WITHOUT a live robot (needed for the learner's fake_env and for
    agent/buffer construction). Dims here define D and A.

    TODO[rl-agent]: in the real setup these dims + normalization stats should be
    derived from / kept consistent with the offline dataset (the same fields the
    IL policy trained on). Keep this dataclass as the single source of truth.
    """
    # --- state ---
    # Flat proprio dim D. MUST equal the length returned by the task's
    # assemble_state(env, structured). The env builds observation_space from this
    # (needed for fake_env / agent / buffer construction, without a robot).
    state_dim: int = 13
    # Per-feature dims used by the env's *_feature helpers, which the task's
    # assemble_state composes. (They no longer auto-sum into state_dim.)
    pose_dim: int = 6                    # [x,y,z,rx,ry,rz]
    twist_dim: int = 6                   # [vx,vy,vz,wx,wy,wz]
    gripper_dim: int = 1                 # gripper opening scalar(s)
    ft_steps: int = 40                   # F/T window length (ft_feature mode="window")
    ft_dim: int = 6                      # [fx,fy,fz,tx,ty,tz]
    obs_horizon: int = 1                 # leading chunk dim (hil-serl uses 1)
    # Physical per-dim state bounds (each len == state_dim, or None). When set, the
    # env clips the assembled state to [state_low, state_high] and builds a bounded
    # observation_space from them (e.g. picking: relative EE position in [-0.5, 0.5]).
    state_low: tuple[float, ...] | None = None
    state_high: tuple[float, ...] | None = None

    # --- gripper control (user-selectable per task) ---------------------------
    gripper_control: str = "fixed"       # "fixed" | "scripted" | "learned"
    gripper_action_dim: int = 1          # action dims added ONLY when gripper_control="learned"

    # --- action (per-task; the denormalization + command build live in the task's
    #     denormalize_action(env, action), injected as the env's action_fn) --------
    arm_action_dim: int = 6              # arm action dims the policy outputs (3=translation, 6=full twist)
    command_mode: str = "velocity"       # "velocity" -> send_command (TCP twist);
                                         # "position" -> send_position_command (pose, moves
                                         #   there as fast as possible then holds -- see
                                         #   docs/rl_env.md's compliance-gains section for why
                                         #   that can feel non-smooth/stiff)
    # Velocity mode has NO absolute orientation setpoint, so a zero angular velocity lets
    # the tool orientation DRIFT. For a translation-only policy (arm_action_dim<=3), hold
    # orientation at the reset value with a proportional angular-velocity correction.
    hold_ee_orientation: bool = True     # regulate EE orientation to reset value (velocity mode)
    orientation_hold_gain: float = 2.0   # P gain (1/s) for the orientation-hold angular velocity
    max_orientation_hold_rate: float = 0.5  # cap on the hold angular velocity (rad/s)
    # --- robot / episode ---
    arm: str = "right"                       # "left" | "right"
    tcp: str = "gripper_tip"                 # "gripper_tip" | "arm_tip"
    control_hz: float = 5.0
    max_traj_length: int = 100               # truncation horizon
    cameras: tuple[str, ...] = ()            # () = state-only; add for the pixel path
    image_size: tuple[int, int] | None = None
    image_keys: tuple[str, ...] = ()         # hil-serl obs image keys (pixel path)

    # --- safety (used by _is_safe) ---
    # TODO[mmt-zebase]: fill with real workspace limits + max contact force.
    workspace_lo: tuple[float, float, float] | None = (-0.5, -0.5, -0.5)   # (x,y,z) min in chassis frame
    workspace_hi: tuple[float, float, float] | None = (0.5, 0.5, 0.5)      # (x,y,z) max
    # If set, reset() recomputes workspace_lo/hi as (current gripper-tip xyz ± this)
    # in the chassis frame — a box centered on the EE at episode start. Overrides the
    # static lo/hi above once the first observation of the episode is read.
    workspace_half_extent: tuple[float, float, float] | None = None
    max_force_n: float | None = 50.0                          # |F| trip threshold

    # --- reset (used by reset()) ---
    reset_motion_timeout: float = 15.0       # max seconds to wait for a planned/navigation move
                                             # to finish (move_to_posture / move_by_offset /
                                             # move_mobile_base).

    # --- automated base+arm homing via PtrTaskOnlineRl, see reset_base_arm() ---
    reset_posture_name: str = "ptr_top_down"        # named posture (postures.json) for arms/lift
    reset_base_pose_named_frame: str = "pick_init"  # named frame (site map annotations) for the base
    reset_velocity_fraction: float = 0.5
    reset_acceleration_fraction: float = 0.5
    online_rl_reset_wait_seconds: float = 5.0      # fixed wait after sending the reset command --
                                                     # there is no live completion signal today (see
                                                     # reset_base_arm's docstring TODO[mmt-zebase]).
    arm_gripper_on_reset: bool = False       # at reset, RELEASE then re-energize the gripper (magnet)
                                             # so the episode starts empty + armed (picking=True).
                                             # Scripted, NOT a policy action.
    gripper_engage_position: float = 0.0     # gripper joint value that engages (magnetic: ON ~= 0).
    gripper_release_position: float = 1.571  # gripper joint value that releases (magnetic: OFF ~= pi/2).
    gripper_command_velocity: float = 5.0    # rad/s -- matches teleop's full-speed gripper velocity
                                             # (teleop.json part_spacemouse_command_maps gripper entries'
                                             # max_rotation_velocity.x); ZZK's gripper_command field is a
                                             # VELOCITY, not a position (see _set_gripper), so this is
                                             # sent SUSTAINED, not once.
    gripper_move_seconds: float = 3.0        # how long to send gripper_command_velocity in _set_gripper
                                             # -- long enough to actually reach the joint limit (the
                                             # server clamps there, so this is safe even if it arrives
                                             # early), same idea as holding the teleop button.
    gripper_release_seconds: float = 0.5     # pause after releasing so a held object falls clear
                                             # before re-arming.
    reset_settle_seconds: float = 1.0        # settle after homing/arming so F/T transients decay
                                             # before the reward baseline is captured.

    # --- on-demand object pose estimate (see _estimate_object_pose()) ---
    estimate_object_pose_on_reset: bool = False  # trigger one estimate after
                                                  # _randomize_base(); only tasks
                                                  # that use env.object_position
                                                  # (e.g. pick_config) need this.
    object_pose_estimate_poll_attempts: int = 20  # bounded retries waiting for
                                                   # object_pose_estimate_count
                                                   # to advance.
    object_pose_estimate_poll_interval_seconds: float = 0.05

    # --- mobile-base reset randomization (hil-serl Franka RANDOM_RESET pattern,
    #     ported to the base) ---------------------------------------------------
    random_base_reset: bool = False          # jitter the mobile base each reset()
    random_base_xy_range: float = 0.0        # meters, uniform in [-r, r] per axis (x, y)
    random_base_yaw_range: float = 0.0       # radians, uniform in [-r, r]

    # --- safety latch / expert takeover (used by step()'s safety handling) ---
    # When _is_safe trips, the policy is STOPPED for the rest of the episode and the
    # expert takes over via teleop (see step()). The latch clears on reset(); to let the
    # expert clear it MID-episode without stopping the 5 Hz loop, set resume_signal_path
    # to a file the operator ``touch``es to resume (cleared only if the state is safe again).
    resume_signal_path: str | None = None    # None -> latch clears on reset() only.

    def __post_init__(self):
        if self.gripper_control not in ("fixed", "scripted", "learned"):
            raise ValueError(
                f"gripper_control must be fixed|scripted|learned, got {self.gripper_control!r}")
        if self.command_mode not in ("velocity", "position"):
            raise ValueError(
                f"command_mode must be velocity|position, got {self.command_mode!r}")

    @property
    def action_dim(self) -> int:
        # Arm delta_pose, plus gripper dims only when the gripper is learned.
        return self.arm_action_dim + (
            self.gripper_action_dim if self.gripper_control == "learned" else 0)


class MmtOnlineRlEnv(gym.Env):
    """gymnasium.Env wrapping the ZZK API for hil-serl online RL."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        config: MmtEnvConfig,
        *,
        fake_env: bool = False,
        reward_fn: SuccessReward | None = None,
        state_fn=None,          # task's assemble_state(env, structured) -> (state_dim,)
        action_fn=None,         # task's denormalize_action(env, action) -> command dict
        intervene_fn=None,      # task's normalize_action(env, status) -> human action (or None)
        zzk_api_client_path: str | None = None,
        robot_hostname: str = "localhost",
        robot_port: int = 8888,
        enable_compliance: bool = True,
    ):
        """Build spaces ALWAYS; connect to the robot only when ``fake_env`` is False.

        ``fake_env=True`` mirrors hil-serl's learner-side env: it needs
        observation_space / action_space to build the agent + replay buffer, but
        never steps the real robot. See examples/train_rlpd.py:372.
        """
        super().__init__()
        self.cfg = config
        self.fake_env = fake_env
        self.reward_fn = reward_fn
        self._state_fn = state_fn     # task state assembler (config/<task>_config.py)
        self._action_fn = action_fn   # task action denormalizer -> command dict
        self._intervene_fn = intervene_fn   # task inverse: status applied cmd -> normalized action
        self.enable_compliance = enable_compliance
        self.arm = config.arm
        self.tcp = config.tcp
        self.control_period = 1.0 / config.control_hz
        self._t = 0
        self._status: dict | None = None           # last raw receive_status() dict (reward input)
        self._obs_timestamp: int = 0
        self._prev_pose: np.ndarray | None = None  # for finite-diff twist (assembly)
        self._ft_fallback_warned = False           # one-time F/T buffer-missing warning
        self._missing_cameras_warned: set[str] = set()
        self._expert_control = False               # safety latch: expert owns the episode
        self._safety_reason: str | None = None     # why _is_safe last tripped (for logging)
        # Gripper-tip orientation [rx,ry,rz] captured at reset(); a position-mode task
        # holds this fixed while commanding only translation (see reset_ee_orientation).
        self._reset_ee_orientation = np.zeros(self.cfg.pose_dim - 3, np.float32)
        # Gripper-tip position [x,y,z] captured at reset(); a task whose goal is defined
        # relative to the episode-start pose (e.g. a fixed reach offset) reads this via
        # reset_ee_position (see config/reach_config.py::assemble_state).
        self._reset_ee_position = np.zeros(3, np.float32)
        # Chassis-frame object position from the last successful on-demand pose
        # estimate (see _estimate_object_pose()); None until one succeeds. A
        # task reads this (falling back to its own default) in assemble_state,
        # e.g. config/pick_config.py.
        self.object_position: np.ndarray | None = None

        # Spaces (buildable without a robot).
        self.observation_space = self._build_observation_space()
        self.action_space = self._build_action_space()

        # Robot connection (skipped in fake_env).
        self.zzk_client = None
        if not fake_env:
            self._connect_zzk(zzk_api_client_path, robot_hostname, robot_port)

    # ======================================================================
    # Space construction
    # ======================================================================
    def _build_observation_space(self) -> DictSpace:
        h, D = self.cfg.obs_horizon, self.cfg.state_dim
        lo = (np.full((h, D), -np.inf, np.float32) if self.cfg.state_low is None
              else np.broadcast_to(np.asarray(self.cfg.state_low, np.float32), (h, D)).copy())
        hi = (np.full((h, D), np.inf, np.float32) if self.cfg.state_high is None
              else np.broadcast_to(np.asarray(self.cfg.state_high, np.float32), (h, D)).copy())
        spaces = {"state": Box(lo, hi, dtype=np.float32)}
        # TODO[gym-env]: for the pixel path, add each image key as
        #   Box(0,255,(h,H,W,3),uint8). Keep keys == cfg.image_keys so the SAC
        #   pixel agent + MemoryEfficientReplayBuffer line up.
        if self.cfg.image_keys and self.cfg.image_size is not None:
            W, H = self.cfg.image_size
            for k in self.cfg.image_keys:
                spaces[k] = Box(0, 255, shape=(h, H, W, 3), dtype=np.uint8)
        return DictSpace(spaces)

    def _build_action_space(self) -> Box:
        # SAC emits tanh-squashed [-1,1]; the env denormalizes to metric delta_pose.
        return Box(-1.0, 1.0, shape=(self.cfg.action_dim,), dtype=np.float32)

    # ======================================================================
    # gymnasium API
    # ======================================================================
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Return (obs, info) for a new episode.

        On hardware (``not fake_env``) this homes the arm to a repeatable posture,
        (optionally) re-arms the gripper, and settles BEFORE the first read, so a
        force-based reward's baseline starts near zero. See :meth:`_reset_robot`.

        F/T is already tared server-side (the ZZK status exposes the *tared* wrench),
        and PickSuccessClassifier additionally subtracts this per-episode baseline —
        so a dedicated re-tare command is not required for picking.
        """
        super().reset(seed=seed)
        self._t = 0
        self._prev_pose = None   # first step's twist is 0, then diffs against this
        if self._expert_control:
            logging.info("Safety latch cleared on reset — policy resumes next episode.")
        self._expert_control = False   # clear the safety latch for the new episode
        if not self.fake_env:
            #TODO reset the robot based on the task specification (in {task}_config.py)
            self._reset_robot()

            #TODO maybe automate F/T sensor tare here by sending a tare command to the ZZK API.

        # Poll the status FIRST (sets self._status, the raw reward input), but do NOT
        # build the flat state yet -- reset_ee_orientation/reset_ee_position and
        # reward_fn.reset() must update from this fresh status BEFORE state assembly,
        # since a task's assemble_state may read them (e.g. a reach goal defined
        # relative to the episode-start pose, see config/reach_config.py).
        structured = self._poll_status()

        if not self.fake_env:
            # Freeze the reset-time gripper-tip pose so a task can define things
            # relative to the episode start: orientation (a position-mode task holds it
            # fixed while commanding only translation, see reset_ee_orientation) and
            # position (a reach-style goal offset from the start pose, see
            # reset_ee_position).
            self._reset_ee_orientation = (
                self.current_ee_pose()[3:self.cfg.pose_dim].astype(np.float32))
            self._reset_ee_position = self.current_ee_pose()[:3].astype(np.float32)
            if self.cfg.workspace_half_extent is not None:
                self._set_relative_workspace()   # box = current EE xyz ± half_extent
        if self.reward_fn is not None and self._status is not None:
            self.reward_fn.reset(self._status)   # captures the F/T baseline post-settle

        flat = self.observation_space.sample() if self.fake_env else {
            "state": self._assemble_state(structured)}
        return flat, {}

    def _set_relative_workspace(self) -> None:
        """Center the safety workspace box on the current gripper-tip position:
        ``workspace_lo/hi = current EE xyz ± cfg.workspace_half_extent`` (chassis
        frame). Called from reset() so the box tracks the arm's episode-start pose."""
        ext = np.asarray(self.cfg.workspace_half_extent, np.float32)
        ee = np.asarray(self.current_ee_pose()[:3], np.float32)
        self.cfg.workspace_lo = tuple(float(v) for v in (ee - ext))
        self.cfg.workspace_hi = tuple(float(v) for v in (ee + ext))
        logging.info(
            "workspace box centered on EE %s: lo=%s hi=%s",
            np.round(ee, 3).tolist(),
            [round(v, 3) for v in self.cfg.workspace_lo],
            [round(v, 3) for v in self.cfg.workspace_hi])

    def _reset_robot(self) -> None:
        """Hardware episode reset: home (base+arm) -> randomize base -> gripper -> settle.

        1. :meth:`reset_base_arm`: drive the mobile base to
           ``cfg.reset_base_pose_named_frame`` and the arms/lift to
           ``cfg.reset_posture_name`` via mmt_zebase's ``PtrTaskOnlineRl`` task (over
           ZZK). Replaces the old operator-driven "move to Postures window, type go"
           step -- homing is now automated.
        2. :meth:`_randomize_base`: jitter the base by a random SE(2) delta ON TOP OF
           that fixed pose (``cfg.random_base_reset``). The arm posture from step 1 is
           fixed relative to the CHASSIS, so moving the chassis after homing is what
           actually randomizes the end effector's start position/orientation in the
           world -- this is how episode-to-episode EE start diversity is achieved
           without randomizing the arm posture itself.
        3. If ``cfg.estimate_object_pose_on_reset``, :meth:`_estimate_object_pose`:
           trigger one on-demand metal-parts pose estimate and cache the result in
           ``self.object_position`` (chassis frame). Run AFTER step 2, not before --
           the object's position in the WORLD is fixed, but expressed in the chassis
           frame it changes with the base, so estimating before randomization would
           be stale by the time the episode starts. Deliberately not part of
           PtrTaskOnlineRl itself -- a direct request/response with the pose
           estimator module, independent of the reset task (a task reads
           ``env.object_position``, e.g. ``config/pick_config.py::assemble_state``).
        4. If ``cfg.arm_gripper_on_reset``, RELEASE the gripper (drop any held/failed
           object) then re-energize it (magnet ON) so the next contact grasp sticks.
           Cartesian homing does not touch the gripper, so the release is explicit.
           Scripted — the gripper is NOT a policy action.
        5. Sleep ``cfg.reset_settle_seconds`` so F/T transients decay before the reward
           baseline is captured.

        reset() captures reset_ee_position/reset_ee_orientation and the workspace
        safety box right after this returns -- from wherever the arm ends up AT THAT
        MOMENT -- so everything above must actually be done (not still in flight) by
        the time this returns; see reset_base_arm's TODO[mmt-zebase] about its
        fixed-wait (not polled) completion.

        Object re-presentation (placing the part back in the pick region) is out of scope
        for the fixed-object picking v1 — static / manual between episodes.
        """
        cfg = self.cfg
        self.reset_base_arm()
        self._randomize_base()
        if cfg.estimate_object_pose_on_reset:
            self._estimate_object_pose()
        if cfg.arm_gripper_on_reset:
            self._set_gripper(cfg.gripper_release_position)   # drop any held object
            print(f"Gripper released for {cfg.gripper_release_seconds:.1f}s to drop any held object...")
            time.sleep(max(0.0, cfg.gripper_release_seconds))
            self._set_gripper(cfg.gripper_engage_position)    # re-arm for the next grasp
            print(f"Gripper re-armed (magnet ON) for the next grasp.")
        time.sleep(max(0.0, cfg.reset_settle_seconds))

    def reset_base_arm(self) -> None:
        """Reset the robot to a fixed, known base pose + arm posture via mmt_zebase's
        ``PtrTaskOnlineRl`` task, over the ZZK API
        (``zzk_client.send_online_rl_reset_command``) -- the same one-shot command
        ``src/ptr/tests/reset_robot.py`` used to send standalone; this supersedes that
        script for use inside :meth:`_reset_robot` (the script itself is now a thin
        wrapper around this method).

        Drives the mobile base to ``cfg.reset_base_pose_named_frame`` (a kFrame
        annotation in the site's ``locations_map.json`` -- its final heading, e.g.
        facing away from the workcell, is baked into the annotation itself) and the
        arms/lift to ``cfg.reset_posture_name`` (a named posture in the robot's
        ``postures.json``). ``PtrTaskOnlineRl`` validates both names and aborts if
        either is missing -- see the mmt_zebase terminal running the loopback/robot
        launch for the error; nothing is raised on this side.

        TODO[mmt-zebase]: ``send_online_rl_reset_command`` is fire-and-forget -- there
        is no live "task started/running/finished" signal in the ZZK status today
        (``ptr_task_online_rl.cc``'s own per-step checks only print to the mmt_zebase
        terminal, e.g. "Reset: ... check passed/failed", not the ZZK status). So this
        can only wait a FIXED duration (``cfg.online_rl_reset_wait_seconds``) rather
        than poll for actual completion the way :meth:`_wait_until_idle` does for
        ``move_to_posture``/``move_mobile_base``. If the reset is still running when
        this returns, whatever runs next (``_randomize_base`` / gripper) races it --
        bump the wait if you see that (watch the mmt_zebase terminal to check).
        """
        cfg = self.cfg
        payload = {
            "reset_posture_name": cfg.reset_posture_name,
            "reset_base_pose_named_frame": cfg.reset_base_pose_named_frame,
            "velocity_fraction": cfg.reset_velocity_fraction,
            "acceleration_fraction": cfg.reset_acceleration_fraction,
        }
        print(f"Resetting base+arm via PtrTaskOnlineRl: {payload}")
        self.zzk_client.send_online_rl_reset_command(**payload)
        print(f"Reset command sent -- waiting {cfg.online_rl_reset_wait_seconds:.1f}s "
              "for it to complete (no live completion signal; watch the mmt_zebase "
              "terminal for \"Online RL reset task started\"/\"Reset: ... check "
              "passed/failed\").")
        time.sleep(max(0.0, cfg.online_rl_reset_wait_seconds))

    def _randomize_base(self) -> None:
        """Jitter the mobile base by a random SE(2) delta (uniform in
        ``[-random_base_xy_range, +range]`` per translation axis and
        ``[-random_base_yaw_range, +range]`` for yaw), via :meth:`move_mobile_base`.
        No-op unless ``cfg.random_base_reset`` and at least one range is nonzero.
        Uses ``self.np_random`` (seeded by ``super().reset(seed=...)``, called before
        ``_reset_robot()``), not a fresh RNG, so episodes are reproducible under a seed."""
        cfg = self.cfg
        if not cfg.random_base_reset or not (cfg.random_base_xy_range or cfg.random_base_yaw_range):
            return
        dx, dy = self.np_random.uniform(-cfg.random_base_xy_range, cfg.random_base_xy_range, 2)
        dyaw = self.np_random.uniform(-cfg.random_base_yaw_range, cfg.random_base_yaw_range)
        print(f"Randomizing base reset pose: dx={dx:.3f} dy={dy:.3f} dyaw={np.degrees(dyaw):.1f}deg")
        self.move_mobile_base([float(dx), float(dy), float(dyaw)])

    def _estimate_object_pose(self) -> None:
        """Trigger one on-demand metal-parts absolute pose estimate
        (``zzk_client.send_object_pose_estimate_command``) and, on success,
        cache the chassis-frame position into ``self.object_position`` for a
        task's ``assemble_state`` to read (see ``config/pick_config.py``).

        Unlike :meth:`reset_base_arm`, this has a real completion signal:
        ``status["object_pose_estimate_count"]`` increments on every response
        the server receives from the estimator (success or failure), so this
        polls tightly for it to advance instead of guessing a fixed wait.
        Bounded by ``cfg.object_pose_estimate_poll_attempts`` -- a perception
        miss is not fatal to the episode, it just leaves ``object_position``
        at whatever it was before (a task should have its own fallback for
        the very first call, see ``pick_config.OBJECT_POSITION``).

        Chassis frame is safe to cache as-is (no reprojection needed) only
        because this is always re-triggered fresh after any base motion --
        never reused across a move.
        """
        cfg = self.cfg
        previous_count = (self._status or {}).get("object_pose_estimate_count", -1)
        self.zzk_client.send_object_pose_estimate_command()
        for _ in range(cfg.object_pose_estimate_poll_attempts):
            self._poll_status()
            count = self._status.get("object_pose_estimate_count", previous_count)
            if count != previous_count:
                if self._status.get("object_pose_valid"):
                    self.object_position = np.asarray(
                        self._status["chassis_T_object"][:3], np.float32)
                    print("Object pose estimate: position (chassis frame) = "
                          f"{self.object_position.tolist()} m")
                else:
                    print("Object pose estimate failed (no part found); keeping "
                          "previous object_position.")
                return
            time.sleep(cfg.object_pose_estimate_poll_interval_seconds)
        print(f"Object pose estimate: no response within "
              f"{cfg.object_pose_estimate_poll_attempts} polls; keeping previous "
              "object_position.")

    def move_to_posture(self, pose) -> None:
        """Move the grasp arm to ``pose`` in chassis frame via the motion planner (IK + collision-aware).

        Uses ``zzk_client.send_motion_planning_command`` — ``pose`` is a 6-vector
        ``[x, y, z, rx, ry, rz]`` for ``<arm>_arm`` in the chassis frame (the frame that
        command uses for an arm part). Blocks until the planned move completes.

        Calibrate ``pose`` per task/robot by driving the arm to the desired target and
        reading the matching arm pose from the status. The motion planner runs in
        loopback too, so this is testable there.
        """
        target = [float(x) for x in pose]
        print(f"Moving {self.arm} arm to {target} via send_motion_planning_command...")

        self.zzk_client.send_motion_planning_command({f"{self.arm}_arm": target})
        self._wait_until_idle(self.cfg.reset_motion_timeout)

    def move_by_offset(self, delta_pose) -> None:
        """Move the grasp arm by ``delta_pose`` = ``[dx, dy, dz, drx, dry, drz]``, a
        relative offset in the CHASSIS frame added directly to the arm tip's CURRENT
        pose (mobile base held fixed).

        This is a simple chassis-frame add, not a tool-frame composition: position is
        added directly, and ``[drx, dry, drz]`` is added to the current fixed-RPY
        orientation elementwise (same fixed-RPY convention as the rest of the ZZK
        state) — exact for translation, and correct for orientation only for small
        deltas.

        Uses ``zzk_client.send_motion_planning_command`` (planner + IK,
        collision-aware) on ``<arm>_arm`` in the chassis frame, same as
        :meth:`move_to_posture`. Blocks until the planned move completes.
        """
        d = [float(x) for x in delta_pose]
        if len(d) != 6:
            raise ValueError(
                f"delta_pose must have 6 values [dx,dy,dz,drx,dry,drz], got {len(d)}.")

        state = self._parse_state(self.zzk_client.receive_status())
        if state is None:
            raise RuntimeError(
                "move_by_offset: could not read the current arm-tip pose from the ZZK status.")
        current = state[STATE_POSE_ROWS[f"chassis_T_{self.arm}_arm_tip"]]

        target = [float(c + dd) for c, dd in zip(current, d)]
        print(f"Moving {self.arm} arm by offset {d} -> target {target} (chassis frame) "
              f"via send_motion_planning_command...")

        self.zzk_client.send_motion_planning_command({f"{self.arm}_arm": target})
        self._wait_until_idle(self.cfg.reset_motion_timeout)

    def move_mobile_base(self, delta_pose) -> None:
        """Move the mobile base by ``delta_pose`` relative to its CURRENT pose, via
        ``zzk_client.send_navigation_command``. Blocks until the navigation move completes.

        ``delta_pose`` is ``[dx, dy, dyaw]`` (or a 6-vec ``[dx, dy, dz, drx, dry, dyaw]``;
        ``dz``/``drx``/``dry`` are ignored — the base only moves in the ground plane),
        expressed in the base's CURRENT heading.

        ``send_navigation_command`` itself takes an ABSOLUTE target pose in the ``local``
        (odometry) frame — the same frame as the ``local_T_chassis`` state row
        (server-side, ``zzk_api_server_module.cc`` composes
        ``local_T_chassis.Inverse() * local_T_target`` from it). So this reads a fresh
        ``local_T_chassis``, composes the delta on top of it (SE(2): rotate ``[dx, dy]``
        by the current yaw, add to ``[x, y]``; add ``dyaw`` to yaw), and sends the
        resulting absolute local-frame target.
        """
        d = [float(x) for x in delta_pose]
        dx, dy, dyaw = (d[0], d[1], d[5]) if len(d) >= 6 else (d[0], d[1], d[2])

        state = self._parse_state(self.zzk_client.receive_status())
        if state is None:
            raise RuntimeError(
                "move_mobile_base: could not read local_T_chassis from the ZZK status.")
        cx, cy, cyaw = state[STATE_POSE_ROWS["local_T_chassis"]][[0, 1, 5]]

        target_x = cx + dx * np.cos(cyaw) - dy * np.sin(cyaw)
        target_y = cy + dx * np.sin(cyaw) + dy * np.cos(cyaw)
        target_yaw = cyaw + dyaw
        print(f"Moving mobile base by [dx={dx}, dy={dy}, dyaw={dyaw}] -> target "
              f"[{target_x:.3f}, {target_y:.3f}, {target_yaw:.3f}] (local frame) "
              f"via send_navigation_command...")

        self.zzk_client.send_navigation_command(
            [float(target_x), float(target_y), 0.0], [0.0, 0.0, float(target_yaw)])
        self._wait_until_idle(self.cfg.reset_motion_timeout)

    def _set_gripper(self, position: float) -> None:
        """Drive the grasp arm's gripper joint toward ``position`` (scripted, not a
        policy action): for the magnetic gripper ~0 energizes the magnet (ON), ~1.571
        releases it (see gripper_engage_position/gripper_release_position).

        A scalar under a "*_gripper" key routes through ZZK's ``use_gripper_command``
        path (zzk_api_client.py's "New scalar API"), but the field it sets --
        ``gripper_command`` -- is a JOINT VELOCITY, not a position (confirmed in
        zzk_api_server_module.cc: "Scalar gripper API: convert to joint velocity").
        Sending ``position`` there ONCE (the previous behavior) just nudges the joint by
        a tiny amount for one instant -- it never reaches a real open/closed state. This
        mirrors how teleop actually drives the gripper (teleop_module.cc's
        CommandFullSpeed/CommandStop): send a SUSTAINED full-speed velocity, in
        whichever direction moves toward ``position``, for cfg.gripper_move_seconds,
        then stop. The server clamps the joint at its physical limits
        (GripperInfo.min/max_position), so holding it longer than needed is safe -- it
        simply stays pinned at the limit, exactly like holding the teleop button too
        long.

        Refreshes the status first (self._poll_status()) rather than reusing whatever
        self._obs_timestamp already holds: this is called from _reset_robot(), which
        runs BEFORE reset()'s own status poll for the episode -- so self._obs_timestamp
        would still be its stale value from the END OF THE PREVIOUS episode (or 0, on
        the very first reset() ever). The server rejects any policy command whose
        observation_timestamp is <= the last teleop command's timestamp as stale, to
        stop it replaying a pre-intervention command (zzk_api_server_module.cc
        ShouldBlockPolicyCommand, ":504-511") -- if you'd just used teleop, that stale/0
        timestamp is <= teleop's recent one, and the command is silently dropped
        server-side (a throttled warning on the SERVER's console, nothing visible on
        the client) -- exactly the "gripper is quiet" symptom this fixes.
        """
        self._poll_status()
        current = self._status.get(f"{self.arm}_gripper_position") if self._status else None
        sign = 1.0 if (current is None or position >= current) else -1.0
        velocity = sign * self.cfg.gripper_command_velocity
        print(f"Driving {self.arm} gripper toward {position:.3f} "
              f"(current={current}): {velocity:+.1f} rad/s for "
              f"{self.cfg.gripper_move_seconds:.1f}s...")
        # Re-poll status EVERY iteration (not once before the loop) so
        # observation_timestamp is always fresh. The server treats each
        # send_command() call as ONE action (command.parts_actions.size() == 1) and
        # drops it as already-consumed once it's more than ~one server cycle old
        # (zzk_api_server_module.cc HandleZzkApiCommand, ":815-829" -- elapsed/
        # api_cycle_time_seconds_ rounds up to a stale index past the single action).
        # Reusing one timestamp for the whole 3s window meant only the very first send
        # in this loop ever actually applied -- everything after it was silently
        # treated as stale, which is exactly the slow, barely-moving symptom observed.
        # Resending fast (not at the 5 Hz control_period -- that's the policy's rate,
        # unrelated to this) also keeps the reference continuously refreshed, closer to
        # how teleop's own high-rate polling drives it.
        end_time = time.time() + self.cfg.gripper_move_seconds
        while time.time() < end_time:
            self._poll_status()
            self.zzk_client.send_command(
                [{f"{self.arm}_gripper": velocity}], self._obs_timestamp,
                tool_center_point=self.tcp)
            time.sleep(0.02)
        self._poll_status()
        self.zzk_client.send_command(   # stop, mirroring teleop's CommandStop on release
            [{f"{self.arm}_gripper": 0.0}], self._obs_timestamp, tool_center_point=self.tcp)

    def _wait_until_idle(self, timeout: float, poll: float = 0.05) -> None:
        """Block until the robot reports no motion running (homing complete) or
        ``timeout`` elapses. Checks the ZZK navigation / motion-planning / parts-action /
        position-command 'running' flags."""
        start = time.time()
        while time.time() - start < timeout:
            if not (self.zzk_client.navigation_running
                    or self.zzk_client.motion_planning_running
                    or self.zzk_client.parts_actions_running
                    or self.zzk_client.parts_position_command_running):
                return
            time.sleep(poll)
        logging.warning("Homing motion did not report idle within %.1fs", timeout)

    def step(self, action: np.ndarray):
        """Apply one normalized action; return (obs, reward, terminated, truncated, info)."""
        step_start = time.time()
        action = np.asarray(action, dtype=np.float32)

        # Task action_fn -> normalized action mapped to a physical TWIST (controlled
        # dims), then augmented to a full 6-DoF twist (zero angular velocity for a
        # translation-only policy, so the tool does not spin). The env owns the
        # mode-dependent command build (velocity -> twist; position -> integrated pose)
        # and the compliance F/T padding (see _send_command).
        if self._action_fn is None:
            raise RuntimeError(
                "No action_fn provided. Pass the task's denormalize_action via "
                "MmtOnlineRlEnv(action_fn=...) (see config/<task>_config.py).")
        twist = self._augment_twist(self._action_fn(self, action))
        # print(f"action {action} -> twist {twist} (m/s, rad/s) after _augment_twist")

        # # Safety latch (hil-serl soft-clips the workspace; we do a HARD expert takeover).
        # # On an unsafe state the policy is STOPPED for the rest of the episode and the
        # # expert takes over via server-side teleop. While latched, the policy action is
        # # ignored and the arm HOLDS (zero twist -> velocity mode holds in place; position
        # # mode re-commands the current pose) so only the expert drives. The latch clears
        # # on reset() (or an explicit mid-episode resume; see _maybe_resume).
        # if not self._expert_control:
        #     if not self._is_safe(twist, self._status):
        #         self._enter_expert_control()
        # elif self.cfg.resume_signal_path:
        #     self._maybe_resume_from_expert()
        # if self._expert_control:
        #     twist = np.zeros(6, np.float32)   # stop the policy; the expert teleops instead

        command = self._twist_to_command(twist)
        if not self.fake_env:
            self._send_action(command, self._obs_timestamp, self.tcp)
        self._sleep_to_control_rate(step_start)

        # 3. Read the resulting observation (updates self._status).
        flat = self._read_observation()

        # 4. Reward + termination (raw receive_status() dict as input).
        reward = self.reward(self._status, command)
        terminated = self._compute_terminated(self._status)
        self._t += 1
        truncated = self._t >= self.cfg.max_traj_length

        info: dict = {}
        # # Safety-latch state: tells the actor the policy is stopped (expert owns the
        # # episode). A pure hold (latched, no expert action) is NOT a policy transition,
        # # so the actor skips storing it; the expert's teleop is stored via intervene_action.
        # if self._expert_control:
        #     info["expert_control"] = True
        #     if self._safety_reason is not None:
        #         info["safety_reason"] = self._safety_reason
        # Server-side intervention: teleop is arbitrated by the ZZK server. When the
        # status flags policy_interrupted, recover the human's action from the status's
        # executed_parts_reference_motions teleop-sourced samples (via the task's
        # intervene_fn, normalized to the policy's [-1,1]) and surface it as
        # info["intervene_action"], so the actor overrides the stored action and routes
        # this transition to the demo buffer.
        
        print(f"step {self._t}: policy_interrupted={self._status.get('policy_interrupted')}",
              f"intervene_fn={self._intervene_fn is not None}",
              f"active_command_source={self._status.get('active_command_source')}")
        
        if (self._intervene_fn is not None and self._status is not None
                and self._status.get("policy_interrupted")):
            a = self._intervene_fn(self, self._status)
            if a is not None:
                info["intervene_action"] = np.asarray(a, dtype=np.float32)
        # TODO[rl-agent]: if learned gripper, set info["grasp_penalty"] here and
        #   use the hybrid SAC agent (include_grasp_penalty=True) in training.
        return flat, reward, terminated, truncated, info

    def close(self):
        """Send a stop command and release the ZZK client.

        Always a raw zero TWIST via :meth:`_send_command` (the velocity path),
        regardless of ``cfg.command_mode`` -- NOT ``_twist_to_command`` (which for
        ``command_mode="position"`` would go through :meth:`_twist_to_pose`, i.e.
        ``current_ee_pose() + 0`` with orientation held at ``reset_ee_orientation``).
        Both of those are only valid AFTER ``reset()``/``step()`` have populated
        ``self._status`` -- a script that sends raw commands directly (e.g.
        ``test_command_sending.py``, which never calls ``reset()``/``step()``) would
        otherwise get ``current_ee_pose()``'s "no status yet" fallback of all zeros,
        turning "stop" into an absolute POSITION command to the chassis-frame
        ORIGIN instead of a hold -- looks like the arm dropping/lurching toward the
        base, reproducing identically in loopback and on real hardware since it's
        the same code path in both. A zero twist has no such dependency: it always
        means "stop moving from wherever you currently are."
        """
        if self.zzk_client is not None and not self.fake_env:
            try:
                self._send_command({f"{self.arm}_arm": [0.0] * 6}, self._obs_timestamp, self.tcp)
            except Exception:
                logging.warning("close(): failed to send stop command", exc_info=True)

    # ======================================================================
    # Observation pipeline
    # ======================================================================
    def _poll_status(self) -> dict | None:
        """Read one status and set ``self._status`` (the RAW receive_status() dict,
        which is the reward's input) / ``self._obs_timestamp``. Returns the structured
        view (or None in fake_env mode), WITHOUT building the flat state yet.

        Split out of :meth:`_read_observation` so :meth:`reset` can update per-episode
        anchors (``_reset_ee_orientation``/``_reset_ee_position``, ``reward_fn.reset()``)
        from the fresh status BEFORE assembling the state that may reference them (e.g.
        a reach task's goal-relative-to-reset-pose state, see
        ``config/reach_config.py::assemble_state``) -- otherwise the very first
        observation of each episode would assemble against the PREVIOUS episode's
        anchors.
        """
        if self.fake_env:
            self._status = None
            return None
        status = self.zzk_client.receive_status()
        self._status = status                      # raw dict -> reward input
        self._obs_timestamp = status.get("timestamp", 0)
        return self.extract_obs_from_zzk_status(status)

    def _read_observation(self) -> dict:
        """Read one status: set ``self._status`` (the RAW receive_status() dict, which
        is the reward's input) and return the flat agent observation (state assembled
        via the task's state_fn from the structured view).

        In fake_env mode there is no robot: return a sampled obs of the right shape.
        """
        if self.fake_env:
            self._status = None
            return self.observation_space.sample()
        structured = self._poll_status()
        # TODO[gym-env]: add resized image keys to the obs for the pixel path.
        return {"state": self._assemble_state(structured)}

    def _assemble_state(self, structured: dict) -> np.ndarray:
        """Delegate flat-state assembly to the task's ``state_fn``, then add the
        obs_horizon dim + normalize. The task composes the env's ``*_feature``
        helpers (see ``config/<task>_config.py::assemble_state``)."""
        if self._state_fn is None:
            raise RuntimeError(
                "No state_fn provided. Pass the task's assemble_state via "
                "MmtOnlineRlEnv(state_fn=...) (see config/<task>_config.py).")
        vec = np.asarray(self._state_fn(self, structured), np.float32).reshape(-1)
        assert vec.shape[0] == self.cfg.state_dim, \
            f"assemble_state produced dim {vec.shape[0]} != cfg.state_dim {self.cfg.state_dim}"
        if self.cfg.state_low is not None and self.cfg.state_high is not None:
            vec = np.clip(vec, np.asarray(self.cfg.state_low, np.float32),
                          np.asarray(self.cfg.state_high, np.float32))
        vec = self._normalize_state(vec)
        return np.expand_dims(vec, 0)   # leading obs_horizon dim (=1 today)

    # --- feature helpers: building blocks a task's assemble_state composes -----
    def pose_feature(self, structured: dict) -> np.ndarray:
        """Grasp arm's chassis_T_gripper_tip pose (pose_dim,), or zeros."""
        p = structured.get("cartesian", {}).get(f"chassis_T_{self.arm}_gripper_tip")
        return (np.zeros(self.cfg.pose_dim, np.float32) if p is None
                else np.asarray(p, np.float32)[: self.cfg.pose_dim])

    def twist_feature(self, structured: dict) -> np.ndarray:
        """EE twist (twist_dim,) via finite-diff of the gripper-tip pose."""
        return self._finite_diff_twist(self.pose_feature(structured))

    def gripper_feature(self, structured: dict) -> np.ndarray:
        """Gripper opening scalar(s) (gripper_dim,)."""
        g = structured.get("gripper", {}).get(self.arm)
        return np.asarray([0.0 if g is None else g] * self.cfg.gripper_dim, np.float32)

    def ft_feature(self, structured: dict, frame: str = "gripper_tip_in_chassis",
                   mode: str = "last") -> np.ndarray:
        """F/T features for the grasp arm in ``frame``, per ``mode``:
          "last":   latest single measurement        -> (ft_dim,)
          "mean":   average over the ft_steps buffer  -> (ft_dim,)
          "window": last ft_steps samples flattened   -> (ft_steps*ft_dim,)

        NOTE: the exposed 200 Hz buffer (``wrench_buffer``) is SENSOR frame only, so
        "mean"/"window" use it only when ``frame == "sensor"``. For a transformed
        frame (gripper_tip / gripper_tip_in_chassis) there is no buffer yet, so
        "mean"/"window" fall back to the latest transformed sample (a valid stand-in
        under quasi-static contact) with a one-time warning.
        TODO[mmt-zebase]: add a per-frame (tool / chassis) buffer for true windows.
        """
        cfg = self.cfg
        single = structured.get("wrench", {}).get(frame, {}).get(self.arm)   # transformed single sample
        buf = structured.get("wrench_buffer", {}).get(self.arm) if frame == "sensor" else None

        def latest() -> np.ndarray:
            if single is None:
                return np.zeros(cfg.ft_dim, np.float32)
            s = np.asarray(single, np.float32)
            return (s[-1] if s.ndim == 2 else s)[: cfg.ft_dim]

        if mode == "last":
            return latest()
        if mode == "mean":
            if buf is not None:
                return np.asarray(buf, np.float32)[:, : cfg.ft_dim].mean(axis=0)
            self._warn_ft_fallback("mean", frame)
            return latest()
        if mode == "window":
            win = np.zeros((cfg.ft_steps, cfg.ft_dim), np.float32)
            if buf is not None:
                b = np.asarray(buf, np.float32)[-cfg.ft_steps:, : cfg.ft_dim]
                win[-b.shape[0]:] = b
            else:
                self._warn_ft_fallback("window", frame)
                win[:] = latest()
            return win.reshape(-1)
        raise ValueError(f"ft_feature mode must be last|mean|window, got {mode!r}")

    def _finite_diff_twist(self, pose: np.ndarray) -> np.ndarray:
        """EE twist via finite-difference of the gripper-tip pose (twist is NOT in
        the ZZK status). dt = control period. Updates the stored previous pose.

        TODO[rl-agent]: diffs [x,y,z,rx,ry,rz] componentwise, valid only for small
        per-step rotations. For correct angular velocity use the SO(3) delta (rotvec
        of R_prev^T @ R_cur / dt), like behavior_action_control's
        tcp_prev_T_tcp_current. Adequate at 5 Hz small steps.
        """
        n = self.cfg.twist_dim
        if self._prev_pose is None:
            twist = np.zeros(n, np.float32)
        else:
            dt = max(self.control_period, 1e-3)
            twist = ((pose[:n] - self._prev_pose[:n]) / dt).astype(np.float32)
        self._prev_pose = pose.copy()
        return twist

    def _warn_ft_fallback(self, mode: str, frame: str) -> None:
        """Warn once when a buffer-requiring mode has no F/T buffer in ``frame``."""
        if not self._ft_fallback_warned:
            logging.warning(
                "ft_feature(frame=%r, mode=%r): no F/T buffer in that frame (only a "
                "sensor-frame buffer is exposed); falling back to the latest sample "
                "(valid only quasi-statically) until a transformed buffer lands.",
                frame, mode)
            self._ft_fallback_warned = True

    def _normalize_state(self, vec: np.ndarray) -> np.ndarray:
        """Normalize the flat state.

        TODO[rl-agent]: identity today. Plug in fixed per-dimension stats (mean/std
        or min/max), consistent with the offline dataset, so F/T (~N) and pose (~m)
        are on comparable scales. hil-serl's proprio LayerNorm helps but does not
        replace correct input scaling.
        """
        return vec

    # --- ZZK status parsing (adapted from OnlineRLTrainer; ptr-local, no vla_foundry) ---
    @staticmethod
    def _parse_state(status: dict) -> np.ndarray | None:
        state = status.get("state")
        if state is None or getattr(state, "size", 0) == 0:
            logging.warning("No/empty state in ZZK status")
            return None
        state = np.asarray(state, dtype=np.float32)
        if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
            logging.warning("Unexpected state size: got %s, expected %s",
                            state.size, ZZK_STATE_ROWS * ZZK_STATE_COLS)
            return None
        return state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)

    @staticmethod
    def _extract_wrenches(status: dict) -> dict[str, dict[str, np.ndarray]]:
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
            out[frame] = {"left": arr[WRENCH_ARM_ROW["left"]].copy(),
                          "right": arr[WRENCH_ARM_ROW["right"]].copy()}
        return out

    def extract_obs_from_zzk_status(self, status: dict) -> dict:
        """Parse one raw ZZK status into a structured observation
        (images / cartesian / joints / gripper / wrench / timestamp).

        Copied from OnlineRLTrainer.extract_obs_from_zzk_status. NOTE: this yields
        a single-sample wrench and no explicit twist — see the TODOs in
        ``_assemble_state`` for the fields the flat state additionally needs.
        """
        obs: dict = {"timestamp": status.get("timestamp", 0)}
        cartesian: dict[str, np.ndarray] = {}
        state = self._parse_state(status)
        if state is not None:
            for name, row in STATE_POSE_ROWS.items():
                cartesian[name] = state[row].copy()
        obs["cartesian"] = cartesian
        obs["joints"] = {
            "sensed_positions": status.get("sensed_joint_positions", {}),
            "sensed_velocities": status.get("sensed_joint_velocities", {}),
            "target_positions": status.get("target_joint_positions", {}),
            "target_velocities": status.get("target_joint_velocities", {}),
        }
        obs["gripper"] = {"left": status.get("left_gripper_position"),
                          "right": status.get("right_gripper_position")}
        obs["wrench"] = self._extract_wrenches(status)
        # 200 Hz F/T window (sensor frame) if the client exposes it. Used by
        # _ft_features in "window"/"mean" mode; None until the colleague's bridge
        # patch lands (then "window" mode activates).
        # TODO[mmt-zebase]: transform each buffered sample into cfg.ft_frame
        #   (gravity-aligned) to match the reward; today it is raw sensor frame.
        obs["wrench_buffer"] = {"left": status.get("left_arm_wrench_buffer"),
                                "right": status.get("right_arm_wrench_buffer")}
        # TODO[gym-env]: image extraction for the pixel path (see OnlineRLTrainer).
        return obs

    def get_observation(self) -> dict:
        """Receive one raw ZZK status and return the STRUCTURED observation
        (images/cartesian/joints/gripper/wrench/timestamp).

        This is the low-level read used by the hardware smoke tests
        (test_command_sending / test_success_identifier). The RL loop uses
        reset()/step() instead, which return the flat agent observation.
        Supersedes OnlineRLTrainer.get_observation.
        """
        return self.extract_obs_from_zzk_status(self.zzk_client.receive_status())

    # ======================================================================
    # Action pipeline
    # ======================================================================
    def _augment_twist(self, raw) -> np.ndarray:
        """Augment the task's (partial) twist to a full 6-DoF twist ``[vx,vy,vz,wx,wy,wz]``.
        A translation-only policy (``arm_action_dim<=3``) leaves the angular dims for the
        env to fill: rather than a bare ZERO (which lets orientation DRIFT in velocity mode,
        since there is no absolute setpoint), we regulate orientation back to the reset value
        with a bounded proportional angular velocity (see _orientation_hold_angular_velocity).

        This is also the fix for the pose-as-twist bug: denormalize_action returns a physical
        linear velocity, never an absolute pose, so an absolute orientation can never be sent
        as a huge angular velocity through the velocity/send_command path."""
        twist = np.zeros(6, np.float32)
        v = np.asarray(raw, np.float32).reshape(-1)
        n = min(v.shape[0], 6)
        twist[:n] = v[:n]
        return twist

    def _orientation_hold_angular_velocity(self) -> np.ndarray:
        """Proportional angular velocity (chassis frame, rad/s) that drives the tool
        orientation back to ``reset_ee_orientation``.

        Representations differ across the ZZK boundary: the STATE orientation is FIXED-RPY
        Euler (``ToFixedRpy`` in the ctypes bridge), while the velocity command's
        ``rotation_rpy`` is an angular-velocity ROTATION VECTOR. So we lift both Euler
        angles to rotation matrices, take the geodesic error as a rotvec (gimbal-safe),
        and scale it — that rotvec IS a valid chassis-frame angular velocity."""
        from scipy.spatial.transform import Rotation as Rot
        cur = np.asarray(self.current_ee_pose()[3:6], np.float64)   # fixed-RPY [roll,pitch,yaw]
        tgt = np.asarray(self.reset_ee_orientation, np.float64)[:3]
        r_err = (Rot.from_euler("xyz", tgt) * Rot.from_euler("xyz", cur).inv()).as_rotvec()
        w = self.cfg.orientation_hold_gain * r_err                  # chassis-frame angular velocity
        mag = float(np.linalg.norm(w))
        if mag > self.cfg.max_orientation_hold_rate and mag > 0.0:
            w = w * (self.cfg.max_orientation_hold_rate / mag)
        return w.astype(np.float32)

    def _twist_to_pose(self, twist: np.ndarray) -> np.ndarray:
        """POSITION mode: integrate the linear twist from the current pose over one control
        period, holding orientation FIXED at the reset-time value (an absolute setpoint, so
        the tool does not drift). Only translation is integrated here.
        TODO[rl-agent]: integrate angular velocity (SO(3)) for orientation-controlling tasks."""
        ee = self.current_ee_pose()                             # [x,y,z,rx,ry,rz], chassis
        xyz = ee[:3] + np.asarray(twist, np.float32)[:3] * self.control_period
        rpy = self.reset_ee_orientation                         # hold reset-time orientation
        return np.concatenate([xyz, rpy]).astype(np.float32)

    def _twist_to_command(self, twist: np.ndarray) -> dict:
        """Build the arm command for the current ``command_mode`` from a full 6-DoF twist:
          * "velocity" -> the twist itself (reference to the admittance controller);
          * "position" -> an absolute pose (integrated twist, orientation held).
        Both bare 6-element lists per arm; compliance is applied later, differently per
        path -- :meth:`_send_command` pads to 12 dims (F/T targets),
        :meth:`_send_position_command` wraps into a ``{"pose": ..., "compliance": ...}``
        dict (see :meth:`_wrap_position_for_compliance`) -- the paths are NOT
        interchangeable."""
        t = np.asarray(twist, np.float32)
        if self.cfg.command_mode == "velocity":
            return {f"{self.arm}_arm": [float(x) for x in t[:6]]}
        return {f"{self.arm}_arm": [float(x) for x in self._twist_to_pose(t)]}

    def _send_action(self, command: dict, observation_timestamp: int, tcp: str) -> None:
        """Dispatch a task-prepared command to the matching ZZK send path, chosen by
        ``cfg.command_mode``: "velocity" -> :meth:`_send_command` (reference twist),
        "position" -> :meth:`_send_position_command` (reference pose, as-fast-as-possible)."""
        if self.cfg.command_mode == "velocity":
            self._send_command(command, observation_timestamp, tcp)
        elif self.cfg.command_mode == "position":
            self._send_position_command(command, tcp)
        else:
            raise ValueError(f"Unknown command_mode {self.cfg.command_mode!r}")

    def _send_command(self, command: dict, observation_timestamp: int, tcp: str) -> None:
        """VELOCITY path: ``command`` is the reference TWIST fed to the admittance
        controller (``{arm: [vx,vy,vz,wx,wy,wz]}``). Pads the compliance F/T targets,
        then calls ``zzk_client.send_command()``. Mirrors OnlineRLTrainer.send_action /
        mmt_inference_policy._run_episode_velocity."""
        if self.enable_compliance:
            command = self._pad_arm_actions_for_compliance(command)
        self.zzk_client.send_command([command], observation_timestamp, tool_center_point=tcp)

    def _send_position_command(self, command: dict, tcp: str) -> None:
        """POSITION path: ``command`` is a bare 6-vec pose per arm,
        ``{arm: [x,y,z,rx,ry,rz]}`` (the same shape :meth:`_twist_to_command` builds).
        When ``enable_compliance``, wraps each arm's pose into the dict form
        ``zzk_client.send_position_command`` requires to request a compliant move (see
        :meth:`_wrap_position_for_compliance`), then calls
        ``zzk_client.send_position_command()``. Mirrors
        mmt_inference_policy.step_position_action / send_position_command.

        The env (not the task) builds this pose in :meth:`_twist_to_pose` by integrating
        the denormalized twist from the current pose, holding orientation at the reset
        value.

        NOTE: the position path's compliance mechanism is UNRELATED to
        :meth:`_pad_arm_actions_for_compliance` (the velocity path's 12-element
        pose+F/T-target convention, per ``zzk_api_client.py::_build_client_action``).
        ``zzk_api_client.py::_extract_position_target`` requires a bare-list pose to be
        EXACTLY 6 elements (raises otherwise) — compliance is a SEPARATE, dict-based
        request (see ``zzk_api_client.py::_extract_compliance``). Padding to 12 here
        would raise ``ValueError: Pose target ... must contain 6 values.`` on every call.
        """
        if self.enable_compliance:
            command = self._wrap_position_for_compliance(command)
        self.zzk_client.send_position_command(command, tool_center_point=tcp)

    def _wrap_position_for_compliance(self, command: dict) -> dict:
        """Wrap each arm's bare 6-vec pose into the dict form
        ``zzk_client.send_position_command`` requires to request a compliant
        (admittance) move: ``{"pose": [...], "compliance": {"force": (0,0,0),
        "torque": (0,0,0)}}`` (see ``zzk_api_client.py::_extract_compliance`` — the
        ``'compliance'`` key's mere PRESENCE enables it; the server composes the
        admittance gains from its own parameters, so a zero force/torque TARGET here
        just means "hold this pose compliantly," not "apply zero force"). Force/torque
        targets default to zero; already-dict values (e.g. from a caller that wants a
        specific reference_frame) pass through unchanged, not double-wrapped."""
        wrapped = dict(command)
        for key in self._COMPLIANCE_ARM_KEYS:
            if key in wrapped and not isinstance(wrapped[key], dict):
                wrapped[key] = {"pose": list(wrapped[key]),
                                "compliance": {"force": (0.0, 0.0, 0.0),
                                              "torque": (0.0, 0.0, 0.0)}}
        return wrapped

    def current_ee_pose(self) -> np.ndarray:
        """Current grasp-arm gripper-tip pose ``[x,y,z,rx,ry,rz]`` from the last raw
        status — for position-mode tasks integrating velocity -> next pose. Zeros if
        unavailable (e.g. before the first observation)."""
        state = None if self._status is None else self._parse_state(self._status)
        if state is None:
            return np.zeros(self.cfg.pose_dim, np.float32)
        row = STATE_POSE_ROWS[f"chassis_T_{self.arm}_gripper_tip"]
        return state[row][: self.cfg.pose_dim].astype(np.float32)

    @property
    def reset_ee_orientation(self) -> np.ndarray:
        """Gripper-tip orientation ``[rx,ry,rz]`` captured at the last reset(). A
        position-mode task holds this fixed while commanding translation, so the arm
        keeps its start orientation instead of drifting under velocity-only control."""
        return self._reset_ee_orientation

    @property
    def reset_ee_position(self) -> np.ndarray:
        """Gripper-tip position ``[x,y,z]`` captured at the last reset(). A task whose
        goal is defined relative to the episode-start pose (e.g. reach_config's fixed
        offset from wherever the arm happens to be at reset) reads this instead of a
        fixed absolute chassis-frame point."""
        return self._reset_ee_position

    def send_action(self, action: dict, observation_timestamp: int,
                    tool_center_point: str = "gripper_tip") -> None:
        """Public single-step command send for the low-level hardware tests.
        The RL loop uses step(); this mirrors OnlineRLTrainer.send_action."""
        self._send_action(action, observation_timestamp, tool_center_point)

    _COMPLIANCE_ARM_KEYS = ("left_arm", "right_arm",
                            "left_arm_at_gripper_tip", "right_arm_at_gripper_tip")

    def _pad_arm_actions_for_compliance(self, action: dict) -> dict:
        """VELOCITY-path-only: pad each arm's twist to 12 dims (last 6 = F/T targets,
        zeros) -- the convention ``zzk_api_client.py::_build_client_action`` reads for
        ``send_command`` (``len(part_action) == 12``). Each ``action[key]`` MUST be a
        flat list/array -- ``list(action[key])`` on a dict returns its KEYS, not values,
        silently corrupting the command. NOT used by the position path -- see
        :meth:`_wrap_position_for_compliance`, which uses a different, dict-based
        convention that a 12-element list would fail (``send_position_command`` requires
        a bare-list pose to be exactly 6 elements).
        Copied from OnlineRLTrainer / mmt_inference_policy.step_action (:810)."""
        padded = dict(action)
        for key in self._COMPLIANCE_ARM_KEYS:
            if key in padded:
                vec = list(padded[key])
                if len(vec) < 12:
                    vec = vec + [0.0] * (12 - len(vec))
                padded[key] = vec
        return padded

    # ======================================================================
    # Control rate / motion completion (adapted from mmt_inference_policy)
    # ======================================================================
    def _sleep_to_control_rate(self, step_start: float) -> None:
        """Sleep the REMAINDER of the control period after compute.
        Adapted from mmt_inference_policy._run_episode_velocity (:906)."""
        sleep_time = max(0.0, self.control_period - (time.time() - step_start))
        time.sleep(sleep_time)

    def _wait_for_motion_complete(self, timeout: float = 1.0, poll: float = 0.05) -> dict:
        """Poll ZZK status until motion completes; adapted from
        mmt_inference_policy._wait_for_motion_complete (:850).

        TODO[mmt-zebase]: only relevant if delta_pose is sent as a move-and-wait
        position command. Uses zzk_client.navigation_running / parts_actions_running.
        """
        start, status = time.time(), None
        while time.time() - start < timeout:
            status = self.zzk_client.receive_status()
            if (not self.zzk_client.navigation_running
                    and not self.zzk_client.parts_actions_running):
                return status
            time.sleep(poll)
        logging.warning("Motion did not complete within %.1fs", timeout)
        return status

    # ======================================================================
    # Reward / termination / safety / interventions
    # ======================================================================
    def reward(self, status: dict | None, action: dict | None = None) -> float:
        """Task-agnostic reward: delegate to the injected SuccessReward, passing the
        RAW receive_status() dict. Returns 0.0 when no reward_fn is set or in fake_env."""
        if self.reward_fn is None or status is None:
            return 0.0
        return float(self.reward_fn.reward(status, action))

    def _compute_terminated(self, status: dict | None) -> bool:
        """True on task success (early episode end with reward).

        Uses the reward classifier's ``is_success`` on the RAW receive_status() dict.
        This (task outcome) is distinct from truncation (time limit).
        """
        if self.reward_fn is None or status is None:
            return False
        try:
            return bool(self.reward_fn.is_success(status))
        except NotImplementedError:
            return False

    def _is_safe(self, twist: np.ndarray, status: dict | None) -> bool:
        """Safety gate: True iff the commanded motion + measured contact are within limits.

        Two checks, both from cfg (set ``None`` to disable either):
          * **workspace** (``cfg.workspace_lo/hi``): the EE position PREDICTED after this
            step (``current_pos + v·dt`` from the commanded twist) must stay in the
            chassis-frame box — proactive in BOTH velocity and position modes (both are
            driven from the same twist now), so it trips before the arm leaves the box.
          * **contact force** (``cfg.max_force_n``): the measured ``|F|`` (grasp-arm force
            magnitude, frame-invariant) must be under the limit — catches collisions /
            pressing too hard. Measured, so this is reactive.

        Sets ``self._safety_reason`` to the first violated check (for logging), or None.
        In fake_env / before the first read (``status is None``) it returns True.
        """
        cfg = self.cfg
        self._safety_reason = None
        if status is None:
            return True

        # --- workspace: predicted next EE position (proactive in both modes) ---
        if cfg.workspace_lo is not None and cfg.workspace_hi is not None:
            v = np.asarray(twist, np.float32)[:3]
            pos = self.current_ee_pose()[:3] + v * self.control_period
            lo = np.asarray(cfg.workspace_lo, np.float32)
            hi = np.asarray(cfg.workspace_hi, np.float32)
            if np.any(pos < lo) or np.any(pos > hi):
                self._safety_reason = (
                    f"workspace: EE {np.round(pos, 3).tolist()} outside "
                    f"[{cfg.workspace_lo}, {cfg.workspace_hi}]")
                return False

        # --- contact force magnitude ---
        if cfg.max_force_n is not None:
            f = self._current_force_magnitude(status)
            if f is not None and f > cfg.max_force_n:
                self._safety_reason = f"force: |F|={f:.1f}N > {cfg.max_force_n}N limit"
                return False
        return True

    def _current_force_magnitude(self, status: dict) -> float | None:
        """Grasp-arm force magnitude ``||[fx,fy,fz]||`` (N) from the tared wrench, or None.
        Magnitude is rotation-invariant, so any exposed frame works."""
        arr = None
        for key in ("wrench_at_gripper_tip_in_chassis", "wrench_at_gripper_tip", "wrench"):
            if status.get(key) is not None:
                arr = status[key]
                break
        if arr is None:
            return None
        w = np.asarray(arr, np.float32).reshape(-1, 6)
        row = w[WRENCH_ARM_ROW[self.arm]] if w.shape[0] == 2 else w[-1]
        return float(np.linalg.norm(row[:3]))

    def _enter_expert_control(self) -> None:
        """Latch into expert-takeover: STOP the policy for the rest of the episode and
        request teleop. The expert (server-side SpaceMouse) drives until reset() (or an
        explicit resume). Emitted loudly so the operator notices."""
        self._expert_control = True
        banner = (
            "\n" + "=" * 72 +
            "\n  SAFETY VIOLATION — POLICY STOPPED. EXPERT TAKEOVER REQUESTED."
            f"\n  reason: {self._safety_reason}"
            "\n  Take over with the SpaceMouse; the arm is holding until you do."
            "\n  Policy resumes on the next episode reset" +
            ("  (or `touch %s` once safe)." % self.cfg.resume_signal_path
             if self.cfg.resume_signal_path else ".") +
            "\n" + "=" * 72)
        logging.error(banner)
        print(banner, file=sys.stderr, flush=True)

    def _maybe_resume_from_expert(self) -> None:
        """Clear the safety latch mid-episode when the operator signals resume AND the
        state is safe again. The signal is the presence of ``cfg.resume_signal_path``
        (a file the operator ``touch``es); it is consumed (deleted) on resume."""
        path = self.cfg.resume_signal_path
        if not path or not Path(path).exists():
            return
        try:
            Path(path).unlink()   # consume the signal
        except OSError:
            pass
        if self._is_safe(np.zeros(6, np.float32), self._status):
            self._expert_control = False
            logging.warning("Expert resume signaled and state is safe — policy resumes.")
        else:
            logging.warning("Expert resume signaled but state still unsafe (%s) — "
                            "staying in expert control.", self._safety_reason)

    # ======================================================================
    # ZZK connection (adapted from OnlineRLTrainer.__init__)
    # ======================================================================
    def _connect_zzk(self, zzk_api_client_path, robot_hostname, robot_port):
        if not zzk_api_client_path:
            raise ValueError("zzk_api_client_path is required when fake_env=False.")
        self.zzk_api_client_path = zzk_api_client_path
        sys.path.insert(0, zzk_api_client_path)
        logging.info("Added zzk_api_client path to sys.path: %s", zzk_api_client_path)
        try:
            import zzk_api_client
        except ImportError:
            logging.error("Failed to import zzk_api_client from %s.", zzk_api_client_path)
            raise
        self.zzk_client = zzk_api_client.ZzkApiClient(
            robot_hostname, port=robot_port, file_path=zzk_api_client_path)
        # C extension may reset SIGINT; Python handlers cannot interrupt blocking
        # receive_status(). SIG_DFL lets Ctrl+C kill the process directly.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        logging.info("Connected to ZZK API at %s:%d", robot_hostname, robot_port)
