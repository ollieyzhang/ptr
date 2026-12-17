#!/usr/bin/env python3
"""ReachPoseEnv — MmtOnlineRlEnv specialized for the fixed-goal 6D POSE reach
task (loopback full-stack validation). Copied from ``ReachEnv`` (this task's
3D-position-only sibling) rather than modifying it in place, so both remain
independently runnable -- see ``mmt_online_rl_reach_env.py`` for the version
this was copied from and stays structurally close to.

Why this task exists: it is Stage A of a curriculum toward the real (contact-
rich, force-based) insertion task -- a pure kinematic, contact-free SE(3)
reaching problem, meant to validate two things in isolation before combining
them with the harder task: (1) a DENSE, geometry-grounded reward (unlike
``ReachEnv``'s ``GoalRegionReward``, which is dense internally but overridden to
a sparse 0/1 indicator -- see ``GoalPoseRegionReward``'s module docstring for
why this task deliberately does NOT make that override), and (2) full 6-DoF
pose control (translation + rotation) instead of translation-only.

State: the tool's CURRENT ABSOLUTE pose (chassis frame), NOT a goal-relative
error: 3D position + a sign-continuous quaternion (4D) -- no twist/gripper/F-T,
single instant, no window (a pure kinematic reach under admittance control has
no hidden contact state to recover, so this doesn't need the
fixed-horizon-observation machinery ``PlaceEnv`` uses). The goal itself is NOT
part of the observation -- GOAL_POSITION/GOAL_ORIENTATION are fixed for the
whole run, so a single-goal policy can learn "this absolute pose is good" from
the reward alone. Quaternion, not Euler or a rotation vector: this task's goal
orientation sits within ~0.4 degrees of the rotation-vector singularity
(rotation angle -> pi) -- see ``GoalPoseRegionReward``'s module docstring and
``_sign_continuous_quat`` below for why. Fixed gripper (nothing to grasp) ->
arm-only 6-DoF action space (translation + rotation), plain SAC.
"""
from __future__ import annotations

import logging
import time

import numpy as np
from scipy.spatial.transform import Rotation

from src.ptr.config.robot_config import (
    TELEOP_MAX_ROTATION_VELOCITY, TELEOP_MAX_TRANSLATION_VELOCITY,
)
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv
from src.ptr.rewards.reach.goal_pose_region_reward import GoalPoseRegionReward

# active_command_source / executed_parts_reference_motions[i]["source"] enum, per
# zzk_api_client.py::_extract_executed_parts_reference_motions (0=unknown, 1=policy).
TELEOP_SOURCE = 2

# Fixed goal POSITION, chassis frame -- reuses ReachEnv's already-validated,
# known-reachable point (same base-homing/fixedness assumption -- see
# GoalRegionReward's docstring) rather than picking a fresh, untested one.
GOAL_POSITION = np.array([0.67, -0.28, 0.97], dtype=np.float32)
# Fixed goal ORIENTATION, chassis frame, intrinsic 'xyz' Euler radians (same
# convention as pose_feature/ZZK's raw state -- see docs/... frame-math note on
# mmt_zebase's ToFixedRpy actually being intrinsic 'xyz'). PLACEHOLDER: a modest,
# clearly-nonzero rotation (~17 deg about z) so the orientation term isn't
# trivially already satisfied at reset -- NOT calibrated against the real
# loopback/robot's actual home orientation. Before training, sanity-check this
# is reachable within max_traj_length by comparing against a printed
# env.pose_feature(structured) from a fresh reset, and adjust if needed.
GOAL_ORIENTATION = np.array([-3.1163, -0.0328, -1.629], dtype=np.float32)
GOAL_RADIUS = 0.025    # meters — distance at which the position counts as reached
GOAL_ANGLE = 0.05       # radians (~2.9 deg) — angle at which the orientation counts as reached

# Reachable box around the goal position (meters, per axis): the policy is
# assumed to start within this range of GOAL_POSITION, and the env clips the
# state's (now ABSOLUTE) position block to [GOAL_POSITION - STATE_RANGE,
# GOAL_POSITION + STATE_RANGE]. No separate range needed for orientation --
# the state's quaternion block is naturally bounded to [-1, 1] per component.
STATE_RANGE = 0.2

# Maximal end-effector speed the normalized [-1,1] action maps to -- translation
# (m/s) and rotation (rad/s) each use the SpaceMouse teleop arm limit, so the
# policy's authority matches teleop/demos (same source as PlaceEnv's identical
# constants).
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY           # 0.125 * 0.2 = 0.025 m/s
MAX_ANGULAR_SPEED = TELEOP_MAX_ROTATION_VELOCITY      # 0.2 * 0.2 = 0.04 rad/s

# Per-axis (translation, rotation) scale between the policy's normalized [-1,1]
# action and a physical twist -- shared by denormalize_action and
# normalize_action so the two stay each other's exact inverse (mirrors
# PlaceEnv's _ACTION_SCALE).
_ACTION_SCALE = np.array(
    [MAX_SPEED, MAX_SPEED, MAX_SPEED,
     MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED], np.float32)

# Two-stage per-episode base+arm reset (see ReachPoseEnv._reset_robot()): a
# full base+arm move to a coarse APPROACH frame + the arm posture, then a
# base-only move to a closer FINAL frame with the arm left at that posture.
# Same two frames PlaceEnv positions the base to ONCE before its own online RL
# loop starts (see mmt_online_rl_place_env.py::PlaceEnv.reset_base_to_start())
# -- this task is Stage A of the curriculum toward place (see module
# docstring), so it rehearses the SAME base approach every episode instead of
# place's one-time version.
RESET_APPROACH_BASE_FRAME = "insertion_approach"
RESET_FINAL_BASE_FRAME = "insertion_init"

# Seeds _sign_continuous_quat's continuity chain at the start of every episode
# (see ReachPoseEnv.reset()), instead of leaving it unseeded (None) -- doesn't
# change correctness (the dot-product check is valid against ANY reference),
# but makes the first tick's sign convention DETERMINISTIC and IDENTICAL
# across episodes/eval runs, rather than whatever scipy's internal convention
# happens to return. GOAL_ORIENTATION is a reasonable anchor since both the
# expected start and the goal sit near the same orientation.
_GOAL_QUAT = Rotation.from_euler("xyz", GOAL_ORIENTATION).as_quat().astype(np.float32)


def denormalize_action(env, action) -> np.ndarray:
    """Map the normalized policy action [-1,1] (6 dims: 3 translation + 3
    rotation) to a physical end-effector TWIST -- translation scaled by
    MAX_SPEED (m/s), rotation scaled by MAX_ANGULAR_SPEED (rad/s).

    Full 6-DoF, not translation-only: the policy owns orientation directly
    rather than relying on MmtOnlineRlEnv._augment_twist's orientation-hold
    fallback (which only fills in angular dims a task's action leaves empty) --
    mirrors PlaceEnv's identical rationale.

    Sent straight as a twist (velocity mode -> admittance/compliant control)."""
    a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
    return (a * _ACTION_SCALE).astype(np.float32)


def normalize_action(env, status):
    """Inverse of denormalize_action for SERVER-SIDE interventions: recover the
    human's full 6-DoF twist (translation + rotation) from the ZZK server's
    executed-action feedback, mapped back to the policy's [-1,1]. Mirrors
    PlaceEnv's normalize_action verbatim (see its docstring for the ring-buffer
    format read here).
    """
    part = f"{env.arm}_arm"
    motions = status.get("executed_parts_reference_motions") or []
    velocities = []
    for sample in motions:
        if sample.get("source") != TELEOP_SOURCE:
            continue
        arm_motion = sample.get("part_motions", {}).get(part)
        v = None if arm_motion is None else arm_motion.get("chassis_V_tcp")
        if v is not None:
            velocities.append(np.asarray(v, np.float32)[:6])   # full twist
    if not velocities:
        return None
    v_mean = np.mean(velocities, axis=0)
    return np.clip(v_mean / _ACTION_SCALE, -1.0, 1.0).astype(np.float32)   # (6,) normalized


def _sign_continuous_quat(env, pose: np.ndarray) -> np.ndarray:
    """``[qx,qy,qz,qw]`` from ``pose``'s ``[rx,ry,rz]``, in place of ZZK's raw
    fixed-RPY -- mirrors PlaceEnv's identical helper verbatim (see its
    docstring for the full rationale). Short version: ZZK's raw Euler triple is
    singular/discontinuous near its own boundaries, and this task's
    GOAL_ORIENTATION sits right at one (~0.4 degrees from the rotation-vector
    singularity, i.e. also right at an Euler wraparound region) -- a quaternion
    removes that, at the cost of its own +/-q sign ambiguity. Since this is an
    ABSOLUTE orientation (no obvious canonical sign like a near-identity error
    would have), that ambiguity is resolved by continuity against the PREVIOUS
    tick's quaternion (env._prev_quat, re-seeded to _GOAL_QUAT each episode in
    ReachPoseEnv.reset -- not None, so the first tick's sign is deterministic
    too), so consecutive ticks never see a spurious sign flip.
    """
    quat = Rotation.from_euler("xyz", pose[3:6]).as_quat().astype(np.float32)
    if np.dot(quat, env._prev_quat) < 0:
        quat = -quat
    env._prev_quat = quat
    return quat


def assemble_state(env, structured) -> np.ndarray:
    """ReachPose state = the tool's CURRENT ABSOLUTE pose (chassis frame):
    position (3, meters) concatenated with a sign-continuous quaternion (4) --
    see _sign_continuous_quat for why a quaternion, not the raw Euler triple or
    a rotation vector. NOT a goal-relative error (contrast this task's earlier
    design, or ReachEnv's target-relative position) -- the goal is not part of
    the observation at all; see the module docstring. The env clips the
    position block to its configured state bounds (a box around
    GOAL_POSITION); the quaternion block needs no separate range."""
    pose = env.pose_feature(structured)   # chassis_T_gripper_tip, [x,y,z,rx,ry,rz]
    quat = _sign_continuous_quat(env, pose)
    return np.concatenate([pose[:3], quat]).astype(np.float32)


class ReachPoseEnv(MmtOnlineRlEnv):
    """Fixed-goal 6D pose reach task, self-contained (env config + reward +
    state/action assembly all in one place -- see module docstring)."""

    # RL hyperparameters — override the training script's built-in flag defaults;
    # explicit CLI flags still win. Same values as ReachEnv's (same class of
    # task -- kinematic loopback, no contact -- just 3 extra action dims),
    # INCLUDING critic_ensemble_size=10 with no subsampling (mine-all-10) --
    # ReachEnv's own proven-fast config. REDQ (critic_subsample_size=2) was
    # tried here on 2026-08-24 and measurably overestimated (predicted_qs hit
    # ~40-44 against a ~33.3 theoretical ceiling at discount=0.97) instead of
    # helping -- reverted back to match what's actually validated fast on this
    # setup, rather than PlaceEnv's high-UTD reasoning which doesn't transfer.
    hyperparams = dict(
        batch_size=256,
        # 20 (RLPD's own published UTD default for state-based tasks, Ball et
        # al. 2023 Table 1) -- up from the 10 used in all prior runs here, and
        # a deliberate reversal of an earlier cta_ratio=2 experiment (which
        # gave no clear signal either way -- see git history). RLPD's own
        # ablations (their Fig. 6/16) show higher UTD improving both sample
        # efficiency and stability WHEN paired with LayerNorm + large
        # ensembles, which this setup already has -- testing that claim here
        # rather than assuming a lower ratio was ever the right direction.
        cta_ratio=20,
        training_starts=1500,
        steps_per_update=50,
        max_steps=15_000,
        # Full ensemble, no REDQ subsampling (critic_subsample_size left at
        # its 0/None default) -- mine-all-10 for the target-Q min, the
        # deliberate choice to avoid overestimation. REDQ-style subsampling
        # (critic_subsample_size=2) was tried on 2026-08-24 and measurably
        # overestimated (predicted_qs ~40-44 against a ~33.3 ceiling at
        # discount=0.97) instead of helping -- not revisiting that.
        critic_ensemble_size=10,
        # target_entropy left at the library default (-action_dim/2 = -3.0,
        # omitted here). -6.0 was tried and stopped the temperature runaway
        # (0.03 -> 1.1+ seen at this default) but overcorrected into an
        # entropy collapse -- success rate fell from 46.67% to 3.85% as the
        # policy became too deterministic to explore its way out of a bad
        # behavior. Net conclusion across all variants tried so far: the
        # runaway is real but doesn't hurt this task's success rate (run 1
        # reached 90%+ despite it) -- accepting it here rather than trading
        # it for a worse failure mode.
        #
        # temperature_init=1.0 is RLPD's own published default (Ball et al.
        # 2023 Table 1) -- this codebase had been hardcoding 1e-2 (100x
        # lower) all along. The "temperature runaway" seen in run 1 (0.03 ->
        # 1.1+) ended almost exactly at this value, which reframes it: it may
        # have been the auto-tuner correcting an artificially-low init back
        # toward RLPD's normal operating point, not a pathological escape.
        # Starting here directly tests whether that removes the multi-hour
        # "climb" phase entirely rather than just relocating it.
        temperature_init=1.0,
    )
    # Pickled demo transitions for the demo buffer (fill after teleop demo collection).
    demo_paths: tuple[str, ...] = ()
    # Exposed as a class attr (not just a module constant) so callers that only have
    # the class -- e.g. tests/_common.py::print_env_setup(env, task) -- can read it
    # via getattr(task, "MAX_SPEED", None).
    MAX_SPEED = MAX_SPEED

    def __init__(
        self,
        arm: str = "right",
        fake_env: bool = False,
        zzk_api_client_path: str | None = None,
        robot_hostname: str = "localhost",
        robot_port: int = 8888,
        enable_compliance: bool = True,
        resume_signal_path: str | None = None,
        render_reward: bool = True,
    ):
        config = MmtEnvConfig(
            state_dim=7,                             # absolute EE pose: position (3) + sign-continuous quaternion (4)
            state_low=tuple(float(x) for x in (GOAL_POSITION - STATE_RANGE)) + (-1.0,) * 4,
            state_high=tuple(float(x) for x in (GOAL_POSITION + STATE_RANGE)) + (1.0,) * 4,
            arm_action_dim=6,                        # policy outputs full 6-DoF twist
            command_mode="velocity",                 # no contact expected for a pure reach
            gripper_control="fixed",                 # nothing to grasp; no gripper action
            arm=arm,
            control_hz=5.0,
            max_traj_length=100,
            arm_gripper_on_reset=False,               # nothing to grasp/release for a reach task
            reset_settle_seconds=1.0,
            posture_move_wait_seconds=5.0,           # wait for the arm to reach its reset
                                                      # posture via move_to_posture() -- see
                                                      # _reset_robot() below. No base motion
                                                      # per episode, so much quicker than a
                                                      # full reset_base_arm() (~25s incl.
                                                      # driving the base).
            # Reset target -- explicit, not the base class's PickEnv-tuned default
            # ("ptr_top_down" happens to already match, but state that intent
            # directly), which has no relationship to this task's
            # GOAL_POSITION/GOAL_ORIENTATION. reset_posture_name is read by BOTH
            # move_to_posture() (the lighter, arm-only PER-EPISODE reset -- see
            # _reset_robot()) and reset_base_arm() (the ONE-TIME base positioning
            # -- see reset_base_to_start()). reset_base_pose_named_frame is only
            # read by the latter (move_to_posture() never touches the base) --
            # its first stage's approach frame; reset_base_to_start() overrides
            # it to RESET_FINAL_BASE_FRAME for the second stage.
            reset_posture_name="ptr_top_down",
            reset_base_pose_named_frame=RESET_APPROACH_BASE_FRAME,
            # Chassis-frame safety box, centered on the gripper tip at each episode start. Must
            # be large enough to contain GOAL_POSITION relative to the reset pose, or the safety
            # latch trips before the policy ever reaches the goal.
            workspace_half_extent=(0.3, 0.3, 0.3),
            # random_base_reset stays OFF (default False): GOAL_POSITION/GOAL_ORIENTATION are
            # fixed points in the chassis frame, which is only fixed in the WORLD if the base
            # returns to the exact same home pose every episode. See GoalRegionReward's docstring.
            resume_signal_path=resume_signal_path,
            render_reward=render_reward,
        )
        logging.info(
            "[ReachPoseEnv] GOAL_POSITION (chassis frame, fixed) = %s m, "
            "GOAL_ORIENTATION = %s rad, GOAL_RADIUS = %s m, GOAL_ANGLE = %s rad",
            GOAL_POSITION.tolist(), GOAL_ORIENTATION.tolist(), GOAL_RADIUS, GOAL_ANGLE)
        super().__init__(
            config, fake_env=fake_env,
            reward_fn=GoalPoseRegionReward(
                arm=arm, goal_position=GOAL_POSITION, goal_orientation=GOAL_ORIENTATION,
                goal_radius=GOAL_RADIUS, goal_angle=GOAL_ANGLE),
            state_fn=assemble_state, action_fn=denormalize_action, intervene_fn=normalize_action,
            zzk_api_client_path=zzk_api_client_path,
            robot_hostname=robot_hostname, robot_port=robot_port,
            enable_compliance=enable_compliance,
        )
        # Previous tick's gripper-tip quaternion, for _sign_continuous_quat's
        # continuity check -- None only until the first reset() (always called
        # before any assemble_state()); re-seeded to _GOAL_QUAT every episode
        # in reset() (see _GOAL_QUAT for why not None).
        self._prev_quat: np.ndarray | None = None

    def _reset_robot(self) -> None:
        """ARM-ONLY reset via move_to_posture() -- no base motion, unlike the base
        class's default reset_base_arm() (full base+arm PtrTaskOnlineRl reset, ~25s
        here including driving the base). This task keeps the mobile base fixed
        for the whole PER-EPISODE loop (random_base_reset is off) -- the base is
        only ever driven ONCE, by :meth:`reset_base_to_start`, before that loop
        starts -- so a lighter, ~5s posture-only move (cfg.reset_posture_name /
        reset_velocity_fraction / reset_acceleration_fraction) is enough here.
        move_to_posture() goes through mmt_zebase's separate posture-move
        interface (send_posture_move_command / PlannedMoveTask), not
        PtrTaskOnlineRl/reset_base_arm() -- unaffected by, and already
        independent of, that task's arm_move_phases mechanism. Deliberately does
        NOT call _randomize_base() -- with no per-episode base-homing step,
        there's no known reference pose to jitter FROM, so randomizing the base
        would silently drift the world-frame meaning of the fixed chassis-frame
        GOAL_POSITION/GOAL_ORIENTATION across episodes (see the module
        docstring / this class's random_base_reset comment above).
        """
        cfg = self.cfg
        self.move_to_posture(
            cfg.reset_posture_name, velocity_fraction=cfg.reset_velocity_fraction,
            acceleration_fraction=cfg.reset_acceleration_fraction)
        time.sleep(max(0.0, cfg.reset_settle_seconds))

    def reset_base_to_start(self) -> None:
        """ONE-TIME setup: position the mobile base before starting the online RL
        loop -- NOT part of the per-episode reset() cycle (see _reset_robot(),
        which keeps the base fixed and uses the lighter move_to_posture()
        instead). Call this exactly once, before training starts (or whenever
        the base needs repositioning from scratch) -- calling it again mid-run
        would just needlessly redrive the base.

        Two stages via reset_base_arm() (the full PtrTaskOnlineRl reset, unlike
        move_to_posture()'s lighter posture-only path):
          1. A full base+arm move to cfg.reset_base_pose_named_frame
             (RESET_APPROACH_BASE_FRAME) + cfg.reset_posture_name -- a coarse
             approach.
          2. A base-only move to RESET_FINAL_BASE_FRAME -- a closer, final
             approach, with the arm left exactly where stage 1 put it.

        Same two-stage sequence PlaceEnv uses for its own one-time base
        positioning (see mmt_online_rl_place_env.py::
        PlaceEnv.reset_base_to_start()) -- this task's curriculum successor
        reuses the identical frames/posture, duplicated here rather than shared
        (see this module's docstring on being copied from ReachEnv rather than
        sharing code with it).

        Bracketed by the charger unplug/replug gates -- see
        MmtOnlineRlEnv._confirm_charger_unplugged()/_remind_charger_replugged().
        """
        self._confirm_charger_unplugged()
        self.reset_base_arm(reset_base=True, reset_arm=True)   # stage 1: cfg's own frame/posture
        self.reset_base_arm(                                    # stage 2: closer final approach
            reset_base_pose_named_frame=RESET_FINAL_BASE_FRAME,
            reset_base=True, reset_arm=False)
        self._remind_charger_replugged()

    # reset()/step() copied verbatim from ReachEnv (itself copied verbatim from
    # MmtOnlineRlEnv -- see that class's docstring: both raise NotImplementedError
    # there now, every task names its own explicitly). No behavioral change needed
    # for the pose variant -- reset already captures reset_ee_orientation/
    # reset_ee_position, which assemble_state doesn't even need (it uses the fixed
    # GOAL_POSITION/GOAL_ORIENTATION module constants instead).
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Return (obs, info) for a new episode.

        On hardware (``not fake_env``) this homes the arm to a repeatable posture
        and settles BEFORE the first read, so a force-based reward's baseline starts
        near zero. See :meth:`_reset_robot`.
        """
        self._gym_reset_seed(seed)
        self._t = 0
        self._prev_pose = None   # first step's twist is 0, then diffs against this
        self._prev_quat = _GOAL_QUAT.copy()   # seed _sign_continuous_quat's chain (see _GOAL_QUAT)
        if self._expert_control:
            logging.info("Safety latch cleared on reset — policy resumes next episode.")
        self._expert_control = False   # clear the safety latch for the new episode
        if not self.fake_env:
            self._reset_robot()

        # Poll the status FIRST (sets self._status, the raw reward input), but do NOT
        # build the flat state yet -- reset_ee_orientation/reset_ee_position and
        # reward_fn.reset() must update from this fresh status BEFORE state assembly.
        structured = self._poll_status()

        if not self.fake_env:
            self._reset_ee_orientation = (
                self.current_ee_pose()[3:self.cfg.pose_dim].astype(np.float32))
            self._reset_ee_position = self.current_ee_pose()[:3].astype(np.float32)
            if self.cfg.workspace_half_extent is not None:
                self._set_relative_workspace()   # box = current EE xyz ± half_extent
        if self.reward_fn is not None and self._status is not None:
            self.reward_fn.reset(self._status)

        flat = self.observation_space.sample() if self.fake_env else {
            "state": self._assemble_state(structured)}
        return flat, {}

    def step(self, action: np.ndarray):
        """Apply one normalized action; return (obs, reward, terminated, truncated, info)."""
        step_start = time.time()
        action = np.asarray(action, dtype=np.float32)

        twist = self._augment_twist(self._action_fn(self, action))
        command = self._twist_to_command(twist)
        if not self.fake_env:
            self._send_action(command, self._obs_timestamp, self.tcp)
        self._sleep_to_control_rate(step_start)

        flat = self._read_observation()

        reward = self.reward(self._status, command)
        terminated = self._compute_terminated(self._status)
        self._t += 1
        truncated = self._t >= self.cfg.max_traj_length

        info: dict = {}
        # Server-side intervention: teleop is arbitrated by the ZZK server. When the
        # status flags policy_interrupted, recover the human's action from the status's
        # executed_parts_reference_motions teleop-sourced samples (via normalize_action,
        # normalized to the policy's [-1,1]) and surface it as info["intervene_action"],
        # so the actor overrides the stored action and routes this transition to the
        # demo buffer.
        if (self._intervene_fn is not None and self._status is not None
                and self._status.get("policy_interrupted")):
            a = self._intervene_fn(self, self._status)
            if a is not None:
                info["intervene_action"] = np.asarray(a, dtype=np.float32)
        return flat, reward, terminated, truncated, info
