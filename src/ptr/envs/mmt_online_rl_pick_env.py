#!/usr/bin/env python3
"""PickEnv — MmtOnlineRlEnv specialized for the fixed-gripper picking task.

Merges what used to be ``config/pick_config.py`` (env config values,
``assemble_state``, ``denormalize_action``, ``normalize_action``, ``make_reward``,
``hyperparams``, ``demo_paths``) directly into this task-specific subclass, per
``MmtOnlineRlEnv``'s "task extension interface": ``reset()``/``step()`` are copied
verbatim from the base class (which raises ``NotImplementedError`` for both -- see
its class docstring) -- pick needs no different reset()/step() ORCHESTRATION from
the base's default, only different config VALUES (arm_gripper_on_reset,
estimate_object_pose_on_reset -- both already flag/hook-driven in the shared base,
see _reset_robot()/_reset_object_pose_hook()), so no override of either is needed.

State (per MmtEnvConfig): relative EE position only (pose − object), no
twist/gripper/F-T — same shape as ``ReachEnv`` (envs/mmt_online_rl_reach_env.py).
Fixed (contact/magnetic) gripper -> arm-only 6-DoF action space collapsed to 3D
translation, plain SAC. F/T is not part of the policy state; it is read only by
the reward for grasp-success gating — see ``assemble_state()``.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from src.ptr.config import pick_config
from src.ptr.config.robot_config import TELEOP_MAX_TRANSLATION_VELOCITY
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv
from src.ptr.rewards.pick.pick_success_classifier_state import PickSuccessClassifier

# active_command_source / executed_parts_reference_motions[i]["source"] enum, per
# zzk_api_client.py::_extract_executed_parts_reference_motions (0=unknown, 1=policy).
TELEOP_SOURCE = 2

# Fallback object position in the chassis frame, used only until the first
# on-demand pose estimate lands (env.object_position is None) or if an estimate
# ever fails to find the part -- see MmtEnvConfig.estimate_object_pose_on_reset and
# MmtOnlineRlEnv._estimate_object_pose(). The state is the tool position RELATIVE
# to whichever of the two is in effect.
OBJECT_POSITION = np.array([0.0, 0.0, 0.0], dtype=np.float32)

# Reachable pick box around the object (meters, per axis): the policy is assumed to
# start within this range of the object, and the state is clipped to it by the env.
# Matches ReachEnv's STATE_RANGE (mmt_online_rl_reach_env.py) for consistency
# between the two tasks.
STATE_RANGE = 0.3

# Maximal end-effector speed (m/s, per axis) the normalized [-1,1] action maps to.
# Use the SpaceMouse teleop arm limit so the policy's authority matches teleop/demos.
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY   # 0.125 * 0.2 = 0.025 m/s

# Per-axis contact force/torque safety limit (N / N*m) -- PLACEHOLDER values, not yet
# derived from the ATI transducer's actual rated range; refine before hardware use.
# Componentwise (|Fx|,|Fy|,|Fz| and |Tx|,|Ty|,|Tz| each independently), NOT a combined
# norm: trips on a large reading on a single axis even if the others are small. See
# PickEnv._exceeds_force_torque_limits(). Tried here first (task-specific); promote
# into MmtEnvConfig/_is_safe() once validated against the real robot.
MAX_FORCE_N = 30.0
MAX_TORQUE_NM = 15.0


def denormalize_action(env, action) -> np.ndarray:
    """Map the normalized policy action [-1,1] to a physical end-effector TWIST
    (linear velocity, m/s) over the dims the policy controls — here the 3 translation
    axes. This is MODE-AGNOSTIC: the env augments it to a full 6-DoF twist (zero
    angular velocity, so the tool does not spin), then either sends it straight as a
    twist (velocity mode -> admittance/compliant control) or integrates it to an
    absolute pose (position mode). Compliance F/T targets are appended by the env when
    ``enable_compliance`` is set.

    Returns the (arm_action_dim,) linear-velocity vector; the tool moves at
    ``action * MAX_SPEED`` m/s (i.e. ``action * MAX_SPEED / control_hz`` per tick).

    NOTE: returning a POSE here while command_mode="velocity" would ship the absolute
    orientation as an ANGULAR VELOCITY through send_command -> a fast EE spin. Keep this
    a twist; the env owns the twist->pose mapping for position mode."""
    return (np.clip(np.asarray(action, np.float32), -1.0, 1.0) * MAX_SPEED).astype(np.float32)


def normalize_action(env, status):
    """Inverse of denormalize_action for SERVER-SIDE interventions: recover the human's
    linear-velocity action from the ZZK server's executed-action feedback, mapped back
    to the policy's [-1,1].

    Reads status["executed_parts_reference_motions"] — a ring buffer, oldest first, of
    samples each tagged with a "source" (TELEOP_SOURCE for teleop) and, per part, an
    applied "chassis_V_tcp" twist when velocity_command_valid (see
    zzk_api_client.py::_extract_executed_parts_reference_motions). Averages the linear
    part of chassis_V_tcp over the teleop-sourced samples for this arm since the last
    observation — mirrors the F/T buffer-mean pattern in ft_feature(mode="mean").
    Returns None if no teleop-sourced sample with a valid velocity command is present
    (no intervention this step).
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
            velocities.append(np.asarray(v, np.float32)[:3])   # linear part only
    if not velocities:
        return None
    v_mean = np.mean(velocities, axis=0)
    return np.clip(v_mean / MAX_SPEED, -1.0, 1.0).astype(np.float32)   # (3,) normalized


def assemble_state(env, structured) -> np.ndarray:
    """Picking state (v1) = tool POSITION relative to the object, in the object
    frame (chassis-aligned). The env clips it to [-STATE_RANGE, STATE_RANGE] per axis.

    The object position is env.object_position (the live estimate from the last
    reset's _estimate_object_pose(), chassis frame) when available, falling back to
    the fixed OBJECT_POSITION otherwise (fake_env, loopback without estimation
    enabled, or before the first successful estimate).

    F/T is NOT in the policy state here — it is used only by the reward for grasp
    success. (Add pose orientation / gripper / F/T back into the state later if the
    reaching policy needs them.)
    """
    object_position = (env.object_position if env.object_position is not None
                       else OBJECT_POSITION)
    ee_pos = env.pose_feature(structured)[:3]          # chassis_T_gripper_tip position (m)
    return (ee_pos - object_position).astype(np.float32)  # (3,) -> env clips to state bounds


class PickEnv(MmtOnlineRlEnv):
    """Fixed-gripper picking task, self-contained (env config + reward + state/action
    assembly all in one place -- see module docstring)."""

    # RL hyperparameters — override the training script's built-in flag defaults;
    # explicit CLI flags still win. (hil-serl DefaultTrainingConfig values.)
    hyperparams = dict(
        batch_size=256,
        cta_ratio=2,
        training_starts=100,
        steps_per_update=50,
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
        # Force-based safety (see step()) reads off the tared wrench -- have the expert
        # zero the F/T sensor (no load/contact on the gripper) BEFORE anything else, so
        # every reading for the rest of this run has a valid, known-zero baseline.
        if not fake_env:
            print(
                "\n" + "=" * 72 +
                "\n  Please TARE the force/torque sensor now (gripper unloaded, no "
                "contact)."
                "\n" + "=" * 72)
            while input("F/T sensor tared? type 'yes' to continue: ").strip().lower() != "yes":
                pass

        config = MmtEnvConfig(
            state_dim=3,                             # relative EE position [x, y, z]
            state_low=(-STATE_RANGE,) * 3,
            state_high=(STATE_RANGE,) * 3,
            arm_action_dim=3,                        # policy outputs 3D translation -> linear velocity (xyz)
            command_mode="velocity",                 # -> send_command() (reference TWIST to the
                                                     #    admittance controller)
            gripper_control="fixed",                 # contact/magnetic grasp; no gripper action
            arm=arm,
            control_hz=5.0,
            max_traj_length=100,
            # Reset target -- explicit (not just inherited defaults, matching this
            # codebase's "name it, don't inherit it silently" convention -- see
            # ReachEnv's identical choice). reset_posture_name/
            # reset_base_pose_named_frame are read by BOTH reset_base_arm() (the
            # ONE-TIME full base+arm home to pick_init/ptr_top_down -- see
            # reset_base_to_start()) and move_to_posture() (the lighter,
            # arm-only PER-EPISODE reset -- see _reset_robot(); it only reads
            # reset_posture_name, since it never touches the base).
            reset_posture_name="ptr_top_down",
            reset_base_pose_named_frame="pick_init",
            posture_move_wait_seconds=5.0,           # wait for the arm to reach its reset
                                                     # posture via move_to_posture() each
                                                     # episode -- much quicker than a full
                                                     # reset_base_arm() (no base motion).
            # reset(): release + re-arm the magnet (drop any held object, ready for the
            # next grasp), then settle -- see MmtOnlineRlEnv._reset_robot()'s inline
            # gripper block, gated on this flag.
            arm_gripper_on_reset=True,
            gripper_engage_position=0.0,             # magnet ON ~= 0 (virtual-joint min)
            reset_settle_seconds=1.0,
            # Trigger MmtOnlineRlEnv._reset_object_pose_hook() after base randomization,
            # replacing the fixed OBJECT_POSITION stand-in with a live estimate.
            estimate_object_pose_on_reset=True,
            # Chassis-frame safety box, centered on the gripper tip at each episode start:
            # reset() sets workspace_lo/hi = current_ee_xyz ± workspace_half_extent. A 0.3 m
            # half-extent per axis keeps the arm within reach of its start pose.
            # TODO[mmt-zebase]: set max_force_n before hardware (safety).
            workspace_half_extent=(0.3, 0.3, 0.3),
            resume_signal_path=resume_signal_path,
            # Live reward viz (see envs/mmt_online_rl_env.py + rewards/reward_ipc.py +
            # tests/reward_viewer_while_learning.py) -- ON by default: watching the
            # reward while training runs is cheap (never blocks the control loop) and
            # useful by default, not something to opt into per run.
            render_reward=render_reward,
        )
        logging.info("[PickEnv] fallback OBJECT_POSITION (chassis frame) = %s m "
                     "(used only until the first live pose estimate lands)",
                     OBJECT_POSITION.tolist())
        super().__init__(
            config, fake_env=fake_env,
            # Grasp-success reward: vertical F/T (payload weight) gated on
            # gripper-closed. Episode success (termination) requires a SUSTAINED
            # grasp (see pick_config.PickRewardConfig.success_prob_threshold/
            # success_window) -- a momentary force spike does not count. All
            # tuning lives in src/ptr/config/pick_config.py -- the SAME dataclass
            # tests/1test_success_reward.py builds its reward from, so a
            # real-robot reading there lines up with what PickEnv actually uses.
            reward_fn=PickSuccessClassifier(
                arm=arm,
                frame=pick_config.DEFAULT.frame,
                gripper_detector=pick_config.build_gripper_detector(pick_config.DEFAULT),
                force_threshold=pick_config.DEFAULT.force_threshold,
                force_scale=pick_config.DEFAULT.force_scale,
                success_prob_threshold=pick_config.DEFAULT.success_prob_threshold,
                success_window=pick_config.DEFAULT.success_window,
            ),
            state_fn=assemble_state, action_fn=denormalize_action, intervene_fn=normalize_action,
            zzk_api_client_path=zzk_api_client_path,
            robot_hostname=robot_hostname, robot_port=robot_port,
            enable_compliance=enable_compliance,
        )
        # _within_state_range()'s safe-state-space box is centered on the robot's
        # ACTUAL end-effector pose read HERE, at construction -- BEFORE any
        # reset()/_reset_robot() homing motion runs -- and is never recomputed
        # again (not even on the first reset()): _reset_ee_position/
        # _reset_ee_orientation are set exactly once, right now, and every
        # later reset() leaves them untouched.
        if not self.fake_env:
            self._poll_status()
            self._reset_ee_orientation = (
                self.current_ee_pose()[3:self.cfg.pose_dim].astype(np.float32))
            self._reset_ee_position = self.current_ee_pose()[:3].astype(np.float32)

    def _reset_robot(self) -> None:
        """PICK-SPECIFIC PER-EPISODE reset, overriding MmtOnlineRlEnv's default --
        ARM-ONLY (the mobile base is fixed for the whole run once positioned --
        see reset_base_to_start(), called ONCE before training starts, NOT from
        here): release the gripper BEFORE moving (drop any held/failed object
        clear of the arm before it swings through the posture move + base
        randomization), THEN move to cfg.reset_posture_name via the lighter
        move_to_posture() (not the full reset_base_arm() -- no base motion
        needed since the base already stays put) + randomize, THEN estimate
        the object pose, THEN re-engage (close) the gripper so the episode
        starts armed and ready to grasp. This is exactly the "gripper actions
        interleaved with movement" case MmtOnlineRlEnv._reset_robot()'s docstring
        calls out as needing a wholesale override rather than a fixed hook slot.
        """
        cfg = self.cfg
        if cfg.arm_gripper_on_reset:
            self._set_gripper(cfg.gripper_release_position)   # drop any held object BEFORE moving
            print(f"Gripper released for {cfg.gripper_release_seconds:.1f}s to drop any held object...")
            time.sleep(max(0.0, cfg.gripper_release_seconds))

        self.move_to_posture(
            cfg.reset_posture_name, velocity_fraction=cfg.reset_velocity_fraction,
            acceleration_fraction=cfg.reset_acceleration_fraction)
        self._randomize_base()
        self._reset_object_pose_hook()

        if cfg.arm_gripper_on_reset:
            self._set_gripper(cfg.gripper_engage_position)    # re-arm for the next grasp
            print("Gripper re-armed (magnet ON) for the next grasp.")
        time.sleep(max(0.0, cfg.reset_settle_seconds))

    def reset_base_to_start(self) -> None:
        """ONE-TIME setup: position the mobile base + arm before starting the
        online RL loop -- NOT part of the per-episode reset() cycle (see
        _reset_robot(), which is arm-only and keeps the base fixed, using the
        lighter move_to_posture() instead). Call this exactly once, before
        training starts (or whenever the base needs repositioning from
        scratch) -- calling it again mid-run would just needlessly redrive the
        base.

        A single full base+arm move to cfg.reset_base_pose_named_frame
        (pick_init) + cfg.reset_posture_name (ptr_top_down) via
        reset_base_arm() -- unlike ReachPoseEnv/PlaceEnv's two-stage version,
        pick_init doesn't need a separate coarse-approach frame first, so one
        call is enough here. Bracketed by the charger unplug/replug gates --
        see MmtOnlineRlEnv._confirm_charger_unplugged()/
        _remind_charger_replugged().
        """
        self._confirm_charger_unplugged()
        self.reset_base_arm(reset_base=True, reset_arm=True)
        self._remind_charger_replugged()

    # reset()/step() copied verbatim from MmtOnlineRlEnv (see its class docstring --
    # both raise NotImplementedError there now; every task names its own explicitly).
    # The ONLY change from the base's version: super().reset(seed=seed) ->
    # self._gym_reset_seed(seed) (see that method's docstring for why).
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Return (obs, info) for a new episode.

        On hardware (``not fake_env``) this homes the arm to a repeatable posture,
        re-arms the gripper, and settles BEFORE the first read, so the F/T-based
        reward's baseline starts near zero. See :meth:`_reset_robot`.

        F/T is already tared server-side (the ZZK status exposes the *tared* wrench),
        and PickSuccessClassifier additionally subtracts this per-episode baseline —
        so a dedicated re-tare command is not required.
        """
        self._gym_reset_seed(seed)
        self._t = 0
        self._prev_pose = None   # first step's twist is 0, then diffs against this
        if self._expert_control:
            logging.info("Safety latch cleared on reset — policy resumes next episode.")
        self._expert_control = False   # clear the safety latch for the new episode
        if not self.fake_env:
            self._reset_robot()

        # Poll the status FIRST (sets self._status, the raw reward input), but do NOT
        # build the flat state yet -- reward_fn.reset() must update from this fresh
        # status BEFORE state assembly, since assemble_state reads env.object_position,
        # set during _reset_robot()'s object-pose hook, which already ran above. NOTE:
        # unlike the base class, this does NOT also refresh reset_ee_orientation/
        # reset_ee_position here -- those were captured once, in __init__, from the
        # robot's pose BEFORE any reset ever ran, and _within_state_range()'s box
        # stays centered there for the whole run (see __init__).
        structured = self._poll_status()

        if not self.fake_env:
            if self.cfg.workspace_half_extent is not None:
                self._set_relative_workspace()   # box = current EE xyz ± half_extent
        if self.reward_fn is not None and self._status is not None:
            self.reward_fn.reset(self._status)   # captures the F/T baseline post-settle

        flat = self.observation_space.sample() if self.fake_env else {
            "state": self._assemble_state(structured)}
        return flat, {}

    def _within_state_range(self, twist: np.ndarray) -> bool:
        """True iff the EE position PREDICTED after this step (current pos + linear
        twist * dt) stays within the ±STATE_RANGE box centered on the
        CONSTRUCTION-TIME EE position (self._reset_ee_position, captured once in
        __init__ from the robot's pose BEFORE any reset ever ran -- NOT re-centered
        on any later reset) -- the same box assemble_state's relative position is
        clipped to, just centered on the EE instead of the object. This is
        deliberately separate from MmtOnlineRlEnv._is_safe() (workspace/force + expert
        takeover): out-of-range here just zeroes THIS step's twist (see step()), no
        latch, no expert control, policy resumes next step."""
        v = np.asarray(twist, np.float32)[:3]
        pos = self.current_ee_pose()[:3] + v * self.control_period
        return bool(np.all(np.abs(pos - self._reset_ee_position) <= STATE_RANGE))

    def _exceeds_force_torque_limits(self, status: dict) -> bool:
        """True iff any per-axis |force|/|torque| component exceeds MAX_FORCE_N /
        MAX_TORQUE_NM: the MAX absolute value over the 200 Hz wrench_buffer samples
        since the last read (catches a brief spike a single end-of-step sample would
        miss), falling back to the single latest sample when no buffer is exposed for
        this arm. Sets self._safety_reason (shared with _is_safe()) on trip.

        Raw SENSOR frame throughout (the buffer is only ever exposed in that frame --
        see ft_feature's docstring), deliberately using the "wrench" key (not
        "wrench_at_gripper_tip_in_chassis") for the single-sample fallback too, so both
        paths check the same physical axes. Unlike a combined ||F||/||T|| norm, a
        per-axis check is NOT frame-invariant -- mixing frames between the two paths
        would silently change what each axis limit means.
        """
        buf = status.get(f"{self.arm}_arm_wrench_buffer")
        if buf is not None:
            b = np.asarray(buf, np.float32).reshape(-1, 6)
            if b.shape[0] == 0:
                return False
            extremes = np.abs(b).max(axis=0)
        else:
            arr = status.get("wrench")   # raw sensor-frame single sample, (2,6)
            if arr is None:
                return False
            w = np.asarray(arr, np.float32).reshape(-1, 6)
            row = w[0 if self.arm == "left" else 1] if w.shape[0] == 2 else w[-1]
            extremes = np.abs(row)

        if np.any(extremes[:3] > MAX_FORCE_N) or np.any(extremes[3:] > MAX_TORQUE_NM):
            self._safety_reason = (
                f"force/torque: [Fx,Fy,Fz,Tx,Ty,Tz]={np.round(extremes, 2).tolist()} "
                f"exceeds {MAX_FORCE_N}N / {MAX_TORQUE_NM}N*m per-axis limit")
            return True
        return False

    def step(self, action: np.ndarray):
        """Apply one normalized action; return (obs, reward, terminated, truncated, info)."""
        step_start = time.time()
        action = np.asarray(action, dtype=np.float32)

        twist = self._augment_twist(self._action_fn(self, action))

        # Safety latch (harder check): workspace (cfg.workspace_lo/hi, 0.3 m box, via
        # MmtOnlineRlEnv._is_safe()) or a per-axis force/torque spike (MAX_FORCE_N /
        # MAX_TORQUE_NM, MAX over the wrench_buffer since the last read -- see
        # _exceeds_force_torque_limits(), tried here in PickEnv first) STOPS the
        # policy for the rest of the episode; only the expert can move the arm from
        # here. Distinct from _within_state_range() below: this does not clear until
        # reset() (or an explicit cfg.resume_signal_path touch).
        if not self.fake_env:
            if not self._expert_control:
                if not self._is_safe(twist, self._status) or (
                        self._status is not None
                        and self._exceeds_force_torque_limits(self._status)):
                    self._enter_expert_control()
            elif self.cfg.resume_signal_path:
                self._maybe_resume_from_expert()

        if self._expert_control:
            twist = np.zeros(6, np.float32)
        elif not self.fake_env and not self._within_state_range(twist):
            twist = np.zeros(6, np.float32)   # would leave the ±STATE_RANGE box -> zero this step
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
        # Safety-latch state: tells the actor the policy is stopped (expert owns the
        # episode). A pure hold (latched, no expert action) is not a policy transition
        # -- see transition_routing.classify_transition(), which routes this to "skip".
        if self._expert_control:
            info["expert_control"] = True
            if self._safety_reason is not None:
                info["safety_reason"] = self._safety_reason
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
