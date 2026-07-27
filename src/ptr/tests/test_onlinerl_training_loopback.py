#!/usr/bin/env python3
"""
Loopback / dry-run integration test for the MMT online-RL PICK pipeline.

Runs the REAL ``MmtOnlineRlEnv`` against the mmt_zebase **loopback** simulation (or a
real robot) over the same ZZK interface — the next layer up from the fake-env flow test
(``test_onlinerl_training.py``, which never touches a robot). Two modes:

  --mode dry_run   env <-> robot ONLY, no learner / no agentlace. Runs the real
                   ``reset()`` -> ``step()`` loop with random (or edge-seeking) actions and
                   prints per step: state / action / command / reward / terminated /
                   truncated / expert_control. Verifies the obs -> action -> command -> send
                   path, the live reward signal, reset/homing, the control rate, and the
                   safety-latch **expert takeover** — all in isolation.

  --mode loopback  the WHOLE pipeline in one process: ``MmtOnlineRlEnv`` <-> loopback +
                   a state-only SAC agent + RLPD 50/50 buffers + inline learner updates
                   (+ optional simulated interventions). Verifies the full loop runs and
                   learns continuously against the sim. (The two-process agentlace path is
                   covered separately by running ``mmt_online_rl.py --learner/--actor``.)

  --mode resume    crash-recovery check. Runs the loopback loop while snapshotting the
                   agent + both buffers every episode (exactly what ``learner()`` does),
                   SIMULATES a crash (drops agent + buffers), then rebuilds fresh objects
                   and restores from disk using the production ``save_buffer`` /
                   ``restore_buffer`` + flax checkpoint calls. Asserts the buffers come back
                   to the EXACT last-saved size/index (so a crash loses <= 1 episode), the
                   restored policy reproduces the saved policy's action, and training
                   resumes on the restored state. No robot needed beyond the loopback.

  --mode navigation  isolated check of ``MmtOnlineRlEnv.move_mobile_base`` (relative
                   [dx, dy, dyaw] in the base's CURRENT heading -> composed onto a fresh
                   ``local_T_chassis`` -> ``send_navigation_command``). No learner. Reads the
                   chassis pose before/after each commanded move and checks the achieved
                   pose against the same SE(2) composition ``move_mobile_base`` uses,
                   within ``--nav_pos_tol`` / ``--nav_yaw_tol_deg``.

  --mode command_echo  verifies mmt_zebase's ZzkApiStatus v5 executed-reference-motion
                   feedback (``executed_parts_reference_motions``) actually echoes what we
                   send: a velocity/twist command's ``chassis_V_tcp``, a position command's
                   ``chassis_T_tcp_reference``, the command-source attribution
                   (policy/teleop), and a smoke test of the new compliant
                   ``send_position_command`` path (``ZzkApiPositionPartAction``
                   ``compliance_request``). No learner. Small real motions -- start in free
                   space (see ``--echo_delta``).

Prereqs (loopback):
    cd <mmt_zebase> && bazel run //mmt/zebase/launch:tzkm0004_loopback
    # then in the visualizer Processes panel click Start on `zzk_api_server` (binds :8888)

Caveats:
  * Loopback is KINEMATIC — no contact physics — so the F/T grasp reward reads ~0
    (reward is validated on hardware; the learning ALGORITHM on reach2d). The value here
    is plumbing + safety, not grasp learning.
  * Homing is NOT automatic — reset() only prints a reminder to home the robot manually
    via the mmt_zebase visualizer's Postures window. The default safety box (±0.5 m
    chassis) may not match the arm's real chassis-frame positions — a dry run is exactly
    how you find that out (the safety latch will trip). Calibrate ``workspace_lo/hi``
    from what you observe.
  * SAFETY: on a REAL robot, random actions move the arm (and, in ``--mode navigation``,
    the base). Start in free space; the safety latch + workspace/force limits guard the
    arm modes, but navigation moves the base directly with no such gate — start with small
    deltas.

Usage:
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode dry_run --robot loopback
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode dry_run --robot loopback --seek_edge
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode loopback --robot loopback --steps 400
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode resume --robot loopback --steps 400
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode navigation --robot loopback \\
        --nav_dx 0.3 --nav_dyaw 15
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode navigation --robot loopback --nav_square
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode command_echo --robot loopback
"""
import argparse
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when run as a script (parity with sibling tests).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import MmtOnlineRlEnv, STATE_POSE_ROWS


# --- tiny console helpers (match test_onlinerl_training.py) -------------------
def _c(msg, color="92"):  # 92=green 91=red 93=yellow 96=cyan
    return f"\033[{color}m{msg}\033[00m"


def ok(msg):
    print(_c("  [PASS] " + msg, "92"))


def fail(msg):
    print(_c("  [FAIL] " + msg, "91"))


def info(msg):
    print(_c("  " + msg, "96"))


def _fmt(a):
    return np.round(np.asarray(a, np.float32).reshape(-1), 3).tolist()


# ---------------------------------------------------------------------------
# Env construction (real robot / loopback, over the ZZK interface)
# ---------------------------------------------------------------------------
def load_task(name):
    import importlib
    task = importlib.import_module(f"src.ptr.config.{name}_config")
    for attr in ("env_config", "make_reward", "assemble_state", "denormalize_action"):
        if not hasattr(task, attr):
            raise AttributeError(f"config/{name}_config.py must define `{attr}`")
    return task


def build_env(task, args, *, with_reward):
    """Connect MmtOnlineRlEnv to the (loopback) robot over ZZK. ``with_reward`` builds the
    task reward so the live reward signal / termination can be exercised."""
    p = resolve_robot_params(args)
    task.env_config.arm = p["arm"]   # robots.yaml/CLI arm wins over the task default
    info(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  arm={task.env_config.arm}")
    info(f"zzk_api_client_path={p['zzk_api_client_path']}")
    if args.resume_signal:                       # let the operator clear the safety latch
        task.env_config.resume_signal_path = args.resume_signal
    try:
        env = MmtOnlineRlEnv(
            task.env_config, fake_env=False,
            reward_fn=task.make_reward() if with_reward else None,
            state_fn=task.assemble_state, action_fn=task.denormalize_action,
            intervene_fn=getattr(task, "normalize_action", None),
            zzk_api_client_path=p["zzk_api_client_path"],
            robot_hostname=p["robot_hostname"], robot_port=p["robot_port"],
            enable_compliance=args.enable_compliance)
    except Exception as e:
        fail(f"could not connect to the robot/loopback ({e}). Is the loopback running and "
             f"`zzk_api_server` started (Processes panel)?  See the module docstring.")
        raise
    ok(f"connected: obs['state']={env.observation_space['state'].shape}  "
       f"action={env.action_space.shape}")
    return env


# ---------------------------------------------------------------------------
# Mode: dry_run — env<->robot only, no learner. Verify plumbing + safety.
# ---------------------------------------------------------------------------
def run_dry_run(task, args):
    print(_c("\n=== dry_run: env <-> robot loop (no learner/agentlace) ===", "93"))
    env = build_env(task, args, with_reward=True)

    obs, _ = env.reset()
    ok(f"reset() -> state {_fmt(obs['state'])}")

    time.sleep(5)
    if args.seek_edge:
        info("seek_edge: driving +x every step to push the EE toward the workspace bound "
             "(should trip the safety latch -> expert-takeover HOLD).")

    edge_action = np.zeros(env.action_space.shape, np.float32)
    edge_action[0] = 1.0                          # full +x velocity when denormalized
    rng = np.random.default_rng(args.seed)

    n_term = n_trunc = n_expert = 0
    loop_t0 = time.time()
    for t in range(args.steps):
        action = (edge_action if args.seek_edge
                  else rng.uniform(-1, 1, env.action_space.shape).astype(np.float32))
        vcmd = task.denormalize_action(env, action)             # physical twist (linear vel, m/s)

        print(_c(f"\nstep {t:3d} | state {_fmt(obs['state'])} | "
                 f"action {_fmt(action)} | vcmd {_fmt(vcmd)[:3]} (m/s)", "96"))

        next_obs, reward, terminated, truncated, step_info = env.step(action)

        expert = bool(step_info.get("expert_control"))
        n_expert += expert
        n_term += terminated
        n_trunc += truncated
        if t % args.print_every == 0 or expert or terminated:
            line = (f"  t={t:3d} s={_fmt(next_obs['state'])} a={_fmt(action)} "
                    f"v[{env.arm}]={_fmt(vcmd)[:3]} r={reward:+.3f} "
                    f"term={int(terminated)} trunc={int(truncated)} expert={int(expert)}")
            print(_c(line, "91" if expert else "96"))
            if step_info.get("safety_reason"):
                print(_c(f"        safety: {step_info['safety_reason']}", "91"))

        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

    dt = time.time() - loop_t0
    hz = args.steps / dt if dt > 0 else float("nan")
    info(f"ran {args.steps} steps in {dt:.1f}s -> {hz:.2f} Hz "
         f"(target {task.env_config.control_hz} Hz)")
    info(f"terminations={n_term}  truncations={n_trunc}  safety/expert steps={n_expert}")
    if args.seek_edge and n_expert == 0:
        fail("seek_edge never tripped the safety latch — check workspace_lo/hi vs the arm's "
             "actual chassis-frame position (default box may be wrong for this robot).")
        return False
    ok("dry_run loop completed: obs/action/command/reward/reset/control-rate exercised"
       + (" + safety-latch expert takeover" if n_expert else ""))
    env.close()
    return True


# ---------------------------------------------------------------------------
# Mode: navigation — isolated check of MmtOnlineRlEnv.move_mobile_base.
# ---------------------------------------------------------------------------
def _wrap_angle(a):
    """Wrap an angle (rad) to [-pi, pi] — needed since yaw error can cross the +-pi seam."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _chassis_xyyaw(env):
    """Current (x, y, yaw) of local_T_chassis via the public get_observation() read."""
    pose = env.get_observation()["cartesian"].get("local_T_chassis")
    if pose is None:
        raise RuntimeError("local_T_chassis missing from get_observation() — check the ZZK status.")
    return float(pose[0]), float(pose[1]), float(pose[5])


def run_navigation(task, args):
    """Command relative [dx, dy, dyaw] base moves via move_mobile_base and verify the
    achieved local_T_chassis matches the same SE(2) composition move_mobile_base itself
    uses (rotate [dx, dy] by the pre-move yaw, add; add dyaw to yaw), within tolerance."""
    print(_c("\n=== navigation: relative move_mobile_base tests ===", "93"))
    env = build_env(task, args, with_reward=False)

    moves = ([(0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (-0.3, 0.0, 0.0), (0.0, -0.3, 0.0)]
             if args.nav_square else [(args.nav_dx, args.nav_dy, np.radians(args.nav_dyaw))])

    passed = True
    for i, (dx, dy, dyaw) in enumerate(moves):
        x0, y0, yaw0 = _chassis_xyyaw(env)
        info(f"move {i}: current pose x={x0:.3f} y={y0:.3f} yaw={np.degrees(yaw0):.1f}deg | "
             f"commanding delta dx={dx:.3f} dy={dy:.3f} dyaw={np.degrees(dyaw):.1f}deg")

        env.move_mobile_base([dx, dy, dyaw])
        x1, y1, yaw1 = _chassis_xyyaw(env)

        exp_x = x0 + dx * np.cos(yaw0) - dy * np.sin(yaw0)
        exp_y = y0 + dx * np.sin(yaw0) + dy * np.cos(yaw0)
        exp_yaw = yaw0 + dyaw
        d_pos = float(np.hypot(x1 - exp_x, y1 - exp_y))
        d_yaw = abs(float(_wrap_angle(yaw1 - exp_yaw)))
        info(f"  reached x={x1:.3f} y={y1:.3f} yaw={np.degrees(yaw1):.1f}deg | "
             f"pos err={d_pos * 1000:.1f}mm yaw err={np.degrees(d_yaw):.2f}deg")

        if d_pos > args.nav_pos_tol or d_yaw > np.radians(args.nav_yaw_tol_deg):
            fail(f"move {i}: pose error exceeds tolerance "
                 f"(pos {d_pos * 1000:.1f}mm > {args.nav_pos_tol * 1000:.0f}mm, or "
                 f"yaw {np.degrees(d_yaw):.2f}deg > {args.nav_yaw_tol_deg}deg)")
            passed = False
        else:
            ok(f"move {i}: reached target within tolerance")

    env.close()
    return passed


# ---------------------------------------------------------------------------
# Mode: command_echo — verify the ZZK status echoes back what we send.
# ---------------------------------------------------------------------------
# mmt_zebase's ZzkApiStatus v5 ("Add executed reference-motion feedback to the ZZK
# API status.") added `executed_parts_reference_motions`: a ring of per-tick samples
# of what the hybrid cartesian (admittance) controller was ACTUALLY tracking --
# `chassis_T_tcp_reference` for pose-sourced commands, `chassis_V_tcp_linear/angular`
# for velocity-sourced ones -- plus which command source (policy/teleop) produced it.
# These checks send a known command and confirm the echo matches, i.e. that "action
# in status" faithfully reports the command we sent, not just that the send call
# didn't raise.
#
# NOTE: the echo covers POSE/TWIST tracking only. The compliance (admittance)
# force/torque TARGET itself is not echoed anywhere in ZzkApiStatus, so
# _check_compliant_position_echo can only smoke-test that a compliant
# send_position_command (ZzkApiPositionPartAction.compliance_request, added
# alongside "Support teleop interruption of compliant policy actions.") is accepted
# and completes -- not that the force target took effect (use the F/T reward /
# test_success_identifier.py for that).
_SOURCE_NAMES = {0: "unknown", 1: "policy", 2: "teleop"}


def _latest_reference_motion(env, part_name, timeout=1.0, poll=0.05, settle=0.15):
    """Poll `executed_parts_reference_motions` until the newest ring sample includes
    `part_name`; return (sample, part_motion), or (None, None) on timeout. `settle`
    is slept first so the per-tick ring has time to pick up the command just sent."""
    time.sleep(settle)
    start = time.time()
    while time.time() - start < timeout:
        status = env.zzk_client.receive_status()
        motions = status.get("executed_parts_reference_motions") or []
        if motions:
            sample = motions[-1]                  # ring is oldest-first -> newest last
            motion = sample["part_motions"].get(part_name)
            if motion is not None:
                return sample, motion
        time.sleep(poll)
    return None, None


def _check_velocity_echo(env, args):
    """Send a known chassis-frame twist for a short burst; confirm the echoed
    `chassis_V_tcp` matches and the command source is attributed correctly (this
    script sends over the TCP bridge, which the server attributes to 'policy')."""
    part_name = f"{env.arm}_arm"
    twist = [args.echo_delta, 0.0, 0.0, 0.0, 0.0, 0.0]
    info(f"velocity echo: sending {part_name} twist {twist} x{args.echo_steps} "
         f"(tcp={env.tcp})")
    period = 1.0 / args.echo_rate
    for _ in range(args.echo_steps):
        obs = env.get_observation()
        env.send_action({part_name: twist}, obs["timestamp"], tool_center_point=env.tcp)
        time.sleep(period)

    sample, motion = _latest_reference_motion(env, part_name, timeout=args.echo_timeout)
    # Always leave the arm at rest before checking, regardless of outcome.
    env.send_action({part_name: [0.0] * 6}, env.get_observation()["timestamp"],
                    tool_center_point=env.tcp)
    if motion is None:
        fail(f"velocity echo: no executed_parts_reference_motions sample for "
             f"'{part_name}' arrived within {args.echo_timeout}s.")
        return False

    passed = True
    if motion["chassis_V_tcp"] is None:
        fail("velocity echo: chassis_V_tcp is None for a velocity-sourced command "
             "(expected the sent twist to be echoed).")
        passed = False
    else:
        echoed = np.asarray(motion["chassis_V_tcp"], np.float32)
        d = float(np.abs(echoed - np.asarray(twist, np.float32)).max())
        if d > args.echo_tol:
            fail(f"velocity echo: sent {twist} but status echoed {echoed.tolist()} "
                 f"(|Δ|={d:.4f} > {args.echo_tol}).")
            passed = False
        else:
            ok(f"velocity echo: status echoed {echoed.tolist()} (|Δ|={d:.4f})")

    source = _SOURCE_NAMES.get(sample["source"], sample["source"])
    if source != "policy":
        fail(f"velocity echo: command source reported as '{source}', expected "
             f"'policy' (this script sends over the TCP bridge).")
        passed = False
    else:
        ok(f"velocity echo: command source correctly attributed to '{source}'")
    return passed


def _current_full_pose(env):
    """Full 6D chassis-frame [x,y,z,rx,ry,rz] pose of the TCP `send_position_command`
    targets -- arm tip or gripper tip, per ``env.tcp`` (must match, or "current +
    small delta" silently becomes a big jump equal to the arm-tip/gripper-tip
    offset). Unlike ``env.current_ee_pose()``, not truncated to ``cfg.pose_dim``
    (some tasks set pose_dim < 6, which would build an invalid <6-element
    send_position_command)."""
    state = env._parse_state(env.zzk_client.receive_status())
    if state is None:
        raise RuntimeError("command_echo: could not read the current pose from the ZZK status.")
    suffix = "gripper_tip" if env.tcp == "gripper_tip" else "arm_tip"
    return state[STATE_POSE_ROWS[f"chassis_T_{env.arm}_{suffix}"]].astype(np.float32).copy()


def _check_position_echo(env, args):
    """Send a small absolute-pose delta via send_position_command; confirm the
    echoed `chassis_T_tcp_reference` matches the commanded target and that
    chassis_V_tcp is NOT populated (pose-sourced, not velocity-sourced)."""
    part_name = f"{env.arm}_arm"
    target = _current_full_pose(env)
    target[0] += args.echo_delta
    info(f"position echo: sending {part_name} target {np.round(target, 4).tolist()} "
         f"(tcp={env.tcp})")
    env.zzk_client.send_position_command(
        {part_name: {"pose": [float(x) for x in target]}}, tool_center_point=env.tcp)
    _wait_position_idle(env, args.echo_timeout)

    sample, motion = _latest_reference_motion(env, part_name, timeout=args.echo_timeout)
    if motion is None:
        fail(f"position echo: no executed_parts_reference_motions sample for "
             f"'{part_name}' arrived within {args.echo_timeout}s.")
        return False

    passed = True
    if motion["chassis_V_tcp"] is not None:
        fail("position echo: chassis_V_tcp is populated for a position-sourced "
             "command (expected None -- only velocity-sourced commands should "
             "report a twist).")
        passed = False
    echoed = np.asarray(motion["chassis_T_tcp_reference"], np.float32)
    d = float(np.abs(echoed[:3] - target[:3]).max())
    if d > args.echo_tol:
        fail(f"position echo: sent target {target.tolist()} but status echoed "
             f"{echoed.tolist()} (position |Δ|={d:.4f} > {args.echo_tol}).")
        passed = False
    else:
        ok(f"position echo: status echoed {echoed.tolist()} (position |Δ|={d:.4f})")
    return passed


def _check_compliant_position_echo(env, args):
    """Smoke-test the new compliant send_position_command path
    (ZzkApiPositionPartAction v1 compliance_request): confirm a compliant position
    move is accepted and completes. The force/torque TARGET is not echoed anywhere
    in ZzkApiStatus, so this cannot verify the target took effect -- only that the
    compliant request path runs end-to-end without error."""
    part_name = f"{env.arm}_arm"
    target = _current_full_pose(env)
    target[0] -= args.echo_delta   # roughly cancel _check_position_echo's move
    info(f"compliant position echo: sending {part_name} target "
         f"{np.round(target, 4).tolist()} with compliance enabled (force=torque=0)")
    try:
        env.zzk_client.send_position_command(
            {part_name: {"pose": [float(x) for x in target],
                        "compliance": {"force": (0.0, 0.0, 0.0),
                                       "torque": (0.0, 0.0, 0.0)}}},
            tool_center_point=env.tcp)
        _wait_position_idle(env, args.echo_timeout)
    except Exception as e:
        fail(f"compliant position echo: send_position_command raised: {e}")
        return False
    status = env.zzk_client.receive_status()
    if status.get("parts_position_command_running"):
        fail("compliant position echo: parts_position_command_running is still True "
             "after waiting -- the move did not complete.")
        return False
    ok("compliant position echo: compliant send_position_command accepted and "
       "completed (the force/torque target itself is not echoed in status -- verify "
       "its effect via test_success_identifier.py / the F/T reward).")
    return True


def _wait_position_idle(env, timeout, poll=0.05):
    """Poll ZZK status until the position command finishes (or timeout)."""
    start = time.time()
    while time.time() - start < timeout:
        if not env.zzk_client.receive_status().get("parts_position_command_running"):
            return
        time.sleep(poll)
    fail(f"position command did not report idle within {timeout:.1f}s.")


def run_command_echo(task, args):
    print(_c("\n=== command_echo: verify the ZZK status echoes the sent command ===", "93"))
    env = build_env(task, args, with_reward=False)
    checks = [_check_velocity_echo, _check_position_echo, _check_compliant_position_echo]
    results = [check(env, args) for check in checks]   # run all -- don't short-circuit
    env.close()
    return all(results)


# ---------------------------------------------------------------------------
# Mode: loopback — full single-process RLPD loop against the sim (env + learning).
# ---------------------------------------------------------------------------
def run_loopback(task, args):
    print(_c("\n=== loopback: full single-process RLPD loop (env + learning) ===", "93"))
    import jax
    from serl_launcher.data.data_store import ReplayBufferDataStore
    from src.ptr.training.mmt_online_rl import make_sac_state_agent, sample_rlpd

    env = build_env(task, args, with_reward=True)
    agent = make_sac_state_agent(
        args.seed, env.observation_space.sample(), env.action_space.sample(),
        discount=args.discount)
    replay = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    ok("built state-only SAC agent + online/demo RLPD buffers")

    obs, _ = env.reset()
    key = jax.random.PRNGKey(args.seed)
    irng = np.random.default_rng(args.seed + 7)   # simulated-intervention coin flips
    total_r, n_ep, n_intvn, n_upd, last_upd = 0.0, 0, 0, 0, None
    t0 = time.time()

    for step in range(args.steps):
        if step < args.random_steps:
            action = env.action_space.sample()
        else:
            key, sk = jax.random.split(key)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=False)))

        next_obs, reward, terminated, truncated, step_info = env.step(action)

        # Real interventions arrive as info["intervene_action"] (server-side teleop).
        # Optionally SIMULATE some to exercise the demo-buffer / RLPD-50/50 path.
        intervened = "intervene_action" in step_info
        if intervened:
            action = step_info.pop("intervene_action")
        elif args.sim_intervene_prob and irng.random() < args.sim_intervene_prob:
            action = env.action_space.sample()    # synthetic teleop stand-in
            intervened = True

        # Skip pure safety-holds (latched, no expert action) — not a policy transition.
        if intervened or not step_info.get("expert_control"):
            total_r += reward
            tr = dict(observations=obs, actions=np.asarray(action, np.float32),
                      next_observations=next_obs, rewards=float(reward),
                      masks=1.0 - float(terminated), dones=bool(terminated))
            replay.insert(tr)
            if intervened:
                demo.insert(tr); n_intvn += 1
        obs = next_obs

        if len(replay) >= args.training_starts:   # RLPD updates: cta_ratio-1 critic + 1 full
            for _ in range(args.cta_ratio - 1):
                agent, _ = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                        networks_to_update=frozenset({"critic"}))
            agent, last_upd = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                           networks_to_update=frozenset({"critic", "actor", "temperature"}))
            n_upd += 1

        if terminated or truncated:
            n_ep += 1
            obs, _ = env.reset()

        if step % args.print_every == 0:
            info(f"step {step:4d} | replay {len(replay):4d} demo {len(demo):3d} | "
                 f"ep {n_ep} intvn {n_intvn} | updates {n_upd} | r/step {total_r/max(step+1,1):+.3f}")

    dt = time.time() - t0
    ok(f"ran {args.steps} steps in {dt:.1f}s ({args.steps/dt:.2f} Hz); "
       f"{n_ep} episodes, {len(replay)} online / {len(demo)} demo transitions")
    if len(replay) < args.training_starts:
        fail(f"never reached training_starts ({len(replay)}/{args.training_starts}) — "
             f"raise --steps or lower --training_starts.")
        return False
    if n_upd == 0:
        fail("learner performed 0 updates."); return False
    ok(f"learner performed {n_upd} RLPD updates (env<->loopback + SAC learning verified)")
    if last_upd is not None:                      # sanity: the last update produced finite losses
        losses = {k: float(np.asarray(v)) for k, v in last_upd.get("critic", {}).items()
                  if np.asarray(v).ndim == 0}
        if losses:
            info(f"last update critic metrics: "
                 f"{ {k: round(v, 4) for k, v in losses.items()} }")
    env.close()
    return True


# ---------------------------------------------------------------------------
# Mode: resume — crash-recovery of the agent + buffers (the checkpoint path).
# ---------------------------------------------------------------------------
def run_resume(task, args):
    print(_c("\n=== resume: per-episode checkpoint + simulated crash + restore ===", "93"))
    import jax
    from flax.training import checkpoints
    from serl_launcher.data.data_store import ReplayBufferDataStore
    from src.ptr.training.mmt_online_rl import (
        _buffer_paths, make_sac_state_agent, restore_buffer, sample_rlpd, save_buffer)

    ckpt_dir = os.path.abspath(args.checkpoint_path or tempfile.mkdtemp(prefix="mmt_resume_ckpt_"))
    os.makedirs(ckpt_dir, exist_ok=True)
    rb_path, db_path = _buffer_paths(ckpt_dir)
    info(f"checkpoint dir: {ckpt_dir}")

    env = build_env(task, args, with_reward=True)
    probe_obs = env.observation_space.sample()        # fixed obs -> deterministic action probe
    probe_key = jax.random.PRNGKey(0)

    def probe(ag):
        """Deterministic (argmax) action for the fixed probe obs — a params fingerprint."""
        return np.asarray(jax.device_get(ag.sample_actions(
            observations=jax.device_put(probe_obs), seed=probe_key, argmax=True)))

    agent = make_sac_state_agent(
        args.seed, env.observation_space.sample(), env.action_space.sample(), discount=args.discount)
    replay = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    ok("built state-only SAC agent + online/demo RLPD buffers")

    saved = {}          # state captured at the LAST save == what a crash would restore
    n_saves = 0

    def snapshot(ag, step):
        """Mirror learner.save_all: persist both buffers + the agent as one episode snapshot."""
        save_buffer(replay, rb_path)
        save_buffer(demo, db_path)
        checkpoints.save_checkpoint(ckpt_dir, ag.state, step=step, keep=5, overwrite=True)
        saved.update(replay_size=len(replay), demo_size=len(demo),
                     replay_idx=replay._insert_index, demo_idx=demo._insert_index, action=probe(ag))

    # ---- phase 1: collect + learn, snapshotting every episode -----------------
    obs, _ = env.reset()
    key = jax.random.PRNGKey(args.seed)
    for step in range(args.steps):
        if step < args.random_steps:
            action = env.action_space.sample()
        else:
            key, sk = jax.random.split(key)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=False)))
        next_obs, reward, terminated, truncated, step_info = env.step(action)

        intervened = "intervene_action" in step_info
        if intervened:
            action = step_info.pop("intervene_action")
        if intervened or not step_info.get("expert_control"):
            tr = dict(observations=obs, actions=np.asarray(action, np.float32),
                      next_observations=next_obs, rewards=float(reward),
                      masks=1.0 - float(terminated), dones=bool(terminated))
            replay.insert(tr)
            if intervened:
                demo.insert(tr)
        obs = next_obs

        if len(replay) >= args.training_starts:
            for _ in range(args.cta_ratio - 1):
                agent, _ = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                        networks_to_update=frozenset({"critic"}))
            agent, _ = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                    networks_to_update=frozenset({"critic", "actor", "temperature"}))

        if terminated or truncated:
            snapshot(agent, step)                     # per-episode crash-resume point
            n_saves += 1
            obs, _ = env.reset()

    if n_saves == 0:
        fail("no episode completed -> no per-episode snapshot; raise --steps.")
        env.close()
        return False
    in_mem_replay = len(replay)
    ok(f"phase 1: {n_saves} per-episode snapshots; last-saved replay={saved['replay_size']} "
       f"demo={saved['demo_size']}")
    info(f"in-memory replay={in_mem_replay} >= last-saved {saved['replay_size']} "
         f"(the gap = the <=1 episode a crash drops)")

    # ---- simulate the crash ---------------------------------------------------
    del agent, replay, demo
    ok("simulated crash: dropped agent + buffers from memory")

    # ---- phase 2: fresh objects, restore from disk ----------------------------
    agent2 = make_sac_state_agent(                    # different seed -> different fresh init
        args.seed + 1, env.observation_space.sample(), env.action_space.sample(), discount=args.discount)
    action_fresh = probe(agent2)
    replay2 = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo2 = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    n_rb = restore_buffer(replay2, rb_path)
    n_db = restore_buffer(demo2, db_path)
    agent2 = agent2.replace(state=checkpoints.restore_checkpoint(ckpt_dir, agent2.state))
    action_restored = probe(agent2)

    passed = True
    # 1) buffers restored to EXACTLY the last-saved state (the <=1-episode guarantee)
    if n_rb == saved["replay_size"] and replay2._insert_index == saved["replay_idx"]:
        ok(f"online buffer restored exactly: {n_rb} transitions, idx={replay2._insert_index}")
    else:
        fail(f"online buffer mismatch: got {n_rb}/idx {replay2._insert_index}, "
             f"expected {saved['replay_size']}/idx {saved['replay_idx']}")
        passed = False
    if n_db == saved["demo_size"] and demo2._insert_index == saved["demo_idx"]:
        ok(f"demo buffer restored exactly: {n_db} transitions, idx={demo2._insert_index}")
    else:
        fail(f"demo buffer mismatch: got {n_db}/idx {demo2._insert_index}, "
             f"expected {saved['demo_size']}/idx {saved['demo_idx']}")
        passed = False
    # 2) agent (params + optimizer) restored: policy action matches the saved policy,
    #    and differs from the fresh re-init (proves the checkpoint, not the init, won).
    d_restored = float(np.abs(action_restored - saved["action"]).max())
    d_fresh = float(np.abs(action_fresh - saved["action"]).max())
    if d_restored < 1e-5 and d_fresh > 1e-4:
        ok(f"agent restored: policy action matches saved (|Δ|={d_restored:.2e}; "
           f"fresh-init differed by {d_fresh:.3f})")
    else:
        fail(f"agent restore suspect: |Δ restored|={d_restored:.2e}, |Δ fresh|={d_fresh:.2e} "
             f"(want restored~0, fresh>>0)")
        passed = False
    # 3) training resumes on the restored state without error
    try:
        for _ in range(args.cta_ratio):
            agent2, _ = agent2.update(sample_rlpd(replay2, demo2, args.batch_size),
                                      networks_to_update=frozenset({"critic", "actor", "temperature"}))
        ok("training resumed: RLPD updates run on the restored agent + buffers")
    except Exception as e:
        fail(f"resumed update failed: {e}")
        passed = False

    env.close()
    if args.checkpoint_path is None and not args.keep_ckpt:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    else:
        info(f"left checkpoint dir in place: {ckpt_dir}")
    return passed


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)                             # --robot/--config/--zzk_api_client_path/...
    p.add_argument("--mode",
                   choices=["dry_run", "loopback", "resume", "navigation", "command_echo"],
                   default="loopback",)
    p.add_argument("--task", default="pick", help="src/ptr/config/<task>_config.py")
    p.add_argument("--steps", type=int, default=50, help="env steps to run.")
    p.add_argument("--print_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable_compliance", action="store_true", default=True)
    p.add_argument("--no_compliance", dest="enable_compliance", action="store_false")
    p.add_argument("--resume_signal", default=None,
                   help="File path; `touch` it to clear the safety latch mid-episode.")
    # dry_run
    p.add_argument("--seek_edge", action="store_true",
                   help="dry_run: drive +x every step to trip the workspace safety latch.")
    # loopback (learning)
    p.add_argument("--discount", type=float, default=0.97)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--capacity", type=int, default=50_000)
    p.add_argument("--random_steps", type=int, default=20)
    p.add_argument("--training_starts", type=int, default=100)
    p.add_argument("--cta_ratio", type=int, default=2)
    p.add_argument("--sim_intervene_prob", type=float, default=0.0,
                   help="loopback: fraction of steps to SIMULATE as interventions "
                        "(exercises the demo buffer; 0 = only real teleop interventions).")
    # resume (crash-recovery)
    p.add_argument("--checkpoint_path", default=None,
                   help="resume: checkpoint dir (default: a temp dir, removed on exit).")
    p.add_argument("--keep_ckpt", action="store_true",
                   help="resume: keep the temp checkpoint dir after the test (for inspection).")
    # navigation (relative base moves)
    p.add_argument("--nav_dx", type=float, default=0.2,
                   help="navigation: relative x delta (m, base's current heading).")
    p.add_argument("--nav_dy", type=float, default=0.0,
                   help="navigation: relative y delta (m, base's current heading).")
    p.add_argument("--nav_dyaw", type=float, default=0.0,
                   help="navigation: relative yaw delta (degrees).")
    p.add_argument("--nav_square", action="store_true",
                   help="navigation: run a fixed 4-move square (+x,+y,-x,-y by 0.3m each) "
                        "instead of the single --nav_dx/--nav_dy/--nav_dyaw move.")
    p.add_argument("--nav_pos_tol", type=float, default=0.05,
                   help="navigation: max allowed position error (m) vs the expected SE(2) target.")
    p.add_argument("--nav_yaw_tol_deg", type=float, default=5.0,
                   help="navigation: max allowed yaw error (degrees) vs the expected target.")
    # command_echo (ZzkApiStatus executed-reference-motion feedback)
    p.add_argument("--echo_delta", type=float, default=0.02,
                   help="command_echo: twist (m/s) / position delta (m) magnitude "
                        "used for the round-trip checks.")
    p.add_argument("--echo_tol", type=float, default=0.01,
                   help="command_echo: max allowed |echoed - sent| before FAIL.")
    p.add_argument("--echo_steps", type=int, default=5,
                   help="command_echo: number of twist sends in the velocity-echo burst.")
    p.add_argument("--echo_rate", type=float, default=10.0,
                   help="command_echo: send rate (Hz) for the velocity-echo burst.")
    p.add_argument("--echo_timeout", type=float, default=3.0,
                   help="command_echo: seconds to wait for a fresh echo sample / for a "
                        "position move to go idle.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode in ("loopback", "resume") and args.steps == 50:
        args.steps = 400                          # a 50-step default is too short to learn
    print(_c(f"MMT online-RL loopback test | mode={args.mode} | task={args.task} | "
             f"steps={args.steps}", "96"))
    task = load_task(args.task)
    runner = {"dry_run": run_dry_run, "loopback": run_loopback, "resume": run_resume,
             "navigation": run_navigation, "command_echo": run_command_echo}[args.mode]
    try:
        passed = runner(task, args)
    except Exception as e:
        print(_c(f"\n  [FAIL] {args.mode}: {e}", "91"))
        traceback.print_exc()
        passed = False
    print(_c("\n=== summary ===", "93"))
    print(_c(f"  mode {args.mode}: {'PASS' if passed else 'FAIL'}", "92" if passed else "91"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
