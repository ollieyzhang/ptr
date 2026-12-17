#!/usr/bin/env python3
"""Interactive MuJoCo viewer -- watch the sim run live instead of only
reading saved plots. Requires a display (run locally, not headless SSH
without X forwarding). Each --scenario reuses the EXACT config from the
corresponding run_verify_*.py script, so what you watch live is guaranteed
to match what was already numerically verified there -- not a separate,
unverified path.

Usage:
    .venv/bin/python run_viewer.py --scenario showcase --loop
    .venv/bin/python run_viewer.py --scenario contact
    .venv/bin/python run_viewer.py --list

Close the viewer window (or Ctrl+C in the terminal) to exit.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig, ObstacleSpec, rect_obstacle
from sims.shapes import Circle, Box, regular_polygon, u_shape
from envs.ptrsim_env import PTRSimEnv
from envs.ptrsim_2d_env import PTRSim2DEnv

GOAL_COLOR = (0.2, 0.8, 0.2, 0.35)
TARGET_COLOR = (0.9, 0.85, 0.1, 0.9)


def _add_disc_marker(scene, pos_xy, radius, color, height=0.005):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, height, 0],
        pos=np.array([pos_xy[0], pos_xy[1], 0.001], np.float64),
        mat=np.eye(3).flatten(), rgba=np.array(color, np.float32))
    scene.ngeom += 1


# ---------------------------------------------------------------- scenario builders
# Each returns (env, action_fn(t)->action, episode_len). action_fn(t) is called
# once per env.step(); episode ends (and, if --loop, resets) after episode_len steps.

def scenario_impedance():
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[], max_step=0.3)
    env = PTRSimEnv(cfg)
    return env, (lambda t: [1.0, 0.0] if t == 0 else [0.0, 0.0]), 60


def scenario_contact():
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05)
    env = PTRSimEnv(cfg)
    return env, (lambda t: [1.0, 0.0]), 80


def scenario_rotation():
    pillar = ObstacleSpec(Circle(radius=0.02), pose=(0.25, 0.03, 0.0), name="pillar")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[pillar], max_step=0.05,
                              robot_shape=Box(half_x=0.05, half_y=0.05), state_mode="pos_vel_theta",
                              contact_friction=(0.0, 0.0, 0.0))
    env = PTRSimEnv(cfg)
    return env, (lambda t: [1.0, 0.0]), 50


def scenario_admittance():
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05,
                              control_mode="admittance")
    env = PTRSimEnv(cfg)
    return env, (lambda t: [1.0, 0.0]), 80


def scenario_hybrid_force():
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05,
                              control_mode="admittance", action_includes_force=True,
                              max_commanded_force=20.0, admittance_stiffness=(0.0, 0.0))
    env = PTRSimEnv(cfg)
    F_des = -10.0
    return env, (lambda t: [1.0 if t < 20 else 0.0, 0.0, F_des / cfg.max_commanded_force, 0.0]), 150


def scenario_rotation_control():
    wall1 = ObstacleSpec(Box(half_x=0.15, half_y=0.02), pose=(0.3, -0.08, 0.0), name="w1")
    wall2 = ObstacleSpec(Box(half_x=0.15, half_y=0.02), pose=(0.3, 0.08, 0.0), name="w2")
    endwall = ObstacleSpec(Box(half_x=0.03, half_y=0.1), pose=(0.42, 0.0, 0.0), name="end")
    cfg = PTRSimConfig(
        init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[wall1, wall2, endwall], max_step=0.05,
        robot_shape=Box(half_x=0.05, half_y=0.05), control_mode="admittance", control_rotation=True,
        action_includes_force=True, max_commanded_torque=0.02, contact_friction=(0.0, 0.0, 0.0),
        admittance_stiffness_rot=0.0)
    env = PTRSimEnv(cfg)
    tau_des = 0.006

    def action_fn(t):
        dx = 1.0 if t < 25 else 0.0
        tau_norm = (tau_des / cfg.max_commanded_torque) if t >= 25 else 0.0
        return [dx, 0.0, 0.0, 0.0, 0.0, tau_norm]
    return env, action_fn, 100


def scenario_showcase():
    obstacles = [ObstacleSpec(shape, pose, name=f"u_{i}")
                for i, (shape, pose) in enumerate(u_shape(center=(0.0, -0.1), width=0.7, height=0.5,
                                                           thickness=0.12, opening="up"))]
    obstacles.append(ObstacleSpec(regular_polygon(6, 0.12), pose=(0.35, 0.4, 0.0), name="hex_pillar"))
    cfg = PTRSimConfig(
        init_regions=[(-1.0, 1.0, -1.0, 1.0)], goal_center=(0.8, 0.8), goal_radius=0.15,
        robot_shape=Box(half_x=0.05, half_y=0.03), obstacles=obstacles, max_step=0.05, max_steps=150)
    env = PTRSimEnv(cfg)
    rng = np.random.default_rng(0)

    def action_fn(t):
        pos = env._pos()
        d = np.asarray(cfg.goal_center, np.float32) - pos
        n = np.linalg.norm(d)
        a = d / n if n > 1e-6 else np.zeros(2, np.float32)
        return np.clip(a + rng.normal(0, 0.05, 2), -1, 1)
    return env, action_fn, cfg.max_steps


def scenario_ptr_sim_2d():
    env = PTRSim2DEnv(passage_width=0.3, init_regions=[(-0.9, -0.7, -0.2, 0.2)], max_steps=200)
    rng = np.random.default_rng(0)

    def action_fn(t):
        pos = env._pos()
        d = np.asarray(env.cfg.goal_center, np.float32) - pos
        n = np.linalg.norm(d)
        a = d / n if n > 1e-6 else np.zeros(2, np.float32)
        return np.clip(a + rng.normal(0, 0.03, 2), -1, 1)
    return env, action_fn, env.cfg.max_steps


SCENARIOS = {
    "impedance": scenario_impedance,
    "contact": scenario_contact,
    "rotation": scenario_rotation,
    "admittance": scenario_admittance,
    "hybrid_force": scenario_hybrid_force,
    "rotation_control": scenario_rotation_control,
    "showcase": scenario_showcase,
    "ptr_sim_2d": scenario_ptr_sim_2d,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="showcase")
    ap.add_argument("--loop", action="store_true", help="Auto-reset and repeat when the episode ends.")
    ap.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = real time).")
    args = ap.parse_args()

    if args.list:
        for name in SCENARIOS:
            print(name)
        return

    env, action_fn, episode_len = SCENARIOS[args.scenario]()
    env.reset(seed=0)
    dt_step = env.cfg.substeps * env.cfg.timestep  # sim-seconds per env.step()
    print(f"scenario={args.scenario}  episode_len={episode_len} steps  "
         f"dt_step={dt_step * 1000:.1f}ms  loop={args.loop}")

    t = 0
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            env.step(action_fn(t))
            t += 1
            if t >= episode_len:
                if args.loop:
                    env.reset(seed=int(time.time() * 1000) % 10_000)
                    t = 0
                else:
                    break

            viewer.user_scn.ngeom = 0
            if env.cfg.goal_radius > 0:
                _add_disc_marker(viewer.user_scn, env.cfg.goal_center, env.cfg.goal_radius, GOAL_COLOR)
            _add_disc_marker(viewer.user_scn, env._target, 0.01, TARGET_COLOR)
            viewer.sync()

            elapsed = time.time() - step_start
            sleep_for = dt_step / max(args.speed, 1e-6) - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

        # Episode finished without --loop: keep the window open showing the final state.
        if viewer.is_running() and not args.loop:
            print("Episode finished; window stays open -- close it or Ctrl+C to exit.")
            while viewer.is_running():
                time.sleep(0.1)

    env.close()


if __name__ == "__main__":
    main()
