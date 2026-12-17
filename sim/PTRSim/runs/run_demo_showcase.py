#!/usr/bin/env python3
"""Capstone demo: reproduce the tmp/*_rollouts.png grid-of-starts comparison
style from the original point-mass ablation, but now with a real obstacle
shape (a U-shaped pocket built from three Box primitives, the same
multi-primitive trick reach2d_env.py used for its concave U, plus a hexagon
pillar to show a genuinely non-rectangular obstacle) and a real MuJoCo
render frame proving this is actual physics, not a schematic.

This does NOT yet reproduce the RLPD training curves in tmp/ -- that needs
a policy (the original comparison used a trained SAC/RLPD agent). This
script uses the same scripted proportional-controller "expert" the original
env used for demo collection, run from a grid of starts, as the physics/
geometry analogue of the original comparison_rollouts.png panels.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig, ObstacleSpec
from sims.shapes import Circle, Box, regular_polygon, u_shape
from envs.ptrsim_env import PTRSimEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)


def build_obstacles():
    obstacles = [ObstacleSpec(shape, pose, name=f"u_{i}")
                for i, (shape, pose) in enumerate(u_shape(center=(0.0, -0.1), width=0.7, height=0.5,
                                                           thickness=0.12, opening="up"))]
    obstacles.append(ObstacleSpec(regular_polygon(6, 0.12), pose=(0.35, 0.4, 0.0), name="hex_pillar"))
    return obstacles


def rollout_grid(cfg, grid=6, seed=0):
    env = PTRSimEnv(cfg)
    xs = np.linspace(-0.9 * cfg.bounds, 0.9 * cfg.bounds, grid)
    rollouts, n_succ, n_eval = [], 0, 0
    for i, sx in enumerate(xs):
        for j, sy in enumerate(xs):
            start = np.array([sx, sy], np.float32)
            if env._collides_at(*start) or env._in_goal(start):
                rollouts.append({"traj": start.reshape(1, 2), "trivial": True})
                continue
            env._set_pose(*start, 0.0)
            env._target = start.copy()
            env.data.ctrl[:2] = env._target
            env._t = 0
            traj, success = [start.copy()], False
            rng = np.random.default_rng(seed + i * grid + j)
            for _ in range(cfg.max_steps):
                pos = env._pos()
                d = np.asarray(cfg.goal_center, np.float32) - pos
                n = np.linalg.norm(d)
                action = (d / n if n > 1e-6 else np.zeros(2, np.float32))
                obs, reward, terminated, truncated, info = env.step(np.clip(action, -1, 1))
                traj.append(env._pos().copy())
                if terminated:
                    success = True
                    break
                if truncated:
                    break
            n_eval += 1
            n_succ += int(success)
            rollouts.append({"traj": np.array(traj), "trivial": False, "success": success})
    env.close()
    return rollouts, n_succ, n_eval


def plot_rollouts(rollouts, cfg, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-cfg.bounds, cfg.bounds); ax.set_ylim(-cfg.bounds, cfg.bounds); ax.set_aspect("equal")
    for obs in cfg.obstacles:
        shape = obs.shape
        x, y, theta = obs.pose
        if isinstance(shape, Box):
            corners = np.array([[-shape.half_x, -shape.half_y], [shape.half_x, -shape.half_y],
                                [shape.half_x, shape.half_y], [-shape.half_x, shape.half_y]])
        else:  # ConvexPolygon
            corners = np.array(shape.vertices)
        c, s = np.cos(theta), np.sin(theta)
        rot = corners @ np.array([[c, -s], [s, c]]).T + np.array([x, y])
        ax.add_patch(plt.Polygon(rot, color="0.4"))
    ax.add_patch(plt.Circle(cfg.goal_center, cfg.goal_radius, color="green", alpha=0.3))
    ax.plot(*cfg.goal_center, "g*", ms=14)
    for r in rollouts:
        if r.get("trivial"):
            ax.plot(*r["traj"][0], "x", color="0.6", ms=6)
            continue
        traj = r["traj"]
        color = "tab:green" if r["success"] else "tab:red"
        ax.plot(traj[:, 0], traj[:, 1], "-", lw=1.2, color=color, alpha=0.8)
        ax.plot(*traj[0], ".", color="black", ms=4)
    n_succ = sum(r.get("success", False) for r in rollouts)
    n_eval = sum(not r.get("trivial", False) for r in rollouts)
    ax.set_title(f"PTRSim: real shapes + compliant contact\n{n_succ}/{n_eval} starts reach goal")
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}  ({n_succ}/{n_eval} non-trivial starts succeeded)")


def render_scene_snapshot(cfg, out_path):
    env = PTRSimEnv(cfg, render_mode="rgb_array")
    env.reset(seed=0)
    for _ in range(30):
        env.step([1.0, 1.0])
    frame = env.render()
    env.close()
    plt.imsave(out_path, frame)
    print(f"wrote {out_path}  (real MuJoCo offscreen render, not a schematic)")


def main():
    cfg = PTRSimConfig(
        init_regions=[(-1.0, 1.0, -1.0, 1.0)],
        goal_center=(0.8, 0.8), goal_radius=0.15,
        robot_shape=Box(half_x=0.05, half_y=0.03),  # asymmetric robot -- can rotate on contact
        obstacles=build_obstacles(), max_step=0.05, max_steps=150)

    rollouts, n_succ, n_eval = rollout_grid(cfg)
    plot_rollouts(rollouts, cfg, OUT / "showcase_rollouts.png")
    render_scene_snapshot(cfg, OUT / "showcase_render.png")
    print(f"\n{n_succ}/{n_eval} grid starts reached the goal around the U-pocket + hexagon pillar.")


if __name__ == "__main__":
    main()
