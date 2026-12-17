#!/usr/bin/env python3
"""Verify PTRSim2DEnv: rotated U geometry, goal placement, and -- the real
behavioral claim, not just a geometry check -- that shrinking passage_width
below the robot's blocking dimension actually prevents it from reaching the
goal, while a wide passage lets it through.

Robot is Box(half_x=0.05, half_y=0.03); with control_rotation=False (the
default) it can't actively reorient to slip through sideways, so its
blocking dimension when traveling east-west through a vertical gap is its
un-rotated height, 2*half_y = 0.06 m -- passage_width must exceed that for
ANY chance of passing.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.ptrsim_2d_env import PTRSim2DEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)


def print_geometry(env):
    print(f"passage_width={env.passage_width}  wall_thickness={env.wall_thickness:.4f}  "
         f"goal_center={env.cfg.goal_center}  goal_radius={env.cfg.goal_radius}")
    shapes_seen = []
    for obs in env.cfg.obstacles:
        x, y, theta = obs.pose
        print(f"  {obs.name}: half_x={obs.shape.half_x:.4f} half_y={obs.shape.half_y:.4f} "
             f"pose=({x:.4f},{y:.4f},{np.degrees(theta):.0f}deg)")
        shapes_seen.append((round(obs.shape.half_x, 6), round(obs.shape.half_y, 6)))
    upper_lower = [s for s in shapes_seen if s != shapes_seen[0] or shapes_seen.count(s) > 1]
    assert shapes_seen[1] == shapes_seen[2], "upper and lower boxes must be the exact same shape"
    print("  CONFIRMED: upper and lower boxes are the same shape.\n")


def try_reach(passage_width, n_steps=200, start=(-0.7, 0.0)):
    env = PTRSim2DEnv(passage_width=passage_width, init_regions=[(start[0], start[0], start[1], start[1])])
    obs, _ = env.reset(seed=0)
    traj = [env._pos().copy()]
    reached = False
    for _ in range(n_steps):
        pos = env._pos()
        d = np.asarray(env.cfg.goal_center, np.float32) - pos
        n = np.linalg.norm(d)
        a = d / n if n > 1e-6 else np.zeros(2, np.float32)
        obs, reward, terminated, truncated, info = env.step(np.clip(a, -1, 1))
        traj.append(env._pos().copy())
        if terminated:
            reached = True
            break
        if truncated:
            break
    env.close()
    return np.array(traj), reached


def main():
    print("=== Geometry check ===")
    env = PTRSim2DEnv(passage_width=0.3)
    print_geometry(env)
    env.close()

    print("=== Behavioral check: wide vs narrow passage ===")
    print("robot blocking dimension (un-rotated height) = 0.06 m\n")

    wide_traj, wide_ok = try_reach(passage_width=0.3)
    print(f"passage_width=0.30 (>> 0.06): reached goal = {wide_ok}  (final pos {wide_traj[-1]})")

    narrow_traj, narrow_ok = try_reach(passage_width=0.04)
    print(f"passage_width=0.04 (<  0.06): reached goal = {narrow_ok}  (final pos {narrow_traj[-1]})")

    assert wide_ok, "a passage well above the robot's blocking dimension should be reachable"
    assert not narrow_ok, "a passage below the robot's blocking dimension should NOT be reachable"
    print("\nCONFIRMED: passage_width controls reachability as intended.")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
    goal_center, goal_radius = None, None
    for env_pw, color in [(0.3, "tab:green"), (0.04, "tab:red")]:
        env = PTRSim2DEnv(passage_width=env_pw)
        goal_center, goal_radius = env.cfg.goal_center, env.cfg.goal_radius  # same for both (u_width unchanged)
        for obs in env.cfg.obstacles:
            x, y, theta = obs.pose
            corners = np.array([[-obs.shape.half_x, -obs.shape.half_y], [obs.shape.half_x, -obs.shape.half_y],
                                [obs.shape.half_x, obs.shape.half_y], [-obs.shape.half_x, obs.shape.half_y]])
            c, s = np.cos(theta), np.sin(theta)
            rot = corners @ np.array([[c, -s], [s, c]]).T + np.array([x, y])
            ax.add_patch(plt.Polygon(rot, color="0.3" if env_pw == 0.3 else "0.6", alpha=0.5 if env_pw != 0.3 else 0.9))
        env.close()
    ax.add_patch(plt.Circle(goal_center, goal_radius, color="green", alpha=0.4))
    ax.plot(wide_traj[:, 0], wide_traj[:, 1], "-o", ms=2, color="tab:green", label="passage=0.30 (reaches)")
    ax.plot(narrow_traj[:, 0], narrow_traj[:, 1], "-o", ms=2, color="tab:red", label="passage=0.04 (blocked)")
    ax.legend(fontsize=8)
    ax.set_title("PTRSim2DEnv: rotated U, wide vs narrow passage")
    fig.savefig(OUT / "ptr_sim_2d_passage.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'ptr_sim_2d_passage.png'}")


if __name__ == "__main__":
    main()
