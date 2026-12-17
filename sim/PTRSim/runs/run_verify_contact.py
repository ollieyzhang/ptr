#!/usr/bin/env python3
"""Verify compliant contact: drive the robot's SETPOINT straight through a
static box obstacle and keep pushing (setpoint ends up well past the
obstacle's far face) -- the real test of "compliant contact mimicking
impedance control": does the actual position stop at a bounded, stable
penetration depth (a controlled "give", like a spring pressed against a
wall) instead of (a) tunneling through, (b) penetrating without bound, or
(c) blowing up numerically?

Reports, per env-step: robot x, active contact count, contact normal-force
magnitude, and MuJoCo's own signed contact distance (negative = penetrating,
this IS the ground-truth penetration depth, not a hand-rolled proxy).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mujoco

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig, rect_obstacle
from envs.ptrsim_env import PTRSimEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)


def robot_contact_penetration_and_force(env):
    """Return (min signed distance, total normal force magnitude) over all
    active contacts touching the robot geom, or (nan, 0.0) if none."""
    robot_gid = env.model.geom("robot_geom").id
    dists, forces = [], []
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        if c.geom1 == robot_gid or c.geom2 == robot_gid:
            dists.append(c.dist)
            f6 = np.zeros(6)
            mujoco.mj_contactForce(env.model, env.data, i, f6)
            forces.append(abs(f6[0]))  # normal component, contact-frame index 0
    if not dists:
        return float("nan"), 0.0
    return min(dists), sum(forces)


def main():
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)

    xs, dists, forces, targets = [], [], [], []
    for _ in range(60):  # 60 * max_step = 3.0 of setpoint travel -- way past the wall's far face at x=0.45
        obs, *_ = env.step([1.0, 0.0])
        xs.append(obs["state"][0][0])
        d, f = robot_contact_penetration_and_force(env)
        dists.append(d); forces.append(f); targets.append(env._target[0])

    xs = np.array(xs)
    finite_dists = [d for d in dists if not np.isnan(d)]
    print(f"obstacle near face at x=0.25 (robot radius 0.05 -> contact expected near x=0.20)")
    print(f"final robot x = {xs[-1]:.4f}   final target x = {targets[-1]:.4f}")
    print(f"max robot x reached = {xs.max():.4f}  (obstacle far face at x=0.45 -- "
         f"{'TUNNELED THROUGH' if xs.max() > 0.46 else 'did not tunnel through'})")
    print(f"contact active for {sum(1 for d in dists if not np.isnan(d))}/{len(dists)} env-steps")
    if finite_dists:
        print(f"penetration depth: min={min(finite_dists):.5f}  max={max(finite_dists):.5f}  "
             f"final={finite_dists[-1]:.5f}  (negative = penetrating, MuJoCo's own signed distance)")
    print(f"contact normal force: max={max(forces):.3f} N  final={forces[-1]:.3f} N")
    assert np.all(np.isfinite(xs)), "robot position went non-finite (NaN/Inf) -- solver diverged"
    assert all(np.isfinite(f) for f in forces), "contact force went non-finite -- solver diverged"

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 8), sharex=True)
    axes[0].plot(xs, "-o", ms=3, label="actual x")
    axes[0].plot(targets, "--", color="gray", label="target x")
    axes[0].axvspan(0, len(xs), ymin=0, ymax=0, alpha=0)  # no-op, keeps layout consistent
    axes[0].axhline(0.25, ls=":", color="tab:red", label="obstacle near face")
    axes[0].axhline(0.45, ls=":", color="tab:red", label="obstacle far face")
    axes[0].set_ylabel("x (m)"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[0].set_title("Compliant contact: setpoint driven straight through a static wall")
    axes[1].plot([d if not np.isnan(d) else 0 for d in dists], "-o", ms=3, color="tab:purple")
    axes[1].axhline(0, ls="--", color="k")
    axes[1].set_ylabel("contact signed dist (m)\n(<0 = penetrating)"); axes[1].grid(alpha=0.3)
    axes[2].plot(forces, "-o", ms=3, color="tab:orange")
    axes[2].set_ylabel("normal force (N)"); axes[2].set_xlabel("env step"); axes[2].grid(alpha=0.3)
    fig.savefig(OUT / "contact_compliance.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'contact_compliance.png'}")


if __name__ == "__main__":
    main()
