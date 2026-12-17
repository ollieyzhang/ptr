#!/usr/bin/env python3
"""Verify shape-dependent contact torque -- a capability the original
point-mass reach2d_env.py structurally cannot have (it has no rotational DOF
at all; robot position is teleported directly, so nothing can ever spin it).

Setup: a small pillar obstacle offset ABOVE the robot's centerline. Drive
straight at it (+X) with no Y action at all.
  * Circle robot: contact normal always passes through a disc's own center
    by construction, so it should produce ~zero torque regardless of the
    pillar's Y-offset -- this is the negative control.
  * Box robot: an off-center contact point on a flat face DOES produce a
    lever arm -> nonzero torque -> nonzero angular velocity. This is the
    positive result that proves the new rotational DOF is doing real,
    shape-dependent physics, not just decoration.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig, ObstacleSpec
from sims.shapes import Circle, Box
from envs.ptrsim_env import PTRSimEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)


def run(robot_shape, label, y_offset=0.03, n_steps=50, friction=(0.5, 0.005, 0.0001)):
    pillar = ObstacleSpec(Circle(radius=0.02), pose=(0.25, y_offset, 0.0), name="pillar")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[pillar],
                              max_step=0.05, robot_shape=robot_shape, state_mode="pos_vel_theta",
                              contact_friction=friction)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    thetas, omegas, xs, ys = [], [], [], []
    for _ in range(n_steps):
        obs, *_ = env.step([1.0, 0.0])  # push straight in +X only, never touch Y
        s = obs["state"][0]
        xs.append(s[0]); ys.append(s[1]); thetas.append(s[4]); omegas.append(s[5])
    return np.array(xs), np.array(ys), np.array(thetas), np.array(omegas)


def main():
    print("=== Frictionless comparison (isolates the GEOMETRIC shape effect) ===")
    print("Theory: a frictionless contact's normal force always passes through a")
    print("circle's own center (zero moment arm, by definition of circular geometry),")
    print("so a circle must show ~zero induced spin. A box's flat face contacted")
    print("off-center has a real lever arm even with pure normal force -- it must spin.\n")
    results = {}
    for shape, label in [(Circle(radius=0.05), "circle (negative control)"),
                         (Box(half_x=0.05, half_y=0.05), "box (positive result)")]:
        xs, ys, thetas, omegas = run(shape, label, friction=(0.0, 0.0, 0.0))
        results[label] = (xs, ys, thetas, omegas)
        print(f"{label}: final theta={thetas[-1]:.4f} rad, max |omega|={np.abs(omegas).max():.4f} rad/s")

    circle_max_omega = np.abs(results["circle (negative control)"][3]).max()
    box_max_omega = np.abs(results["box (positive result)"][3]).max()
    assert circle_max_omega < 1e-3, f"expected frictionless circle to show ~zero spin, got {circle_max_omega:.5f}"
    assert box_max_omega > 10 * max(circle_max_omega, 1e-6), (
        f"expected box to show much larger induced rotation than circle; "
        f"got box={box_max_omega:.4f} circle={circle_max_omega:.4f}")
    print(f"\nCONFIRMED (frictionless): box's induced rotation ({box_max_omega:.4f} rad/s) is "
         f"{box_max_omega / max(circle_max_omega, 1e-9):.0f}x the circle's ({circle_max_omega:.6f} rad/s) -- "
         f"shape-dependent contact torque verified, isolated from friction.")

    print("\n=== With friction on (contact_friction sliding=0.5), the honest full picture ===")
    print("Tangential friction acts at the surface, offset from center by the radius, so")
    print("it CAN spin even a circle -- this is real physics (imagine a ball rubbing a wall),")
    print("not a bug. Shape still matters, but friction is a second source of torque.")
    for shape, label in [(Circle(radius=0.05), "circle, friction on"),
                         (Box(half_x=0.05, half_y=0.05), "box, friction on")]:
        xs, ys, thetas, omegas = run(shape, label)
        print(f"{label}: final theta={thetas[-1]:.4f} rad, max |omega|={np.abs(omegas).max():.4f} rad/s")

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True)
    for label, (xs, ys, thetas, omegas) in results.items():
        axes[0].plot(thetas, "-o", ms=3, label=label)
        axes[1].plot(omegas, "-o", ms=3, label=label)
    axes[0].set_ylabel("theta (rad)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[0].set_title("Contact-induced rotation: circle (should be ~0) vs box (should spin)")
    axes[1].set_ylabel("omega (rad/s)"); axes[1].set_xlabel("env step"); axes[1].grid(alpha=0.3)
    fig.savefig(OUT / "shape_rotation.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'shape_rotation.png'}")


if __name__ == "__main__":
    main()
