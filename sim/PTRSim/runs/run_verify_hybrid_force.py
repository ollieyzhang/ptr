#!/usr/bin/env python3
"""Verify the "full version": hybrid motion/force control via
action_includes_force -- the agent commands BOTH a motion delta (push
toward/into the wall) AND a desired contact force F_des, and we check how
closely the sensed F_ext tracks F_des at steady state.

Key theoretical point, checked rather than assumed: with K_d > 0 the
admittance law is a proportional-only map from force error to x_m, which
(like any P-controller facing a finite-stiffness "load", here the wall's
own contact compliance in series with the virtual spring) leaves a
steady-state offset between F_ext and F_des. Setting K_d = 0 removes the
restoring spring term entirely, turning the law into a pure integrator of
the force error (M_d*x_m'' + B_d*x_m' = F_ext - F_des) -- which, if it
reaches ANY steady state (x_m' = 0), can only do so with F_ext == F_des
exactly. We verify both regimes rather than assume the second one works.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig, rect_obstacle
from envs.ptrsim_env import PTRSimEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)

F_DES = -10.0  # N, "push into the wall with 10 N"


def run(K_d, n_steps=150):
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(
        init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05,
        control_mode="admittance", action_includes_force=True, max_commanded_force=20.0,
        admittance_stiffness=(K_d, K_d), admittance_damping=(20.0, 20.0), admittance_mass=(1.0, 1.0))
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    xs, force_exts = [], []
    for t in range(n_steps):
        # Push toward/through the wall for the first 20 steps (to make and
        # sustain contact), then hold position (motion=0) while commanding
        # the desired force via the action's force channel every step.
        dx = 1.0 if t < 20 else 0.0
        obs, *_, info = env.step([dx, 0.0, F_DES / cfg.max_commanded_force, 0.0])
        xs.append(obs["state"][0][0])
        force_exts.append(info["force_ext"][0])
    env.close()
    return np.array(xs), np.array(force_exts)


def main():
    results = {}
    for K_d, label in [(20.0, "K_d=20 (proportional-only)"), (0.0, "K_d=0 (pure integrator)")]:
        xs, force_exts = run(K_d)
        results[label] = (xs, force_exts)
        final_f = force_exts[-1]
        offset = final_f - F_DES
        print(f"{label}: final x={xs[-1]:.4f}  final F_ext={final_f:.3f} N  "
             f"F_des={F_DES} N  offset={offset:.3f} N  ({'DIVERGED' if not np.isfinite(final_f) else 'stable'})")

    prop_offset = abs(results["K_d=20 (proportional-only)"][1][-1] - F_DES)
    integ_offset = abs(results["K_d=0 (pure integrator)"][1][-1] - F_DES)
    print(f"\nproportional-only offset = {prop_offset:.3f} N,  pure-integrator offset = {integ_offset:.4f} N")
    assert integ_offset < 0.1, f"K_d=0 should track F_des almost exactly, got offset={integ_offset:.3f} N"
    assert prop_offset > integ_offset, "K_d>0 should leave a strictly larger steady-state offset than K_d=0"
    print("CONFIRMED: K_d=0 (integral action) achieves exact force tracking; "
         "K_d>0 (proportional-only) leaves a real, expected steady-state offset.")

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True)
    for label, (xs, force_exts) in results.items():
        axes[0].plot(xs, "-o", ms=3, label=label)
        axes[1].plot(force_exts, "-o", ms=3, label=label)
    axes[0].axhline(0.20, ls=":", color="gray"); axes[0].set_ylabel("robot x (m)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[0].set_title(f"Hybrid motion/force control: commanding F_des={F_DES} N into the wall")
    axes[1].axhline(F_DES, ls="--", color="k", label="F_des")
    axes[1].set_ylabel("sensed F_ext (N)"); axes[1].set_xlabel("env step")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.savefig(OUT / "hybrid_force_control.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'hybrid_force_control.png'}")


if __name__ == "__main__":
    main()
