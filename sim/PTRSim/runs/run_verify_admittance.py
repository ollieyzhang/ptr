#!/usr/bin/env python3
"""Verify the minimal admittance layer (control_mode="admittance", F_des=0):
drive the setpoint through a wall exactly like run_verify_contact.py, but
now with a stiff inner tracker (inner_kp=400) and a much softer virtual
admittance law (K_d=20) providing the actual compliance.

What "correct" looks like, checked against the closed-form steady state:
at rest, x_m'' = x_m' = 0, so the admittance law collapses to
K_d * x_m = F_ext - F_des (F_des=0 here) -- i.e. x_m_final should equal
F_ext_final / K_d, independent of the (self-consistent, not closed-form)
equilibrium position itself. This is the admittance analogue of the
impedance test's "steady force == kp*(setpoint-x)" check.

Also plots impedance vs admittance side by side on the SAME wall scenario
to make the qualitative behavioral difference visible: admittance's
compliance is governed by K_d (independent of how stiff the inner tracker
is), whereas impedance's compliance IS the actuator's own kp.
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


def run(control_mode, n_steps=80, **kwargs):
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle],
                              max_step=0.05, control_mode=control_mode, **kwargs)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    xs, force_exts, x_ms = [], [], []
    for _ in range(n_steps):
        obs, *_, info = env.step([1.0, 0.0])
        xs.append(obs["state"][0][0])
        force_exts.append(info["force_ext"][0])
        x_ms.append(info["x_m"][0])
    env.close()
    return cfg, np.array(xs), np.array(force_exts), np.array(x_ms)


def main():
    cfg, xs, force_exts, x_ms = run("admittance")
    print(f"final robot x = {xs[-1]:.4f}")
    assert np.isfinite(xs).all(), "solver diverged"
    assert xs.max() < 0.46, "tunneled through the wall"

    K_d = cfg.admittance_stiffness[0]
    f_final, xm_final = force_exts[-1], x_ms[-1]
    predicted_xm = f_final / K_d
    print(f"F_ext (final) = {f_final:.4f} N,  x_m (final) = {xm_final:.5f} m,  "
         f"predicted x_m = F_ext/K_d = {predicted_xm:.5f} m")
    rel_err = abs(xm_final - predicted_xm) / max(abs(predicted_xm), 1e-9)
    print(f"relative error = {rel_err * 100:.2f}%")
    assert rel_err < 0.05, "steady-state x_m should match F_ext/K_d (the admittance law's own equilibrium)"
    print("CONFIRMED: admittance filter's steady state matches its closed-form equilibrium.\n")

    # Side-by-side vs impedance on the identical scenario.
    _, xs_imp, force_imp, _ = run("impedance")
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True)
    axes[0].plot(xs_imp, "-o", ms=3, label="impedance (kp=40)")
    axes[0].plot(xs, "-o", ms=3, label="admittance (inner_kp=400, K_d=20)")
    axes[0].axhline(0.20, ls=":", color="tab:red", label="expected contact stop (wall - robot radius)")
    axes[0].set_ylabel("robot x (m)"); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)
    axes[0].set_title("Impedance vs admittance: same wall scenario, same task-level compliance target")
    axes[1].plot(force_imp, "-o", ms=3, label="impedance F_ext")
    axes[1].plot(force_exts, "-o", ms=3, label="admittance F_ext")
    axes[1].set_ylabel("sensed force (N)"); axes[1].set_xlabel("env step"); axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3)
    fig.savefig(OUT / "admittance_vs_impedance.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'admittance_vs_impedance.png'}")


if __name__ == "__main__":
    main()
