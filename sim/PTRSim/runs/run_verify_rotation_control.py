#!/usr/bin/env python3
"""Verify active rotational control (control_rotation=True): impedance
step response, admittance torque-sensing, and hybrid torque tracking --
the rotational analogues of run_verify_{impedance,admittance,hybrid_force}.py.

Still 2D: there is exactly ONE rotational DOF (the hinge about Z), so
"torque control" here means a scalar tau_des, not a general 3D wrench.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig, ObstacleSpec
from sims.shapes import Box
from envs.ptrsim_env import PTRSimEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)


def verify_impedance_rotation():
    print("=== 1. Rotational impedance step response (no obstacles) ===")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], control_rotation=True, max_step_rot=0.3,
                              state_mode="pos_vel_theta")
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    env.step([0.0, 0.0, 1.0])  # one pulse: dtheta = max_step_rot = 0.3 rad
    thetas, omegas = [], []
    for _ in range(60):
        obs, *_, info = env.step([0.0, 0.0, 0.0])
        thetas.append(obs["state"][0][4]); omegas.append(obs["state"][0][5])
    target = env._target_theta
    err = thetas[-1] - target
    print(f"target theta = {target:.4f} rad, final theta = {thetas[-1]:.4f} rad, error = {err:.5f}")
    print(f"max |omega| = {max(abs(w) for w in omegas):.4f} rad/s")
    assert np.isfinite(thetas).all(), "rotational solver diverged"
    assert abs(err) < 0.005, "should settle close to the commanded angle"
    print("OK: settles cleanly, no divergence.\n")
    return thetas, omegas, target


def verify_admittance_rotation():
    print("=== 2. Rotational admittance: off-center wall-corner contact (box catches, spins, pivots free) ===")
    # A box catching a wall's corner is a genuinely fast, evolving transient
    # (verified by tracing it: torque changes 10x within ~15 control steps,
    # faster than the filter's own ~1.4s natural period) -- there's no
    # static equilibrium to check "theta_m == torque/K_d" against here,
    # unlike the sustained-wall-push translation case. So instead of
    # assuming a steady state, INDEPENDENTLY re-integrate the exact same
    # discrete-time ODE update from the recorded torque trace and confirm
    # it reproduces the env's own theta_m trace -- this verifies the
    # integration itself is correct regardless of whether the physical
    # scenario ever settles.
    half_wall = ObstacleSpec(Box(half_x=0.1, half_y=0.25), pose=(0.35, -0.25, 0.0), name="half_wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[half_wall], max_step=0.05,
                              robot_shape=Box(half_x=0.05, half_y=0.05), control_mode="admittance",
                              control_rotation=True, contact_friction=(0.0, 0.0, 0.0))
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    torque_trace, theta_m_trace = [], []
    for _ in range(60):
        obs, *_, info = env.step([1.0, 0.0, 0.0])
        torque_trace.append(info["torque_ext"])
        theta_m_trace.append(info["theta_m"])
    print(f"torque range over the run: [{min(torque_trace):.4f}, {max(torque_trace):.4f}] N*m "
         f"(genuinely evolving, not settled -- final theta = spun clear of the corner)")

    J, B, K = cfg.admittance_inertia_rot, cfg.admittance_damping_rot, cfg.admittance_stiffness_rot
    dt_ctrl = cfg.substeps * cfg.timestep
    theta_m_ref, thetadot_m_ref = 0.0, 0.0
    replayed = []
    for tau in torque_trace:  # torque_des=0 throughout this run
        thetaddot_m = (tau - B * thetadot_m_ref - K * theta_m_ref) / J
        thetadot_m_ref += thetaddot_m * dt_ctrl
        theta_m_ref += thetadot_m_ref * dt_ctrl
        replayed.append(theta_m_ref)

    max_abs_err = max(abs(a - b) for a, b in zip(replayed, theta_m_trace))
    print(f"max |replayed_theta_m - env_theta_m| over 60 steps = {max_abs_err:.2e} rad")
    assert max_abs_err < 1e-9, "independent ODE replay should match the env's internal integration exactly"
    print("OK: the rotational admittance ODE is integrated correctly (bit-exact replay).\n")


def _corridor_obstacles():
    """A corridor slightly wider than the box robot's height (0.02 total
    clearance): both side walls constrain rotation directly, so pushing the
    box to the dead end jams it into a genuine, SUSTAINED equilibrium
    instead of the wall-corner scenario's inevitable spin-free escape
    (verified by tracing it: theta stays within +/-0.004 rad and
    self-corrects, contact sustained for 60+ steps)."""
    wall1 = ObstacleSpec(Box(half_x=0.15, half_y=0.02), pose=(0.3, -0.08, 0.0), name="w1")
    wall2 = ObstacleSpec(Box(half_x=0.15, half_y=0.02), pose=(0.3, 0.08, 0.0), name="w2")
    endwall = ObstacleSpec(Box(half_x=0.03, half_y=0.1), pose=(0.42, 0.0, 0.0), name="end")
    return [wall1, wall2, endwall]


def verify_hybrid_torque():
    print("=== 3. Hybrid torque control: commanding a desired torque via the action ===")
    # Jam the box into the corridor's dead end first (steps 0-25, motion
    # only), THEN start commanding tau_des once a stable contact
    # equilibrium is established -- the corridor bounds achievable torque
    # to a small range (~+/-0.01 N*m), so tau_des is scaled to that.
    tau_des = 0.006  # N*m

    def run(K_d_rot, n_steps=100):
        cfg = PTRSimConfig(
            init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=_corridor_obstacles(), max_step=0.05,
            robot_shape=Box(half_x=0.05, half_y=0.05), control_mode="admittance", control_rotation=True,
            action_includes_force=True, max_commanded_torque=0.02, contact_friction=(0.0, 0.0, 0.0),
            admittance_stiffness_rot=K_d_rot)
        env = PTRSimEnv(cfg)
        env.reset(seed=0)
        taus = []
        for t in range(n_steps):
            dx = 1.0 if t < 25 else 0.0
            tau_norm = (tau_des / cfg.max_commanded_torque) if t >= 25 else 0.0
            obs, *_, info = env.step([dx, 0.0, 0.0, 0.0, 0.0, tau_norm])
            taus.append(info["torque_ext"])
        return np.array(taus)

    taus_p = run(K_d_rot=2.0)    # proportional-only (config default)
    taus_i = run(K_d_rot=0.0)    # pure integrator
    print(f"proportional (K_d_rot=2.0): final torque_ext = {taus_p[-1]:.5f} N*m  (tau_des = {tau_des})")
    print(f"pure integrator (K_d_rot=0): final torque_ext = {taus_i[-1]:.5f} N*m  (tau_des = {tau_des})")
    offset_p = abs(taus_p[-1] - tau_des)
    offset_i = abs(taus_i[-1] - tau_des)
    print(f"offsets: proportional={offset_p:.5f}, integrator={offset_i:.5f}")
    assert offset_i < offset_p, "K_d_rot=0 should track tau_des at least as well as K_d_rot>0"
    print("OK: same proportional-vs-integral distinction holds for torque as it did for force.\n")
    return taus_p, taus_i


def main():
    thetas, omegas, target = verify_impedance_rotation()
    verify_admittance_rotation()
    taus_p, taus_i = verify_hybrid_torque()

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 9))
    axes[0].plot(thetas, "-o", ms=3); axes[0].axhline(target, ls="--", color="k")
    axes[0].set_title("Rotational impedance step response"); axes[0].set_ylabel("theta (rad)")
    axes[0].grid(alpha=0.3)
    axes[1].plot(omegas, "-o", ms=3, color="tab:red")
    axes[1].set_ylabel("omega (rad/s)"); axes[1].set_xlabel("env step"); axes[1].grid(alpha=0.3)
    axes[2].plot(taus_p, "-o", ms=3, label="K_d_rot=2.0 (proportional)")
    axes[2].plot(taus_i, "-o", ms=3, label="K_d_rot=0 (integrator)")
    axes[2].axhline(0.006, ls="--", color="k", label="tau_des")
    axes[2].set_title("Hybrid torque control"); axes[2].set_ylabel("sensed torque (N*m)")
    axes[2].set_xlabel("env step"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rotational_control.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'rotational_control.png'}")


if __name__ == "__main__":
    main()
