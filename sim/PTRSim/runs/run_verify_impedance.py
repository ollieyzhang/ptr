#!/usr/bin/env python3
"""Verify the impedance actuator's step response in isolation (no obstacles,
no goal): apply ONE action pulse (a single delta on the setpoint), then hold
action=0, and track how the actual position converges to that fixed target.

What "good" looks like: monotonic-ish convergence to within ~1% of the step
size in a handful of physics steps, no persistent oscillation, no overshoot
blowing past the target by more than ~solimp-scale slack. This is the basic
sanity gate before trusting ANY contact result -- if the free-space step
response is already unstable/oscillatory, contact will only make it worse.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.ptrsim_config import PTRSimConfig
from envs.ptrsim_env import PTRSimEnv

OUT = Path(__file__).resolve().parent.parent / "plots"
OUT.mkdir(exist_ok=True)


def main():
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[], max_step=0.3)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)

    step_size = 0.3  # one full-scale delta (action=1.0 * max_step) so overshoot is visible if present
    pos_hist, vel_hist, target_hist = [], [], []

    # One pulse.
    obs, *_ = env.step([1.0, 0.0])
    pos_hist.append(obs["state"][0][0]); vel_hist.append(obs["state"][0][2]); target_hist.append(env._target[0])
    # Hold at zero action, watch it settle.
    for _ in range(40):
        obs, *_ = env.step([0.0, 0.0])
        pos_hist.append(obs["state"][0][0]); vel_hist.append(obs["state"][0][2]); target_hist.append(env._target[0])

    pos = np.array(pos_hist)
    target = float(target_hist[-1])
    err = pos - target
    print(f"target = {target:.4f}")
    print(f"final position = {pos[-1]:.4f}  (error = {err[-1]:.5f}, {abs(err[-1]) / step_size * 100:.2f}% of step)")
    print(f"max overshoot past target = {max(0.0, (pos.max() - target) if step_size > 0 else 0.0):.5f}")
    print(f"max |velocity| over trace = {max(abs(v) for v in vel_hist):.4f} m/s")
    settled = [i for i, e in enumerate(err) if abs(e) < 0.01 * step_size]
    print(f"settled to <1% of step by env-step {settled[0] if settled else 'NEVER'} "
         f"(each env-step = {cfg.substeps} physics steps = {cfg.substeps * cfg.timestep * 1000:.1f} ms)")

    fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
    axes[0].plot(pos, "-o", ms=3, label="actual x")
    axes[0].axhline(target, ls="--", color="k", label="target (setpoint)")
    axes[0].set_ylabel("x position (m)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title(f"Impedance step response (kp={cfg.impedance_kp}, kv={cfg.impedance_kv})")
    axes[1].plot(vel_hist, "-o", ms=3, color="tab:red")
    axes[1].set_ylabel("x velocity (m/s)"); axes[1].set_xlabel("env step"); axes[1].grid(alpha=0.3)
    fig.savefig(OUT / "impedance_step_response.png", dpi=140, bbox_inches="tight")
    print(f"wrote {OUT / 'impedance_step_response.png'}")


if __name__ == "__main__":
    main()
