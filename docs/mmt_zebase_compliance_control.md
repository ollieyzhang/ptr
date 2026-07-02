# Deep dive: `mmt_zebase` compliance / hybrid-force control law

> Companion to [mmt_zebase_knowns_unkowns.md](mmt_zebase_knowns_unkowns.md) (see §B.6 for
> the high-level summary, and Part E for the impedance-control TODO). Sibling deep-dives:
> [IK solver suite](mmt_zebase_ik_solvers.md) and the
> [CUDA collision-detection suite](mmt_zebase_collision_detection_cuda.md).
> Reconstructed by reading the actual sources in the Bazel cache:
> `bazel-mmt_zebase/external/mmt_behavior+/mmt/behavior/behavior_control/` (read-only
> upstream dep; edits belong in `@mmt_behavior`). Line numbers are approximate — file +
> class/function names are stable.

---

## 1. The execution pipeline (who calls whom)

The compliant/Cartesian controllers do **not** command torque. They run an **outer loop**
that produces a corrected Cartesian reference, which is turned into joint commands by IK +
a jerk-limited trajectory generator, and only then sent to the position/velocity servo:

```
wrist F/T + pose/vel error
   → HybridCartesianController   (admittance law §2; + passivity §3 + notch §4 + safety §5)
   → desired Cartesian accel → integrated to desired Cartesian velocity/pose (× cycle_time)
   → DeltaPoseTrajectoryGenerator (Ruckig, jerk-limited)   [@mmt_robot/third_party/ruckig]
   → Velocity IK  (QP / OSQP)  → joint positions / velocities / accelerations
   → joints_control → CANopen / Kinova cyclic  (position/velocity servo)
```

Two external libraries dominate this chain (both verified from BUILD deps / `third_party`):
**OSQP** (ADMM QP behind velocity IK — see the [IK deep dive](mmt_zebase_ik_solvers.md)) and
**Ruckig** (time-optimal, jerk-limited online trajectories, `@mmt_robot/third_party/ruckig`).
There is **no rigid-body dynamics / torque term anywhere** in this chain — the whole stack
is position/velocity-commanded, and compliance is realized as outer-loop admittance.

---

## 2. The compliance / admittance control law (`behavior_action_control_utils.cc`)

Compliance is **admittance** (force → motion), implemented as a hybrid Cartesian law with
three independent **6×6 gain matrices**. Core update, per cycle, in the control frame
(`ComputeHybridCartesianVelocity`):

```
a_desired = a_ref                              (reference accel from the trajectory)
          + K_wrench·(F_meas − F_target)       ← admittance  (this IS the compliance)
          − K_pose ·(x_current − x_ref)        ← Cartesian stiffness (position tracking)
          − K_vel  ·(v_current − v_ref)        ← Cartesian damping

v_desired += a_desired · cycle_time            (then integrated again to a desired pose)
```

* **`wrench_gain_matrix` (K_wrench)** maps wrench error → motion; non-zero exactly when
  "compliance enabled". Units s/N (force) and s/(N·m) (torque); off-diagonal terms allow
  axis cross-coupling.
* **`pose_gain_matrix` / `velocity_gain_matrix`** give Cartesian stiffness / damping. High
  K_wrench + low K_pose on an axis ⇒ **force-controlled**; the opposite ⇒
  **position-controlled**. The matrices therefore act as a **hybrid position/force
  selection** across the 6 Cartesian axes.
* **Reference accel `a_ref`** comes from the Ruckig-based trajectory (the commanded
  motion), so compliance is superimposed on a smooth nominal path.

### 2.1 Measured-wrench pipeline (wrist F/T → control frame)

1. Raw wrench in the sensor frame from the **wrist F/T sensor**.
2. Tare offset applied → `tared_wrench_in_sensor`.
3. Transform sensor → tip → TCP:
   `tared_wrench_at_tcp = tip_T_tcp.Inverse() · base_T_tip.Inverse() · base_T_sensor · tared_wrench_in_sensor`.
4. Rotate into the control frame:
   `wrench_at_tcp_in_frame = frame_T_tcp_current.rotation() · wrench_at_tcp`.
5. If `offset_initial_wrench`, the first measured wrench is captured and subtracted as a
   bias (`wrench_delta −= initial_wrench`) — a run-time tare.

### 2.2 Output handling & handoff

* **Output is Cartesian velocity/pose, not torque.** The desired velocity is **clamped**
  against the measured velocity (≈`0.1 m/s`, `0.5 rad/s` max step) for safety, integrated
  to a desired pose, then handed to `DeltaPoseTrajectoryGenerator` →
  velocity IK ([IK deep dive §3](mmt_zebase_ik_solvers.md)) → joint pos/vel/accel.

### 2.3 Dual-arm compliance (`kDualLeader` / `kDualFollower`)

Uses the `*_shared_target` gain matrices and computes an **internal-stress wrench** from
the two arms' measured forces (force **sum** for shared motion vs. force **difference** for
internal stress), retaining only the normal (compression/tension) component so the pair can
hold an object compliantly without fighting itself.

---

## 3. Passivity controller (time-domain passivity / energy tank)

`ApplyPassivityController` guards a chosen set of axes with a **time-domain passivity
approach (TDPA)** energy tank (à la Hannaford & Ryu):

* Integrate mechanical power `P = F·v` (+ a dissipation term) into an energy state **E**,
  **capped at `E_max` (Joules)**.
* If the tank would go negative (the controller is about to *inject* energy → risk of
  instability), compute a damping factor **γ** from the deficit, **bounded by `gamma_max`
  (Watts)**: `γ = −E / Σ(v²/gain)`, `γ = min(γ, gamma_max)`.
* Subtract `γ·v` from the desired velocity/acceleration on those axes.

Net effect: **adaptive damping that engages only when needed** to keep the interaction
provably passive (stable) during contact — cheaper and less conservative than always-on
damping.

---

## 4. Notch filter (contact-oscillation suppression)

`ApplyNotchFilters` runs a per-axis **second-order biquad IIR notch** on the desired
Cartesian velocity:

```
y[n] = b0·x[n] + b1·x[n−1] + b2·x[n−2] − a1·y[n−1] − a2·y[n−2]
```

Coefficients from center frequency `f_c` + bandwidth (Q = f_c/BW,
`α = sin(ω_c)/(2Q)`, standard RBJ notch form). Two modes:

* **Fixed** — `center_frequency_hz` set once.
* **Adaptive** — a **zero-crossing detector** over a rolling buffer (~64 samples) estimates
  the dominant oscillation frequency once the signal amplitude exceeds
  `adaptive_amplitude_threshold`, and re-tunes the notch when the estimate shifts >10%.

Used to kill limit-cycle chatter during stiff contact.

---

## 5. Safety envelopes (enforced in the same loop)

* **Pose deviation limits** — if the tip drifts past
  `pose_deviation_limit_{translation,rotation}`, the *outward* velocity component is clamped
  with a `v = √(2·a·d)` deceleration profile (`*_deceleration_to_deviation_limit`) so it
  eases to the boundary instead of hitting it. Tangential motion is preserved.
* **Yield limits** — hard clamp on the pose-error term (`enable_yield_limit`,
  `yield_limit_{translation,rotation}`): maximum compliant deformation.
* **Guarded moves** (`EndConditions`) — measured wrench over `stop_force_torque_threshold`
  ⇒ graceful `RequestStop()`; over `fault_force_torque_threshold` ⇒ fault. Plus
  `fault_on_collision` / `fault_on_ik_failure` / `max_time_seconds`. Outcomes are recorded
  bit-by-bit in `CompletionChecklist` (`stop_force_torque_exceeded`,
  `fault_force_torque_exceeded`, `target_ik_failed`, `stopped_due_to_self_collision`, …).

---

## 6. Control-rate & output summary

* Single unified `cycle_time_seconds_` (set at `BehaviorControl` construction) is used
  throughout: admittance integration, notch sample time, passivity power integration.
* **Output type: Cartesian velocity → pose → joint position/velocity/acceleration.** Never
  joint torque. This is the concrete confirmation that the platform is an **outer-loop
  admittance** architecture on top of position/velocity servos.

| Component | Law | Output | Purpose |
|---|---|---|---|
| Admittance | `K_wrench·(F − F_target)` | Δv | compliance to external wrench |
| Stiffness | `−K_pose·(x − x_ref)` | Δa | pose tracking |
| Damping | `−K_vel·(v − v_ref)` | Δa | stability |
| Passivity | `E = ∫P dt`, `γ = −E/Σ(v²/gain)` if E<0 | Δa damping | provable passivity on contact |
| Notch | biquad IIR (fixed/adaptive) | filtered Δv | resonance suppression |
| Deviation limit | `v = √(2ad)` clamp | clamped Δv | bound drift |
| Yield limit | clamp(Δx, ±limit) | bounded Δx | bound deformation |
| Guarded stop/fault | wrench vs thresholds | stop / fault | contact safety |
| Velocity IK | OSQP QP | joint q̇ | Cartesian→joint |
| Trajectory gen | Ruckig | jerk-limited ref | smooth motion |

---

## 7. Implication for impedance control (see main doc Part E)

This confirms an **admittance** architecture layered on position/velocity control, with a
rich, reusable safety/stability toolbox (passivity, notch, deviation/yield, guarded moves)
— *but all expressed on motion commands*. Moving to true **impedance** would add a parallel
**torque-output** path: the OSQP Jacobian machinery (`Jᵀ`) and Ruckig references can be
reused, but the §2 admittance law would be replaced by a torque law
`τ = Jᵀ(K·Δx + D·Δẋ) + gravity/Coriolis comp`, and the passivity/notch blocks would need
to act in torque space. Note the stack has **no dynamics model** today (no inertia tensor
in `robot_description`, no RNEA) — see Part E of the main doc.

---
*Copyright note: `mmt_zebase` is TRI-proprietary; this file is internal study notes.*
