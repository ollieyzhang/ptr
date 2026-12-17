# Deep dive: `mmt_zebase` IK solver suite

> Companion to [mmt_zebase_knowns_unkowns.md](mmt_zebase_knowns_unkowns.md) (see §B.5 for
> the high-level summary). Sibling deep-dives:
> [compliance/QP control law](mmt_zebase_compliance_control.md) and the
> [CUDA collision-detection suite](mmt_zebase_collision_detection_cuda.md).
> Reconstructed by reading the actual sources in the Bazel cache:
> `bazel-mmt_zebase/external/mmt_robot+/mmt/robot/kinematics/` (read-only upstream dep;
> edits belong in `@mmt_robot`). Line numbers are approximate — file + class/function
> names are stable.

---

## 1. Where IK sits in the control chain

IK is the stage that converts a Cartesian reference (a pose or a twist) into joint
commands. It is called by the Cartesian/compliant controllers and by the motion planners:

```
Cartesian target / compliance correction
   → DeltaPoseTrajectoryGenerator (Ruckig, jerk-limited)   [@mmt_robot/third_party/ruckig]
   → Velocity IK  (QP / OSQP, §3)  → joint positions / velocities / accelerations
   → joints_control → CANopen / Kinova cyclic  (position/velocity servo)
```

The **velocity-level QP IK (OSQP)** is the runtime workhorse; the **analytic** and
**iterative** pose solvers are used for one-shot pose targets, planning seeds, and the
custom-geometry parts (head, planar arm, wrist). See the
[compliance control-law doc](mmt_zebase_compliance_control.md) for how the outer loop feeds
this stage. **No KDL / TRAC-IK / MoveIt / OMPL** — all custom.

---

## 2. The solver suite (`@mmt_robot/mmt/robot/kinematics/`)

A deliberate mix of **analytic** closed-form solvers (fast, exact, for known geometries)
and **numerical** solvers (general). Interfaces: `inverse_kinematics.h` (pose IK) and
`velocity_inverse_kinematics.h` (velocity IK).

| Solver | Part / DOF | Method | Solutions |
|---|---|---|---|
| `SingleJointInverseKinematics` | 1 (lift / any 1-DOF) | analytic | 1 |
| `PanTiltCameraInverseKinematics` | 2 (head) | analytic (sine rule), dual | 2 |
| `Planar2DofInverseKinematics` | 2 (planar arm) | analytic, law of cosines | 2 (elbow up/down) |
| `Planar3DofInverseKinematics` | 3 (TRI arm) | analytic: 2-DOF pos + 1-DOF orient | 2 |
| `SphericalWristInverseKinematics` | 3 (wrist) | analytic (quaternion) | 2 … ∞ (gimbal lock) |
| `SixDofInverseKinematics` | 6 (arm+wrist) | analytic decomposition | up to 8 |
| `IterativeInverseKinematics` | any | numerical (Jacobian pseudo-inverse) | 1 |
| `QpVelocityInverseKinematics` | N (one part) | QP / OSQP (velocity-level) | 1 |
| `QpWholeBodyVelocityInverseKinematics` | N_total (multi-part) | QP / OSQP, weighted hierarchy | 1 |

Helper: `kinematics_utils.{h,cc}`, and `chassis_{forward,inverse}_kinematics` for the
wheeled base (steering + drive) — separate from the arm solvers.

### 2.1 Analytic solvers (closed-form)

* **`SingleJointInverseKinematics`** — one 1-DOF joint.
  - *Prismatic:* project the target translation onto the joint axis:
    `distance = joint_axis · (target_position − zero_position)`; assert negligible
    off-axis deviation; return if within limits.
  - *Revolute:* convert target to angle-axis, extract the signed angle about the joint
    axis, wrap to the nearest value within limits.

* **`PanTiltCameraInverseKinematics`** — 2-DOF head from a look-at target.
  - Verifies pan (Z) ⟂ tilt (Y) and camera-Z ⟂ tilt axis; precomputes `alpha_` (offset
    between pan axis and the plane frame).
  - In cylindrical coords `r = √(x²+y²)`, `θ = atan2(y,x)`: **pan** via
    `φ = asin(alpha_/r)` giving two solutions (`θ+φ−π`, `θ−φ`); for each, **tilt** from
    the look-at point projected into the plane frame. Picks the solution closest to the
    current joint positions.

* **`Planar2DofInverseKinematics`** — 2-link planar arm, **law of cosines**.
  - Reach check `|L1−L2| < R < L1+L2` with `R = √(x²+y²)`.
  - Elbow: `cos θ₂ = (R² − L1² − L2²)/(2·L1·L2)` → two solutions (elbow-up/-down).
  - Shoulder: `cos δ = (L1 + L2·cos θ₂)/R`, `θ₁ = atan2(y,x) ± δ`.
  - Wraps to limits, validates via FK, returns closest to initial.

* **`Planar3DofInverseKinematics`** — reuses the 2-DOF solver for position (first two
  joints → wrist point), then solves the **3rd joint for orientation** by converting the
  residual rotation to an angle about joint-2's axis. Up to 2 solutions.

* **`SphericalWristInverseKinematics`** — 3-DOF roll-pitch-roll wrist whose axes intersect
  at a point (orientation only). Analytic two-solution form from the target quaternion,
  with explicit **gimbal-lock** handling: when first/third roll axes align, only the
  sum/difference `θ₀ ± θ₂` is determined → a continuum of solutions is reported.

* **`SixDofInverseKinematics`** — full 6-DOF arm as **composition**: `Planar2Dof` (base
  positioning) + `SphericalWrist` (orientation), enumerating up to **8** branch
  combinations, validated by FK, closest-to-seed selected.

### 2.2 `IterativeInverseKinematics` (damped least squares)

General numerical solver for any chain. Newton-style loop (`SolveOnce`):

1. Update FK; compute the 6×N tip Jacobian (`PartTipJacobianInRootFrame`).
2. Pose error = position Δ and rotation Δ (angle-axis).
3. Convergence test on both position & rotation thresholds; early-exit if the deltas stop
   changing (ε-stall).
4. **Pseudo-inverse step** `Δθ = J⁺·[Δp; Δω]`, choosing the cheaper form by shape:
   `J⁺ = Jᵀ(JJᵀ)⁻¹` for redundant (N ≥ 6) and `J⁺ = (JᵀJ)⁻¹Jᵀ` otherwise; a rank /
   singularity threshold avoids inverting near singularities.
5. **Step saturation** (`max_joint_step_delta_`) + joint-limit clamping.
6. **Adaptive-tolerance fallback** (`SolveWithAdaptiveTolerance`): retries with thresholds
   relaxed by ×10ᵏ when a tight solve fails.

---

## 3. The QP velocity IK (OSQP) — the runtime workhorse

Files: `qp_velocity_inverse_kinematics.{h,cc}` (+ `_utils`), and
`qp_whole_body_velocity_inverse_kinematics.{h,cc}`.
Solver: **OSQP** via `@mmt_solvers//mmt/solvers/osqp:osqp_solver`, wrapped as
`solvers::QuadraticProgram` / `solvers::OsqpSolver` (configured ~`max 5e4` iterations,
primal-infeasibility tol `1e-3`, optional `solver_time_limit_seconds`). OSQP is an
ADMM operator-splitting QP.

**Decision variable:** joint velocities `q̇ ∈ ℝᴺ`.

**Objective** (`InitializeCosts` / `UpdateCosts`):

```
minimize   ‖J_trans·q̇ − v_target‖²          (track commanded linear velocity)
         + ‖J_rot ·q̇ − ω_target‖²          (track commanded angular velocity)
         + w_reg·‖q̇‖²                       (Tikhonov/DLS regularization)
```

`J_trans` (3×N) and `J_rot` (3×N) are recomputed from the current kinematic state each
cycle; `w_reg = qp_ik_parameters_.regularization_weight` resolves redundancy and damps
near singularities.

**Constraints** (`InitializeConstraints` / `UpdateConstraints`), all as box limits on `q̇`:

* **Velocity limit:** `−v_max ≤ q̇ᵢ ≤ v_max`.
* **Acceleration limit:** `q̇ᵢ ∈ q̇_prev ± a_max·Δt`.
* **Position-boundary gain:** shrinks the allowed velocity as a joint approaches its
  position limit — joint-limit avoidance baked into the QP (see
  `qp_velocity_inverse_kinematics_utils.cc`, `UpdateJointConstraint`). Net bound:
  `upper = min(v_max, q̇_prev + a_max·Δt, boundary(q_max))` and symmetric lower.
* **Collision-avoidance:** a pre-allocated pool of linear constraints
  (`max_allowed_collision_constraints`), toggled by `SetCollisionAvoidanceEnabled`, each
  enforcing a minimum distance to an obstacle. Distance + its Jacobian come from
  `@mmt_robot/collision_detection` — see the
  [CUDA collision-detection deep dive](mmt_zebase_collision_detection_cuda.md).

**Whole-body variant** (`QpWholeBodyVelocityInverseKinematics`): stacks all parts' `q̇`.
Parts are tagged **active** (get the twist-tracking objective — primary task) or
**whole-body** (get only regularization, so they move in the **nullspace** to assist the
active tasks). Ancestor-chain coupling is handled by a per-cost decision-variable index map
(moving the base moves the arm's frame; `PartCostsAndConstraints.chain_part_ids`). Priority
is by **cost weighting**, not a strict cascaded/hierarchical QP.

---

## 4. Notes for a from-scratch build

* **Analytic-first for known geometry.** Closed-form solvers for the 1-DOF lift, 2-DOF
  head, planar arm, and spherical wrist are exact, branch-enumerable, and cheap — worth the
  bespoke code where the geometry is fixed. The iterative solver is the general fallback.
* **QP velocity IK is the unifier.** One OSQP formulation handles redundancy resolution,
  joint/velocity/acceleration limits, joint-limit avoidance, and collision avoidance in a
  single differentiable optimization — and the same machinery scales to whole-body by
  stacking parts and weighting tasks. This is the piece most worth copying.
* **Priority by weighting, not strict hierarchy.** Simpler than a cascaded null-space QP,
  but be aware high-priority tasks are not *strictly* protected from low-priority ones —
  tune weights accordingly.
* **The Jacobian machinery (`Jᵀ`) is reusable for impedance** (main doc Part E): a torque
  controller would reuse the same Jacobians even though the QP objective changes.

---
*Copyright note: `mmt_zebase` is TRI-proprietary; this file is internal study notes.*
