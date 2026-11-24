# Online RL on mmt_zebase — Pick task

Task-specific reward design for **pick** (grasp success). For the common
structure (trainer, `SuccessReward` contract, ZZK observation reference, frames),
see [`mmt_zebase_online_rl_main.md`](mmt_zebase_online_rl_main.md).

Implemented in `src/ptr/rewards/pick/pick_success_classifier_state.py`
(`PickSuccessClassifier`) + `src/ptr/rewards/gripper.py`.

## Success condition

Under **quasi-static** manipulation, a grasp is successful when **both** hold on
the grasp arm:

```
grasped  ⇔  (vertical force along gravity above threshold)   # payload weight
        AND (gripper closed on the object)                   # gripper-close
```

`success_probability` returns a soft (logistic) score for the force part, gated
(×) by the boolean gripper-close condition. `is_success` thresholds it. A learned
mode can replace the heuristic behind the same interface.

---

## Force-threshold design

**Signal: the vertical force `fz` along gravity, not `|F|`.** A held object's
weight is purely vertical; `|F|` would also pick up lateral contact/friction that
is not weight. So the condition reads `fz` in a **gravity-aligned frame**.

- **Frame:** `gripper_tip_in_chassis` — gravity-aligned when the base is level
  (chassis z points up), so `fz` ≈ payload weight regardless of wrist
  orientation. `fz` is index 2 of `[fx, fy, fz, tx, ty, tz]` (`GRAVITY_AXIS`).
  ⚠️ Breaks if the base tilts / on a ramp (chassis z no longer vertical).
- **Buffer averaging:** when the observation carries the 200 Hz wrench buffer
  `(N, 6)`, the per-step value is `mean_N(wrench)` — matching the training-time
  40-sample mean. A single `(6,)` sample also works until the buffer is exposed
  to Python (see the wrench-buffer TODO in `_main`). Average the *vector* then
  take the axis (`|mean(fz)|`), never the mean of magnitudes (noise-biased).
- **Baseline (tare):** at `reset` the post-tare `fz` is captured; the score uses
  `|fz − baseline|`. Removes residual tare / tool-weight offset. Sign-agnostic:
  a held object may read +z or −z depending on the sensor axis, and `abs` after
  baseline subtraction handles either convention.
- **Score:** `p = sigmoid((|fz − baseline| − force_threshold) / force_scale)`.
  - `force_threshold` (N): payload weight at the logistic midpoint (p = 0.5).
  - `force_scale` (N): logistic width — smaller = sharper decision.

**Calibrate:** `force_threshold` / `force_scale` to the object's weight.

---

## Gripper-close design

**One unified detector** (`GripperPositionDetector`) reads the single
`gripper_position` scalar (`obs["gripper"][arm]`), because *all* mmt_zebase
grippers expose one gripper-joint position. Only the decision rule differs.

- **Robotiq / jaw gripper** — the fingers stall at the object's width, so a grasp
  lands the opening in a band: `GripperPositionDetector.robotiq((lo, hi))`
  → closed iff `lo ≤ pos ≤ hi`.
- **Magnetic gripper (`tzkm` / `tzkmc`)** — there is **no physical finger**. The
  magnet is modeled as a *virtual* revolute joint `{arm}_gripper_joint`
  (parent `{arm}_gripper_body` → child `{arm}_gripper_magswitch`), axis X, range
  `[0, 1.571]` rad. `TurnOnMagnet` drives it to `min_position` (≈0 = **ON**),
  `TurnOffMagnets` to `max_position` (≈π/2 = **OFF**). The `gripper_tip` is welded
  (`kFixed`) to the body, so the TCP pose is **unchanged** by the magnet — only
  the magswitch link rotates. Detector:
  `GripperPositionDetector.magnetic(closed_below=0.2)` → closed iff `pos ≤ cutoff`.

Semantics: gripper-close is a **hard AND** condition, so on missing data it
returns `False` ("no evidence of a grasp"), not a silent pass. `None` detector on
the reward disables the gate (force-only success).

**Calibrate:** Robotiq `(lo, hi)` to the gripper units; magnetic `closed_below`
within `[0, 1.571]` (`0.2` = "clearly toward the ON/min end").

### Why a scalar, not a frame

The magnet toggling *does* rotate a virtual frame (`gripper_magswitch`), which is
what makes the joint angle change — but that frame is not in the ZZK state rows,
whereas its angle is exposed directly as `gripper_position`. Reading the scalar is
simpler, stateless, and needs no extra plumbing.

---

## Files

**Read / modify (ptr):**
- `src/ptr/rewards/pick/pick_success_classifier_state.py` — `PickSuccessClassifier`:
  `_wrench` (buffer mean), `_force_z`, `_success_prob_heuristic`, `_gripper_gate`,
  `reset` (baseline + detector reset).
- `src/ptr/rewards/gripper.py` — `GripperCloseDetector`, `GripperPositionDetector`
  (`.robotiq` / `.magnetic`).
- `src/ptr/rewards/base.py` — `SuccessReward` contract.

**Reference (mmt_zebase — how the gripper/magnet is modeled):**
- `mmt/zebase/config/tzkm/onshape/robot_description.json` (and `tzkmc/`) —
  `{arm}_gripper_joint` (`kRevolute`, axis X, `[0, 1.571]`), `{arm}_gripper_magswitch`
  link, `{arm}_gripper_tip_weld` (`kFixed`).
- `mmt/zebase/modules/task/ptr_task.cc:1956-1985` — `TurnOnMagnet` → joint min,
  `TurnOffMagnets` → joint max; part names `left_gripper` / `right_gripper`.
- `mmt/zebase/modules/zzk_api_server/zzk_api_server_module.cc:1118-1121` —
  `gripper_position` = gripper-joint position.

---

## Pick-specific TODOs

- Calibrate `force_threshold` / `force_scale` (object weight) and the
  `GripperPositionDetector` bounds (Robotiq `(lo,hi)`; magnetic `closed_below`).
- Add the **quasi-static gate** (arm speed + within-step wrench std) and a
  **k-step hysteresis** so a single noisy step can't toggle success (smoke-test pass).
- Confirm the sign convention of `fz` for a held object (baseline + `abs` should
  cover it, but verify on hardware).
- `mode="learned"`: decide the feature frame — the offline insertion-style model
  trains in the **TCP** frame, whereas the pick heuristic uses the gravity-aligned
  frame; keep train/serve frames consistent.
