# Grasping-pose shifts (place_middle_cam)

Robot tzkmc0003, right arm. Each shift is the gripper-tip pose when the object was in the
successful-insertion configuration, measured on 2026-11-03.

- Frame: `chassis_T_right_gripper_tip` (raw chassis frame, same session, so docking error Δ cancels).
- Each pose is the mean of 20 `receive_status()` samples (position std < 0.001 mm).
- Shift = pose minus the initial pose. Rotation shift is the relative rotation in chassis axes (x, y, z).
- Positions in m, orientation as roll/pitch/yaw in deg (xyz Euler), shifts in mm and deg.

## Shifts (relative to initial)

| folder | dx (mm) | dy (mm) | dz (mm) | |d| (mm) | rot x (deg) | rot y (deg) | rot z (deg) | total rot (deg) |
|---|---|---|---|---|---|---|---|---|
| `x_shift` | **-11.5** | -0.4 | -1.3 | 11.5 | -0.32 | -2.93 | -0.62 | 3.01 |
| `y_shift` | +3.4 | **-20.8** | +2.1 | 21.2 | -0.59 | -1.11 | +0.81 | 1.49 |
| `z_orn_shift5` | -0.0 | -2.3 | -0.1 | 2.3 | -0.23 | -1.56 | **-4.59** | 4.85 |
| `z_orn_shift12` | -1.5 | -4.8 | -0.8 | 5.1 | +0.16 | -0.02 | **-11.57** | 11.57 |

## Absolute poses

| name | x (m) | y (m) | z (m) | roll | pitch | yaw | dx (mm) | dy (mm) | dz (mm) | \|d\| (mm) | rot x | rot y | rot z | total rot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| initial | 0.64318 | -0.24883 | 0.98968 | -178.84 | -1.09 | -96.09 | +0.0 | +0.0 | +0.0 | 0.0 | +0.00 | +0.00 | +0.00 | 0.00 |
| y_shift | 0.64658 | -0.26964 | 0.99178 | -177.68 | -1.56 | -95.30 | +3.4 | **-20.8** | +2.1 | 21.2 | -0.59 | -1.11 | +0.81 | 1.49 |
| x_shift | 0.63173 | -0.24920 | 0.98835 | -175.89 | -1.08 | -96.77 | **-11.5** | -0.4 | -1.3 | 11.5 | -0.32 | -2.93 | -0.62 | 3.01 |
| z_orn_shift12 | 0.64164 | -0.25359 | 0.98891 | -178.85 | -0.92 | -107.66 | -1.5 | -4.8 | -0.8 | 5.1 | +0.16 | -0.02 | **-11.57** | 11.57 |
| z_orn_shift5 | 0.64315 | -0.25114 | 0.98957 | -177.26 | -1.09 | -100.71 | -0.0 | -2.3 | -0.1 | 2.3 | -0.23 | -1.56 | **-4.59** | 4.85 |

(The last eight columns repeat the shift values from the table above.)

## Caveats

- `x_shift` and `y_shift` were each intended as a ~2 cm move, but the measured moves differ from
  that. The first move (a commanded -x of 2 cm) came out mostly along chassis **-y** (-20.8 mm).
  The folder names here follow the **measured** dominant axis, not the commanded one. The
  `x_shift` pose is only 11.5 mm. Check that this mapping matches which demos you recorded where.
- The rotation shifts are not pure yaw: `z_orn_shift5` has 1.6 deg about chassis y, and
  `x_shift` has 2.9 deg about y.
- Rotation is about chassis z, which points up, and the gripper points down. `z_orn_shift*` is
  therefore a twist about the insertion axis. Yaw went clockwise seen from above.
- `z_orn_shift5` is 4.85 deg, which is about 42% of `z_orn_shift12` rather than exactly half.
- Poses are the arm's measured state, not an independent measurement of the object.
