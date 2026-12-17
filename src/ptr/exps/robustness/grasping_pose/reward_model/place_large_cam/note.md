# Grasping-pose shifts (place_large_cam)

Robot tzkmc0003, right arm. Each shift is the gripper-tip pose when the object was in the
successful-insertion configuration, measured on 2026-11-03.

- Frame: `chassis_T_right_gripper_tip` (raw chassis frame, same session, so docking error Δ cancels).
- Each pose is the mean of 20 `receive_status()` samples (position std < 0.001 mm).
- Shift = pose minus the initial pose. Rotation shift is the relative rotation in chassis axes (x, y, z).
- Positions in m, orientation as roll/pitch/yaw in deg (xyz Euler), shifts in mm and deg.
- Demos: 2 episodes per shift, in `<folder>/demos/{raw,dataset,camera_frames}`. Episode numbers
  are the original ones from the recording session (y_shift 000-001, xy_shift 002-003,
  z_orn_shift12 004-005, z_orn_shift5 006-007). `camera_report.json` here covers all 8 episodes.

## Shifts (relative to initial)

| folder | dx (mm) | dy (mm) | dz (mm) | \|d\| (mm) | rot x (deg) | rot y (deg) | rot z (deg) | total rot (deg) |
|---|---|---|---|---|---|---|---|---|
| `y_shift` | +0.3 | **-25.1** | +4.8 | 25.5 | +0.31 | +0.37 | +2.35 | 2.40 |
| `xy_shift` | **+13.9** | -28.9 | +8.2 | 33.1 | +0.34 | +0.96 | -1.21 | 1.58 |
| `z_orn_shift12` | +1.5 | -11.0 | +6.6 | 12.9 | +0.95 | -0.34 | **-10.18** | 10.23 |
| `z_orn_shift5` | +4.2 | -4.9 | +4.1 | 7.6 | +1.25 | +0.31 | **-7.23** | 7.34 |

## Absolute poses

| name | x (m) | y (m) | z (m) | roll | pitch | yaw |
|---|---|---|---|---|---|---|
| initial | 0.50459 | -0.18678 | 0.91983 | -177.27 | -4.80 | -90.09 |
| y_shift | 0.50490 | -0.21184 | 0.92461 | -177.64 | -4.48 | -87.71 |
| xy_shift | 0.51851 | -0.21565 | 0.92798 | -178.24 | -4.47 | -91.22 |
| z_orn_shift12 | 0.50606 | -0.19778 | 0.92646 | -177.02 | -3.82 | -100.28 |
| z_orn_shift5 | 0.50876 | -0.19169 | 0.92396 | -177.66 | -3.57 | -97.29 |

## Caveats

- `xy_shift` is not a pure x move. It was measured with the y offset from the first shift still in
  place: relative to `y_shift` it is +13.6 mm in x and -3.8 mm in y. Relative to the initial pose
  it is (+13.9, -28.9, +8.2) mm. That is why the folder is called `xy_shift` here, not `x_shift`
  as in place_middle_cam.
- The first reading of the y move (33 mm) was too large and was redone. `y_shift` is the second
  reading (25.1 mm), which is still larger than the 20.8 mm y shift in place_middle_cam.
- `z_orn_shift5` is 7.34 deg, which is about 72% of `z_orn_shift12` (10.23 deg), not half.
  In place_middle_cam the same pair was 4.85 / 11.57 deg (42%).
- The rotation shifts are mostly yaw about chassis z, in the same direction (clockwise seen from
  above). Chassis z points up and the gripper points down, so this is a twist about the
  insertion axis. They also carry position changes of 7.6 mm and 12.9 mm, larger than in
  place_middle_cam (2.3 and 5.1 mm).
- Every shift also has 4-8 mm of z change and 1-2 deg of small tilt, probably from the manual move.
- Poses are the arm's measured state, not an independent measurement of the object.
