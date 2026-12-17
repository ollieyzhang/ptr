# Prerequisites: mmt_zebase

ptr is only half of the system. The robot side (ZZK API server, hybrid Cartesian compliant controller, the reset task
`PtrTaskOnlineRl`, maps and per-task demonstrations) lives in `mmt_zebase`.

## Which branch and tag

- Use the branch **`onlinerl`** of the mmt_zebase fork (history squashed, all `ptr-*` tags kept).
- **Check out the tag** for the experiment you want. The branch tip is the newest state and does **not** satisfy every
  task's gains check (for example, `place_middle_cam`'s check fails on the branch tip by design: its teleop gains differ).

```sh
git clone <mmt_zebase fork URL> mmt_zebase && cd mmt_zebase
git fetch --tags --force
git checkout ptr-place_middle_cam-gains        # or the tag in the table in tasks.md
```

The tags and what they hold (they carry the original ptr names; an extra `yan/ptr-place_small-v9` tag is a
pre-squash backup and can be ignored):

| Tag | Meaning |
|---|---|
| `ptr-place_small-v9` | the place_small setup (Jump-Start, 4D, random start) |
| `ptr-place_small-gains-tzkm0004` | place_small gains on tzkm0004 |
| `ptr-place_middle_cam-gains`, `ptr-place_large_cam-gains` | gains for the camera tasks (tzkmc0003 map and site) |
| `ptr-place_middle-gains-tzkm0004`, `ptr-place_large-gains-tzkm0004` | the camera-task gains on tzkm0004 |

Use `git show <tag>` for the message of each tag.

## The gains check (and why it can fail)

The camera-task configs call `check_zebase_gains` at start-up. It compares three things in the mmt_zebase checkout with
the same files at a git tag:

- `mmt/zebase/config/common/zzk_api_server.json` (gains for policy commands),
- `mmt/zebase/config/tzkmc/common/teleop.json` (gains for operator interventions, left and right arm),
- `max_velocity_fraction` of `teleop.json` equals `TELEOP_VELOCITY_FRACTION` (0.2).

The default tags are in the configs (`ZEBASE_GAINS_TAG`): `ptr-place_middle_cam-gains` and `ptr-place_large_cam-gains`.
Controls:

| What | How |
|---|---|
| Point ptr at the checkout | `export ZEBASE_ROOT=/path/to/mmt_zebase` (otherwise it tries `~/dev/mmt/mmt_zebase`, `~/Documents/mmt_zebase`, `~/mmt_zebase`) |
| Compare with another tag | `export PTR_ZEBASE_GAINS_TAG=<tag>`, or `--gains_tag <tag>` on `run_learner.sh`, `run_actor.sh`, `eval_actor.sh` |
| Skip (debugging only) | `PTR_SKIP_ZEBASE_GAINS_CHECK=1` |

Limits to know:

- It reads the **checkout**, not the running robot. It proves the robot's gains only if the robot runs what was deployed
  from that checkout.
- If no checkout is found it prints "NOT verified" and **continues**. Set `ZEBASE_ROOT`.
- `place_small` has no check at all. Check out the right tag yourself.
- The files compared are the tzkmc ones, also when you train on tzkm0004. On tzkm0004 use the tzkm0004 tag
  (`export PTR_ZEBASE_GAINS_TAG=ptr-place_middle-gains-tzkm0004`, or `ptr-place_large-gains-tzkm0004`) so the check compares
  against the right values. `run_learner.sh`, `run_actor.sh` and `eval_actor.sh` all take `--gains_tag TAG` (it sets
  `PTR_ZEBASE_GAINS_TAG`).

> **To confirm (Yan):** tzkm0004 default tag. The configs default to the tzkmc tags; the walkthrough run for this guide found
> the check passes on tzkm0004 only with the tzkm0004 tag. Decide whether to change the defaults per robot.

## What the robot needs besides code

The environments assume this exists on the robot PC (all outside git):

- the site map and the ptr task assets (`site.json`, `task_assets.json` point at them),
- the per-object demonstration files (arm pose above the jig) in the task assets folder,
- map annotations: `*_insertion_approach`, `*_insertion_init` frames, the object annotations
  (`small_metal_object`, `middle_metal_object`, `large_metal_object`),
- a valid **mobile-base calibration** before the first episode (done from the visualizer; the camera tasks never
  recalibrate by themselves unless you ask for it),
- the held object engaged in the magnetic gripper (engaged by hand once per run, never touched by the reset).

## Deploying mmt_zebase to the robot

Not covered here on purpose. Whoever owns the robot deploys the checked-out tag with the usual mmt_zebase procedure
(see `mmt_zebase/docs/getting_started.md`) and restarts its processes. Check afterwards that the deployed commit is the tag.
