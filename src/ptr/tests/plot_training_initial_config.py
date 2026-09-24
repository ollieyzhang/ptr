#!/usr/bin/env python3
"""
Plot the per-episode "initial configuration" (gripper-tip pose right after
env.reset(), chassis + jig frame) recorded during an online-RL TRAINING run
by mmt_online_rl.py's actor()/train_single_process() -- see that module's
_initial_config_row. This is the SAME check tests/reset_robot.py's
--iterations does standalone BEFORE training, now applied to the actual
episodes a policy trained on, via the exact same tests/util.py plotting code.

Usage:
    uv run python src/ptr/tests/plot_training_initial_config.py \\
        --task place \\
        --csv src/ptr/training/outputs/place_ckpt/onlinerl_actor_initial_config_place_20260922_101417.csv
"""
import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.tests import util
from src.ptr.tests.reset_robot import TASKS, _chassis_random_bias_range, _jig_reference_range


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True,
                   help="Path to an onlinerl_actor_initial_config_*.csv or "
                        "onlinerl_single_process_initial_config_*.csv (under the "
                        "run's --checkpoint_path -- see mmt_online_rl.py).")
    p.add_argument("--task", required=True, choices=sorted(TASKS),
                   help="Which task's own config to read the reference ranges from "
                        "(random_target_bias_* for chassis frame, STATE_RANGE/"
                        "ORIENTATION_RANGE for jig frame) -- see reset_robot.py's "
                        "_chassis_random_bias_range/_jig_reference_range, the SAME "
                        "helpers --iterations uses.")
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    poses, jig_poses = util.load_pose_csv(csv_path)
    xy_range_mm, yaw_range_deg = _chassis_random_bias_range(args.task)
    jig_xy_range_mm, jig_yaw_range_deg = _jig_reference_range(args.task)

    out_path = csv_path.with_suffix(".png")
    util.plot_initial_configuration_spread(
        poses, out_path, jig_poses=jig_poses,
        title=f"{args.task}: training episode-reset pose spread ({len(poses)} episodes)",
        xy_range_mm=xy_range_mm, yaw_range_deg=yaw_range_deg,
        jig_reference_xy_mm=jig_xy_range_mm, jig_reference_yaw_deg=jig_yaw_range_deg)
    n_jig = 0 if jig_poses is None else len(jig_poses)
    print(f"[plot_training_initial_config] {csv_path} "
          f"({len(poses)} episodes, {n_jig} with valid jig-frame pose) -> {out_path}")


if __name__ == "__main__":
    main()
