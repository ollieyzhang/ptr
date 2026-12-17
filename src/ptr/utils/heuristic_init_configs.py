#!/usr/bin/env python3
"""Generate (and load) a fixed list of random episode-start configurations.

Purpose: every method in the heuristic-baseline comparison (state machine alone,
state machine + success classifier, and the online-RL policy) must start from
the SAME random initial configurations. This file turns the reset-randomization
settings of a place config (``PlaceResetConfig.random_target_bias_*``) into a
JSON file of per-episode ``target_bias`` vectors. The envs already accept such a
vector verbatim: ``env.reset(options={"target_bias": bias})``.

Each bias is ``[x, y, z, roll, pitch, yaw]`` (m / rad), drawn the same way as
``PlaceMiddleEnv._sample_target_bias``: uniform in ``[c - r, c + r]`` per axis,
with c = ``random_target_bias_xyz_center`` (0 for rpy) and r the range entries.
The online-RL env then masks the sample to its action mode's own axes (3D / 4D /
6D). Use ``--action_mode`` to apply the same mask here; omit it for the full 6
axes (what a heuristic state machine can in principle cope with).

Usage:
    uv run python src/ptr/utils/heuristic_init_configs.py \\
        --task place_small --episodes 30 --seed 0 --action_mode 4D \\
        --out src/ptr/baselines/configs/place_small_init_seed0.json

In code:
    from src.ptr.utils.heuristic_init_configs import load_init_configs
    cfg = load_init_configs(path)
    env.reset(options={"target_bias": cfg.bias(episode_index)})
"""
from __future__ import annotations

import argparse
import importlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import sys

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:   # run as `python src/ptr/utils/heuristic_init_configs.py`: `src.ptr...` imports need the repo root
    sys.path.insert(0, str(_REPO_ROOT))

# task name -> (config module, reset-config attribute name)
_TASK_CONFIGS = {
    "place_small": ("src.ptr.config.place_small_config", "RESET_DEFAULT"),
    "place_middle_cam": ("src.ptr.config.place_middle_cam_config", "RESET_DEFAULT"),
    "place_middle": ("src.ptr.config.place_middle_config", "RESET_DEFAULT"),
    "place_large_cam": ("src.ptr.config.place_large_cam_config", "RESET_DEFAULT"),
    "place_large": ("src.ptr.config.place_large_config", "RESET_DEFAULT"),
}

# Same index sets as envs/mmt_online_rl_place_middle_env.py::_INTERVENTION_COMPONENTS.
_ACTION_MODE_AXES = {
    "3D": [0, 1, 5],
    "4D": [0, 1, 2, 5],
    "6D": [0, 1, 2, 3, 4, 5],
}

FORMAT_VERSION = 1


def effective_ranges(reset_cfg, z_center=None, z_range=None, xy_range=None, yaw_range_deg=None, y_range=None):
    """(xyz_range, xyz_center, rpy_range) of the start randomization: the reset config's own values, with the overrides applied.
    ``z_center`` / ``z_range`` (m) replace the z entries (e.g. a fixed start height relative to the seat); ``xy_range`` (m, half-width of x and y) and
    ``yaw_range_deg`` replace the x, y and yaw ranges, so that every object can use the same start randomization; giving ``xy_range`` also puts the
    x and y centers at 0 (the start is then randomized around the seat itself). ``y_range`` (m) then replaces the y half-width alone (the v9 run used x +-1 cm, y +-2 cm)."""
    xyz_range = np.asarray(reset_cfg.random_target_bias_xyz_range, np.float64).copy()
    rpy_range = np.asarray(reset_cfg.random_target_bias_rpy_range, np.float64).copy()
    xyz_center = np.asarray(reset_cfg.random_target_bias_xyz_center, np.float64).copy()
    if z_center is not None:
        xyz_center[2] = z_center
    if z_range is not None:
        xyz_range[2] = z_range
    if xy_range is not None:
        xyz_range[:2] = xy_range
        xyz_center[:2] = 0.0
    if y_range is not None:
        xyz_range[1] = y_range
    if yaw_range_deg is not None:
        rpy_range[2] = np.radians(yaw_range_deg)
    return xyz_range, xyz_center, rpy_range


def sample_biases(reset_cfg, n_episodes: int, seed: int, action_mode: str | None,
                  z_center: float | None = None, z_range: float | None = None,
                  xy_range: float | None = None, yaw_range_deg: float | None = None,
                  y_range: float | None = None) -> np.ndarray:
    """(n_episodes, 6) array of target biases drawn from ``reset_cfg``'s ranges (see ``effective_ranges`` for the overrides)."""
    xyz_range, xyz_center, rpy_range = effective_ranges(reset_cfg, z_center, z_range, xy_range, yaw_range_deg, y_range)
    center = np.concatenate([xyz_center, np.zeros(3)])
    full_range = np.concatenate([xyz_range, rpy_range])
    rng = np.random.default_rng(seed)
    biases = center + rng.uniform(-full_range, full_range, size=(n_episodes, 6))
    if action_mode is not None:
        mask = np.zeros(6, bool)
        mask[_ACTION_MODE_AXES[action_mode]] = True
        biases = np.where(mask, biases, 0.0)
    return biases


def make_init_config_file(task: str, n_episodes: int, seed: int,
                          action_mode: str | None, z_center: float | None = None,
                          z_range: float | None = None, xy_range: float | None = None,
                          yaw_range_deg: float | None = None, y_range: float | None = None) -> dict:
    module_name, attr = _TASK_CONFIGS[task]
    reset_cfg = getattr(importlib.import_module(module_name), attr)
    biases = sample_biases(reset_cfg, n_episodes, seed, action_mode, z_center, z_range, xy_range, yaw_range_deg, y_range)
    xyz_range, xyz_center, rpy_range = effective_ranges(reset_cfg, z_center, z_range, xy_range, yaw_range_deg, y_range)
    return {
        "format_version": FORMAT_VERSION,
        "task": task,
        "seed": seed,
        "action_mode": action_mode,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bias_layout": "[x, y, z (m, chassis frame), roll, pitch, yaw (rad, gripper-tip frame)]",
        "random_target_bias_xyz_range": xyz_range.tolist(),
        "random_target_bias_xyz_center": xyz_center.tolist(),
        "random_target_bias_rpy_range": rpy_range.tolist(),
        "target_bias": biases.tolist(),
    }


@dataclass(frozen=True)
class InitConfigs:
    task: str
    seed: int
    action_mode: str | None
    biases: np.ndarray   # (n, 6)
    path: Path | None = None

    def __len__(self) -> int:
        return len(self.biases)

    def bias(self, episode: int) -> tuple[float, ...]:
        """Bias for ``episode`` (0-based). Raises if the file has fewer episodes."""
        if not 0 <= episode < len(self.biases):
            raise IndexError(
                f"init-config file has {len(self.biases)} episodes, asked for {episode}")
        return tuple(float(v) for v in self.biases[episode])


def load_init_configs(path) -> InitConfigs:
    path = Path(path)
    data = json.loads(path.read_text())
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format_version {data.get('format_version')!r}")
    biases = np.asarray(data["target_bias"], np.float64)
    if biases.ndim != 2 or biases.shape[1] != 6:
        raise ValueError(f"{path}: target_bias must be (n, 6), got {biases.shape}")
    return InitConfigs(task=data["task"], seed=int(data["seed"]),
                       action_mode=data.get("action_mode"), biases=biases, path=path)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(_TASK_CONFIGS))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--action_mode", choices=sorted(_ACTION_MODE_AXES), default=None,
                   help="Zero the axes this online-RL action mode cannot command "
                        "(same mask the RL env applies). Default: keep all 6 axes.")
    p.add_argument("--z_center", type=float, default=None,
                   help="Start height above the seat in m (chassis z up); replaces the config's z center.")
    p.add_argument("--z_range", type=float, default=None,
                   help="Half-width of the start height in m; replaces the config's z range (0 = a fixed height).")
    p.add_argument("--xy_range", type=float, default=None,
                   help="Half-width of the x and y start offsets in m; replaces the config's ranges and puts the x, y centers at 0.")
    p.add_argument("--y_range", type=float, default=None,
                   help="Half-width of the y start offset in m, replacing the y entry of --xy_range (x keeps --xy_range).")
    p.add_argument("--yaw_range_deg", type=float, default=None,
                   help="Half-width of the yaw start offset in degrees; replaces the config's yaw range.")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite (the list must stay fixed "
                         f"across methods). Delete it by hand or choose another name.")
    data = make_init_config_file(args.task, args.episodes, args.seed, args.action_mode,
                                 args.z_center, args.z_range, args.xy_range, args.yaw_range_deg, args.y_range)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    b = np.asarray(data["target_bias"])
    print(f"wrote {out}: {len(b)} episodes, task={args.task}, seed={args.seed}, "
          f"action_mode={args.action_mode}")
    print("per-axis min/max (x y z m; roll pitch yaw deg):")
    for name, lo, hi, scale in zip("x y z roll pitch yaw".split(), b.min(0), b.max(0),
                                   [1, 1, 1, 57.29578, 57.29578, 57.29578]):
        print(f"  {name:5s} {lo * scale:+8.3f} .. {hi * scale:+8.3f}")


if __name__ == "__main__":
    main()
