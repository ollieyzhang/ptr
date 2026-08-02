"""Per-robot ZZK connection config with layered overrides.

Robot profiles live in ``configs/mmt/robots.yaml``. A caller selects a robot by
name and may override any field; resolution precedence is:

    CLI flag  >  env var  >  config profile  >  built-in default

Env vars honored: ``ZZK_API_CLIENT_PATH``, ``ROBOT_HOSTNAME``, ``ROBOT_PORT``.

Usage (in a script's argparse ``main``)::

    add_robot_args(parser)                 # adds --robot/--config/--zzk_api_client_path/...
    args = parser.parse_args()
    p = resolve_robot_params(args)         # -> dict of resolved params
    MmtOnlineRlEnv(MmtEnvConfig(arm=p["arm"]), fake_env=False,
                   zzk_api_client_path=p["zzk_api_client_path"],
                   robot_hostname=p["robot_hostname"], robot_port=p["robot_port"], ...)
"""
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = _REPO_ROOT / "configs" / "mmt" / "robots.yaml"

# Built-in fallbacks, used only when a field is set nowhere else.
_DEFAULTS = {
    "robot_hostname": "localhost",
    "robot_port": 8888,
    "zzk_api_client_path": None,
    "arm": "right",
    "gripper": "magnetic",
}

_ENV_KEYS = {
    "zzk_api_client_path": "ZZK_API_CLIENT_PATH",
    "robot_hostname": "ROBOT_HOSTNAME",
    "robot_port": "ROBOT_PORT",
}

# --- SpaceMouse teleoperation arm velocity limits (from mmt_zebase) -----------
# Raw per-axis arm velocity ceiling (fraction=1.0), read from mmt_zebase
# config/{tzkm,tzkmc,tzkgc}/common/teleop.json (``part_spacemouse_command_maps``
# -> arm parts ``max_translation_velocity`` / ``max_rotation_velocity``; isotropic
# x/y/z).
# NOTE: robot ``tzts`` differs (0.25 m/s on x,z only; 1.0 rad/s on y only) — if you
# run on tzts, override the per-task MAX_SPEED accordingly.
_TELEOP_MAX_TRANSLATION_VELOCITY_RAW = 0.125   # m/s, per axis
_TELEOP_MAX_ROTATION_VELOCITY_RAW = 0.2        # rad/s, per axis

# Scales the raw ceiling above down to what the operator can actually command,
# matching mmt_zebase's teleop_module.h max_velocity_fraction_ default (must be
# kept in sync with that value -- see its comment pointing back here).
TELEOP_MAX_VELOCITY_FRACTION = 0.5

# Effective teleop/demo twist ceiling used as the default action-speed limit for
# RL tasks, so the policy's command authority matches what teleop/demonstration
# collection can actually produce.
TELEOP_MAX_TRANSLATION_VELOCITY = (
    _TELEOP_MAX_TRANSLATION_VELOCITY_RAW * TELEOP_MAX_VELOCITY_FRACTION)   # m/s, per axis
TELEOP_MAX_ROTATION_VELOCITY = (
    _TELEOP_MAX_ROTATION_VELOCITY_RAW * TELEOP_MAX_VELOCITY_FRACTION)      # rad/s, per axis


def load_robots(config_path: str | Path | None = None) -> dict:
    """Load the robots YAML (``{default_robot, robots: {name: {...}}}``)."""
    import yaml
    path = Path(config_path or DEFAULT_CONFIG)
    if not path.exists():
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def add_robot_args(parser) -> None:
    """Add the robot-selection + per-field override args to an argparse parser.

    Override flags default to ``None`` so we can tell whether the user set them
    (a set flag wins over the config profile).
    """
    parser.add_argument("--robot", default=None,
                        help="Robot profile name in configs/mmt/robots.yaml "
                             "(default: file's default_robot).")
    parser.add_argument("--config", default=None,
                        help="Path to a robots YAML (default: configs/mmt/robots.yaml).")
    parser.add_argument("--zzk_api_client_path", default=None,
                        help="Override: dir with zzk_api_client.py + .so.")
    parser.add_argument("--robot_hostname", default=None, help="Override robot host/IP.")
    parser.add_argument("--robot_port", type=int, default=None, help="Override ZZK port.")
    parser.add_argument("--arm", default=None, choices=["left", "right"],
                        help="Override which arm.")


def resolve_robot_params(args=None, config_path: str | Path | None = None) -> dict:
    """Resolve connection params with CLI > env > config > default precedence.

    ``args`` is an argparse Namespace (from :func:`add_robot_args`) or ``None``.
    Returns a dict with keys: robot, robot_hostname, robot_port,
    zzk_api_client_path, arm, gripper.
    """
    cli = {k: getattr(args, k, None) for k in
           ("zzk_api_client_path", "robot_hostname", "robot_port", "arm")} if args else {}
    cfg = load_robots(config_path or getattr(args, "config", None))
    robot = getattr(args, "robot", None) or cfg.get("default_robot")
    profile = (cfg.get("robots") or {}).get(robot, {}) if robot else {}

    resolved: dict = {"robot": robot}
    for key, default in _DEFAULTS.items():
        val = cli.get(key)                                    # 1. CLI
        if val is None and key in _ENV_KEYS:                  # 2. env
            val = os.environ.get(_ENV_KEYS[key])
        if val is None:                                       # 3. config profile
            val = profile.get(key)
        if val is None:                                       # 4. built-in
            val = default
        resolved[key] = val

    if resolved["robot_port"] is not None:
        resolved["robot_port"] = int(resolved["robot_port"])
    if not resolved["zzk_api_client_path"]:
        raise ValueError(
            "zzk_api_client_path is unset. Set it in configs/mmt/robots.yaml for "
            f"robot '{robot}', or pass --zzk_api_client_path / ZZK_API_CLIENT_PATH."
        )
    return resolved
