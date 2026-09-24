#!/usr/bin/env bash
set -euo pipefail

# Read the current base pose and end-effector tip pose from a real (or
# loopback) mmt_zebase robot over the ZZK API. READ-ONLY: opens one
# zzk_api_client connection, calls receive_status() once, and disconnects --
# it never sends a command, so it is safe to run at any time (including
# mid-teleop or mid-episode).
#
# Uses the same STATE_POSE_ROWS layout as
# ../envs/mmt_online_rl_env.py::STATE_POSE_ROWS (keep in sync with it if that
# ever changes -- that file is the source of truth this mirrors) and the same
# zzk_api_client used by MmtOnlineRlEnv / src/ptr/config/robots.yaml.
#
# Usage:
#   bash read_robot_pose.sh [ROBOT_HOST] [ARM] [PORT]
# Examples:
#   bash read_robot_pose.sh                        # tzkm0004, right arm, port 8888
#   bash read_robot_pose.sh tzkm0004 left
#   bash read_robot_pose.sh localhost right 8888   # loopback sim
#
# Prints (all poses [x,y,z,rx,ry,rz], meters/radians, fixed-RPY):
#   base pose        -- local_T_chassis       (odometry-local frame)
#   arm tip pose     -- chassis_T_<arm>_arm_tip      (chassis frame)
#   gripper tip pose -- chassis_T_<arm>_gripper_tip  (chassis frame, the TCP)
#
# NOTE: a raw TCP connect-then-disconnect to the ZZK port (e.g. bare
# `nc`/`/dev/tcp` probing) crashes zzk_api_server_process (SIGABRT/SIGSEGV on
# a client that never completes the handshake) -- always go through
# zzk_api_client (as this script does), never probe the port directly.
#
# Override locations via environment:
#   ZEBASE_ROOT  mmt_zebase Bazel workspace (auto-detected if unset)
#   BAZEL        bazel launcher (auto-detected: prefers bazelisk over old bazel)
#   TIMEOUT      seconds to wait for a status reply (default 20)
ROBOT_HOST="${1:-tzkm0004}"
ARM="${2:-right}"
PORT="${3:-8888}"
TIMEOUT="${TIMEOUT:-20}"

if [[ "$ARM" != "left" && "$ARM" != "right" ]]; then
  echo "ERROR: ARM must be 'left' or 'right', got '${ARM}'." >&2
  exit 1
fi

# Append .local (mDNS) unless the host is "localhost", already carries a
# domain, or is an IP -- same rule as show_log_list.sh/download_logs_from_robot.sh.
if [[ "$ROBOT_HOST" != "localhost" && "$ROBOT_HOST" != *.* ]]; then
  ROBOT_HOST="${ROBOT_HOST}.local"
fi

# mmt_zebase Bazel workspace, auto-detected the same way download_logs_from_robot.sh does.
ZEBASE_ROOT="${ZEBASE_ROOT:-$HOME/dev/mmt/mmt_zebase}"
if [[ ! -d "$ZEBASE_ROOT" ]]; then
  for candidate in "$HOME/Documents/mmt_zebase" "$HOME/mmt_zebase"; do
    if [[ -d "$candidate" ]]; then
      ZEBASE_ROOT="$candidate"
      break
    fi
  done
fi
if [[ ! -d "$ZEBASE_ROOT" ]]; then
  echo "ERROR: mmt_zebase workspace not found. Set ZEBASE_ROOT to your checkout." >&2
  exit 1
fi

# Pick a Bazel launcher. mmt_zebase uses bzlmod (MODULE.bazel) and pins a modern
# Bazel via .bazeliskrc, so an old system `bazel` (e.g. /usr/bin/bazel 3.5.1)
# fails with "run is only supported from within a workspace". Prefer bazelisk.
BAZEL="${BAZEL:-}"
if [[ -z "$BAZEL" ]]; then
  if command -v bazelisk >/dev/null 2>&1; then
    BAZEL="bazelisk"
  elif [[ -x "$HOME/bazelisk-linux-amd64" ]]; then
    BAZEL="$HOME/bazelisk-linux-amd64"
  else
    BAZEL="bazel"
  fi
fi

CLIENT_SO_DIR="$ZEBASE_ROOT/bazel-bin/mmt/zebase/clients"
if [[ ! -f "$CLIENT_SO_DIR/zzk_api_ctypes_client.so" ]]; then
  echo "Building zzk_api_client (zzk_api_ctypes_client.so)..." >&2
  (cd "$ZEBASE_ROOT" && "$BAZEL" build //mmt/zebase/clients:zzk_api_ctypes_client.so)
fi

echo "Reading pose from ${ROBOT_HOST}:${PORT} (arm=${ARM})..." >&2

PYTHONPATH="$ZEBASE_ROOT/mmt/zebase/clients:${PYTHONPATH:-}" \
  timeout "$TIMEOUT" python3 - "$ROBOT_HOST" "$PORT" "$ARM" "$CLIENT_SO_DIR" <<'PY'
import sys
import time

robot_host, port, arm, client_so_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

from zzk_api_client import ZzkApiClient

# Row layout of the ZZK status "state" (11, 6) matrix -- mirrors
# src/ptr/envs/mmt_online_rl_env.py::STATE_POSE_ROWS; keep in sync with it.
STATE_POSE_ROWS = {
    "local_T_chassis": 0,
    "chassis_T_left_arm_tip": 2,
    "chassis_T_right_arm_tip": 4,
    "chassis_T_left_gripper_tip": 7,
    "chassis_T_right_gripper_tip": 8,
}

client = ZzkApiClient(robot_host, port, file_path=client_so_dir)
time.sleep(1.0)   # let the first status arrive before reading it
status = client.receive_status()
state = status["state"]


def fmt(row_key):
    vals = state[STATE_POSE_ROWS[row_key]]
    return "[" + ", ".join(f"{v:.4f}" for v in vals) + "]"


print(f"timestamp: {status.get('timestamp')}")
print(f"base pose (local_T_chassis) [x,y,z,rx,ry,rz]: {fmt('local_T_chassis')}")
print(f"{arm} arm tip pose (chassis frame): {fmt(f'chassis_T_{arm}_arm_tip')}")
print(f"{arm} gripper tip pose (chassis frame): {fmt(f'chassis_T_{arm}_gripper_tip')}")
PY
