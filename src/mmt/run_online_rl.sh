#!/bin/bash
# =============================================================================
# Online-RL runner for ptr on mmt_zebase — config + execution wrapper.
#
# Mirrors vla_foundry's run_mmt_inference_policy.sh, but drives ptr's
# OnlineRLTrainer and runs inside ptr's uv env (`uv run`). Sets the GPU-sharing
# env vars so JAX/TF don't grab all VRAM (torch reward is CPU, so the GPU is
# JAX's alone).
#
# Usage (on the robot, after `uv sync --frozen`):
#   ./run_online_rl.sh                                   # defaults below
#   ZZK_API_CLIENT_PATH=/opt/zzk_client ./run_online_rl.sh
#   ./run_online_rl.sh --robot_hostname localhost --zzk_api_client_path /opt/zzk_client
# =============================================================================
set -euo pipefail

# --- Robot / ZZK settings ----------------------------------------------------
ZZK_API_CLIENT_PATH="${ZZK_API_CLIENT_PATH:-/PATH/TO/ZZK_API_CLIENT_DIR}"  # must be set
ROBOT_HOSTNAME="${ROBOT_HOSTNAME:-localhost}"
ROBOT_PORT="${ROBOT_PORT:-8888}"

# --- Compute ----------------------------------------------------------------
# torch (reward) runs on CPU in the online-RL env; JAX owns the GPU.
DEVICE="${DEVICE:-cpu}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"

# --- GPU sharing (JAX / TF) --------------------------------------------------
# Exported (not just set) so the child Python process inherits them.
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export TF_FORCE_GPU_ALLOW_GROWTH="${TF_FORCE_GPU_ALLOW_GROWTH:-true}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

# --- CLI overrides (highest priority) ---------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        --zzk_api_client_path) ZZK_API_CLIENT_PATH="$2"; shift 2 ;;
        --robot_hostname)      ROBOT_HOSTNAME="$2";      shift 2 ;;
        --robot_port)          ROBOT_PORT="$2";          shift 2 ;;
        --device)              DEVICE="$2";              shift 2 ;;
        --log_level)           LOG_LEVEL="$2";           shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [ "${ZZK_API_CLIENT_PATH}" = "/PATH/TO/ZZK_API_CLIENT_DIR" ]; then
    echo "ERROR: set ZZK_API_CLIENT_PATH (env or --zzk_api_client_path) to the" >&2
    echo "       mmt_zebase-built zzk_api_client directory on the robot." >&2
    exit 1
fi

# Run from the repo root so `uv run` finds pyproject.toml / .venv.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

echo "============================================================"
echo "ptr online RL"
echo "  Robot:   ${ROBOT_HOSTNAME}:${ROBOT_PORT}"
echo "  ZZK dir: ${ZZK_API_CLIENT_PATH}"
echo "  Device:  ${DEVICE} (torch reward; JAX uses GPU)"
echo "  XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE}"
echo "============================================================"

# `uv run` syncs the env from uv.lock if needed, then runs in it.
exec uv run python src/ptr/training/mmt_online_rl.py \
    --zzk_api_client_path "${ZZK_API_CLIENT_PATH}" \
    --robot_hostname "${ROBOT_HOSTNAME}" \
    --robot_port "${ROBOT_PORT}" \
    --device "${DEVICE}" \
    --log_level "${LOG_LEVEL}"
