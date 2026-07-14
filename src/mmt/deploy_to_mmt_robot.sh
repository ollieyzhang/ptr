#!/bin/bash
# =============================================================================
# Deploy the ptr/ project to an mmt_zebase robot via rsync.
#
# Mirrors vla_foundry's examples/deployment/deploy_to_mmt_robot.sh, adapted for
# ptr: ships code only (see deploy_exclude.txt), and uses `--delete` WITHOUT
# `--delete-excluded` so robot-side training outputs (e.g. data/runs/) survive
# redeploys.
#
# Usage:
#   ./deploy_to_mmt_robot.sh [--dry-run] <robot_hostname>
#   ./deploy_to_mmt_robot.sh --dry-run tzkmc0003.local   # preview, transfers nothing
#   ./deploy_to_mmt_robot.sh tzkmc0003.local             # real deploy
#
# ALWAYS run --dry-run first and eyeball the file list.
# =============================================================================
set -euo pipefail

ROBOT_USER="user"
REMOTE_DIR="/home/${ROBOT_USER}/code/ptr"
DRY_RUN=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN="--dry-run"; shift ;;
        -*)        echo "Unknown option: $1"; exit 1 ;;
        *)         ROBOT_HOST="$1"; shift ;;
    esac
done

if [ -z "${ROBOT_HOST:-}" ]; then
    echo "Usage: $0 [--dry-run] <robot_hostname>"
    echo "Example: $0 tzkmc0003.local"
    exit 1
fi

# This script lives in ptr/src/mmt/ -> repo root is two levels up.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOCAL_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
EXCLUDE_FILE="${SCRIPT_DIR}/deploy_exclude.txt"

if [ ! -f "${EXCLUDE_FILE}" ]; then
    echo "Missing exclude file: ${EXCLUDE_FILE}"
    exit 1
fi

echo "Deploying: ${LOCAL_DIR}"
echo "Target:    ${ROBOT_USER}@${ROBOT_HOST}:${REMOTE_DIR}"
echo "Excludes:  ${EXCLUDE_FILE} (+ .gitignore)"
[ -n "${DRY_RUN}" ] && echo "Mode:      DRY-RUN (no files transferred)"

# Ensure the remote directory exists on first deploy (skipped in dry-run).
if [ -z "${DRY_RUN}" ]; then
    ssh "${ROBOT_USER}@${ROBOT_HOST}" "mkdir -p ${REMOTE_DIR}"
fi

# Filtering layers:
#   --filter=':- .gitignore'  -> honor .gitignore (build junk, caches, etc.)
#   --exclude-from=<file>      -> ptr deploy-specific excludes (data, docs, libs)
# Deletion:
#   --delete                   -> remove remote files that no longer exist locally
#   (NO --delete-excluded)     -> excluded paths on the robot are left untouched,
#                                 so data/runs/ (training outputs) are preserved.
rsync -avz --progress --delete ${DRY_RUN} \
    --filter=':- .gitignore' \
    --exclude-from="${EXCLUDE_FILE}" \
    --exclude='.git' \
    "${LOCAL_DIR}/" "${ROBOT_USER}@${ROBOT_HOST}:${REMOTE_DIR}/"

echo "Deploy complete."
