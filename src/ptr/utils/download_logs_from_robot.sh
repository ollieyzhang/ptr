#!/usr/bin/env bash
set -euo pipefail

# Search for matching demonstration logsets on a robot and rsync them to the
# local machine, using @mmt_system//scripts:logset_rsync.
#
# Usage:
#   bash download_logs_from_robot.sh [ROBOT_HOST] [DATE] [COMMENT] [OUTPUT_DIR]
# Examples:
#   bash download_logs_from_robot.sh tzkm0004                    # today, all
#   bash download_logs_from_robot.sh tzkm0004 2026-07-06         # a date, all
#   bash download_logs_from_robot.sh tzkm0004 2026-07-06 success # date+comment
#   bash download_logs_from_robot.sh tzkm0004 2026-07-06 success ~/my_logs
#
# DATE defaults to today; COMMENT defaults to empty (download every logset for
# that date). COMMENT is a grep pattern (e.g. "success*"). OUTPUT_DIR defaults
# to ~/nas-1/yan/tzkm_logs/<DATE> (or the OUTPUT_DIR environment variable).
#
# Override locations via environment:
#   OUTPUT_DIR   local destination directory (default ~/nas-1/tzkm_logs/<DATE>)
#   ZEBASE_ROOT  mmt_zebase Bazel workspace (auto-detected if unset)
#   ROBOT_USER   robot SSH login (default "user")
#   BAZEL        bazel launcher (auto-detected: prefers bazelisk over old bazel)
# ===== KEYS =====
ROBOT_USER="${ROBOT_USER:-user}"
ROBOT_HOST="${1:-tzkm0004}"   # robot to search and download from
DATE="${2:-$(date +%F)}"      # the YYYY-MM-DD part of log_YYYY-MM-DD
COMMENT="${3:-}"              # log comment (grep pattern); empty = no filter
OUTPUT_DIR="${4:-${OUTPUT_DIR:-}}"  # local destination (arg > env > default)
# ================

# Reach the robot the same way vnc_tunnel/show_log_list do: full
# <user>@<host>.local SSH target (a bare hostname does not resolve). Append
# .local (mDNS) unless the host already carries a domain or is an IP.
if [[ "$ROBOT_HOST" != *.* ]]; then
  ROBOT_HOST="${ROBOT_HOST}.local"
fi
SSH_TARGET="${ROBOT_USER}@${ROBOT_HOST}"

# logset_rsync (@mmt_system) must be run from inside the mmt_zebase Bazel
# workspace. Auto-detect it unless ZEBASE_ROOT is set.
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

output_dir="${OUTPUT_DIR:-$HOME/nas-1/yan/tzkm_logs/${DATE}}"  # local destination (arg/env override)
mkdir -p -- "$output_dir"

echo "Searching ${SSH_TARGET} (DATE=${DATE}, COMMENT=${COMMENT:-<none>})..." >&2

# collect the logsets matched on the remote into an array
if [[ -z "$COMMENT" ]]; then
  mapfile -t logs_to_download < <(
    ssh "$SSH_TARGET" "ls -1 ~/mmt_logs/logs/log_${DATE}*logset 2>/dev/null"
  )
else
  mapfile -t logs_to_download < <(
    ssh "$SSH_TARGET" "
      grep -l '#' ~/mmt_logs/logs/log_${DATE}*logset 2>/dev/null |
      while IFS= read -r logset; do
        if grep -q '$COMMENT' \"\$logset\"; then
          echo \"\$logset\"
        fi
      done
    "
  )
fi
echo "Found ${#logs_to_download[@]} logset(s) on $ROBOT_HOST (DATE=$DATE, COMMENT=${COMMENT:-<none>})."

# display the list obtained here (before downloading)
echo "=== Logs to download (${#logs_to_download[@]} items) ==="
if ((${#logs_to_download[@]} == 0)); then
  echo "(none)"
  exit 0
fi
printf '%s\n' "${logs_to_download[@]}"
echo "======================================"

# rsync each matched logset into the (existing) output directory. logset_rsync's
# destination must be a directory that exists; it copies the logset into it.
# Run bazel from the mmt_zebase workspace so @mmt_system resolves.
cd "$ZEBASE_ROOT"
for log in "${logs_to_download[@]}"; do
  echo "Syncing ${SSH_TARGET}:$log -> $output_dir"
  "$BAZEL" run @mmt_system//scripts:logset_rsync -- \
    "${SSH_TARGET}:${log}" "$output_dir"
done
