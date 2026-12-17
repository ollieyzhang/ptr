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
# to ~/nas-1/yan/<prefix>_logs/<DATE> (or the OUTPUT_DIR environment variable), where
# <prefix> is ROBOT_HOST without its trailing number (tzkm0004 -> tzkm).
#
# After the matches are listed (numbered, with each logset's "# description"), you
# choose which to download: Enter = all, or numbers/ranges like "1 3" or "2-4",
# or q to cancel. LOG_SELECT answers that up front ("all" or e.g. "1,3-4"); with no
# terminal and no LOG_SELECT everything is downloaded, as before.
#
# Override locations via environment:
#   LOG_SELECT   which listed logsets to download: "all" or e.g. "1,3-4" (default: ask)
#   OUTPUT_DIR   local destination directory (default ~/nas-1/yan/<prefix>_logs/<DATE>)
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

robot_prefix="${ROBOT_HOST%%[0-9]*}"   # tzkm0004 -> tzkm, tzkmc0002 -> tzkmc
output_dir="${OUTPUT_DIR:-$HOME/nas-1/yan/${robot_prefix}_logs/${DATE}}"  # local destination (arg/env override)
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
if ((${#logs_to_download[@]} == 0)); then
  echo "=== Logs to download (0 items) ==="
  echo "(none)"
  exit 0
fi

# Each logset file holds a "# description" line; fetch them in one ssh call to
# show next to the numbers. Failure just means no descriptions are shown.
mapfile -t log_comments < <(
  printf '%s\n' "${logs_to_download[@]}" | ssh "$SSH_TARGET" '
    while IFS= read -r f; do
      printf "%s\n" "$(grep -h "^#" "$f" 2>/dev/null | head -1)"
    done' 2>/dev/null || true
)
echo "=== Logsets on $ROBOT_HOST (${#logs_to_download[@]} items) ==="
for i in "${!logs_to_download[@]}"; do
  printf '  [%2d] %s   %s\n' "$((i + 1))" "$(basename -- "${logs_to_download[$i]}")" \
    "${log_comments[$i]:-}"
done
echo "======================================"

# parse_selection TEXT N: print the chosen 1-based indices (unique, ascending) for
# TEXT like "1 3", "1,3", "2-4"; return 1 (with a message) if it is not valid.
parse_selection() {
  local text="${1//,/ }" n="$2" tok a b i
  local -A seen=()
  for tok in $text; do
    if [[ "$tok" =~ ^[0-9]+$ ]]; then
      a="$tok"; b="$tok"
    elif [[ "$tok" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      a="${BASH_REMATCH[1]}"; b="${BASH_REMATCH[2]}"
    else
      echo "  not a number or range: '$tok'" >&2; return 1
    fi
    if ! (( a >= 1 && b >= a && b <= n )); then
      echo "  out of range 1-$n: '$tok'" >&2; return 1
    fi
    for ((i = a; i <= b; i++)); do seen[$i]=1; done
  done
  if ((${#seen[@]} == 0)); then
    echo "  nothing selected" >&2; return 1
  fi
  printf '%s\n' "${!seen[@]}" | sort -n
}

# Choose which of the listed logsets to download. LOG_SELECT pre-answers; with no
# terminal and no LOG_SELECT we keep the old behavior (download all).
LOG_SELECT="${LOG_SELECT:-}"
choice="$LOG_SELECT"
if [[ -z "$choice" && ! -t 0 ]]; then
  choice="all"
fi
while true; do
  if [[ -z "$choice" ]]; then
    read -e -r -p "Download which? [Enter]=all, numbers like '1 3' or '2-4', q=cancel: " choice
    choice="${choice:-all}"
  fi
  case "$choice" in
    all|ALL|a|A) break ;;
    q|Q) echo "Cancelled; nothing downloaded."; exit 0 ;;
  esac
  if indices="$(parse_selection "$choice" "${#logs_to_download[@]}")"; then
    selected_logs=()
    while IFS= read -r idx; do
      selected_logs+=( "${logs_to_download[$((idx - 1))]}" )
    done <<< "$indices"
    logs_to_download=( "${selected_logs[@]}" )
    break
  fi
  if [[ -n "$LOG_SELECT" || ! -t 0 ]]; then
    echo "ERROR: invalid LOG_SELECT '$LOG_SELECT'." >&2
    exit 1
  fi
  choice=""   # ask again
done
echo "Downloading ${#logs_to_download[@]} logset(s):"
printf '  %s\n' "${logs_to_download[@]}"

# rsync each matched logset into the (existing) output directory. logset_rsync's
# destination must be a directory that exists; it copies the logset into it.
# Run bazel from the mmt_zebase workspace so @mmt_system resolves.
cd "$ZEBASE_ROOT"
for log in "${logs_to_download[@]}"; do
  echo "Syncing ${SSH_TARGET}:$log -> $output_dir"
  "$BAZEL" run @mmt_system//scripts:logset_rsync -- \
    "${SSH_TARGET}:${log}" "$output_dir"
done
