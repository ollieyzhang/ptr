#!/usr/bin/env bash
set -euo pipefail

# List demonstration logsets on a robot over SSH.
#
# Reach the robot the same way `vnc_tunnel` does: use the full
# <user>@<host>.local SSH target (a bare hostname does not resolve, which is
# what causes "Could not resolve hostname ...: Temporary failure in name
# resolution").
#
# Usage:
#   bash show_log_list.sh [ROBOT_HOST] [DATE] [COMMENT]
# Examples:
#   bash show_log_list.sh tzkm0004                       # today, all logsets
#   bash show_log_list.sh tzkm0004 2026-07-06            # a date, all logsets
#   bash show_log_list.sh tzkm0004 2026-07-06 success    # date + comment filter
#
# DATE defaults to today; COMMENT defaults to empty (list every logset for that
# date, unfiltered). COMMENT is a grep pattern (e.g. "success*").
ROBOT_USER="${ROBOT_USER:-user}"
ROBOT_HOST="${1:-tzkm0004}"
DATE="${2:-$(date +%F)}"
COMMENT="${3:-}"

# Append .local (mDNS) unless the host already carries a domain or is an IP.
if [[ "$ROBOT_HOST" != *.* ]]; then
  ROBOT_HOST="${ROBOT_HOST}.local"
fi
SSH_TARGET="${ROBOT_USER}@${ROBOT_HOST}"

echo "Listing logsets on ${SSH_TARGET} (DATE=${DATE}, COMMENT=${COMMENT:-<none>})..." >&2

if [[ -z "$COMMENT" ]]; then
  # No comment filter: list every logset for the date.
  ssh "$SSH_TARGET" "ls -1 ~/mmt_logs/logs/log_${DATE}*logset 2>/dev/null"
else
  # Filter to logsets whose '#' tag lines contain the comment.
  ssh "$SSH_TARGET" "
grep -l '#' ~/mmt_logs/logs/log_${DATE}*logset 2>/dev/null |
while IFS= read -r logset; do
  if grep -q '$COMMENT' \"\$logset\"; then
    echo \"\$logset\"
  fi
done
"
fi
