#!/usr/bin/env bash
# Download the results of a finished job (checkpoints, logs, summary.csv) into data/il/runs/aws/<job name>/.
#
#   ./src/ptr/training/il_s3_utils/il_aws_fetch_run.sh <job name> [--only_best]     # --only_best skips the epoch_XXXX.pt files
#
# Then evaluate a checkpoint in the simulator, e.g. best.pt of the best seed listed in summary.csv (mmt_online_il_sim_client.py via sequence_policy_eval --policy-command).
set -euo pipefail
JOB="${1:?job name (the folder under the runs prefix)}"
PREFIX="${IL_RUNS_PREFIX:-s3://tri-ml-datasets-uw2/ptr/yan_zhang/x1/runs}"
export AWS_PROFILE="${AWS_PROFILE:-MLSageMakerAccess-124224456861}"
DEST="data/il/runs/aws/$JOB"; mkdir -p "$DEST"
EXCLUDE=(); [ "${2:-}" = "--only_best" ] && EXCLUDE=(--exclude "*/epoch_*.pt" --exclude "*/last.pt")
aws s3 sync "$PREFIX/$JOB" "$DEST" "${EXCLUDE[@]}"
echo "downloaded to $DEST"; [ -f "$DEST/summary.csv" ] && column -s, -t < "$DEST/summary.csv" | head -30
