#!/usr/bin/env bash
# Upload the crop cache of one task (data/il/<task>, built by mmt_online_il.py build-cache) to S3 as an input channel of the plan.
#
#   ./src/ptr/training/il_s3_utils/il_aws_upload_cache.sh data/il/part_b part_b [s3://bucket/prefix]
#
# It shows what it will copy and asks before uploading anything (the cache is a few GB). Default destination: the "data" prefix next to the run results.
set -euo pipefail
LOCAL="${1:?local cache dir, e.g. data/il/part_b}"
TASK="${2:?task name, e.g. part_b}"
DEST="${3:-s3://tri-ml-datasets-uw2/ptr/yan_zhang/x1/data}/$TASK"
export AWS_PROFILE="${AWS_PROFILE:-MLSageMakerAccess-124224456861}"
[ -f "$LOCAL/meta.json" ] || { echo "$LOCAL has no meta.json: not a cache"; exit 1; }
du -sh "$LOCAL"; echo "from: $LOCAL"; echo "to:   $DEST"
aws s3 sync "$LOCAL" "$DEST" --dryrun | tail -n 8
read -r -p "Upload to $DEST ? [y/N] " ok
[ "$ok" = "y" ] || { echo "aborted, nothing uploaded"; exit 0; }
aws s3 sync "$LOCAL" "$DEST"
