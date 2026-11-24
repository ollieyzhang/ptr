#!/usr/bin/env bash
# Submit an IL experiment plan to SageMaker (wrapper of launch_il_aws.py), like examples/training/*.sh of vla_foundry_internal.
#
#   ./src/ptr/training/il_s3_utils/run_il_aws.sh --plan src/ptr/training/il_s3_utils/example_plan.json --dry_run     # nothing touches AWS
#   ./src/ptr/training/il_s3_utils/run_il_aws.sh --plan <plan.json>                                                  # build + push the image and queue the job
#
# Needs: SAGEMAKER_ARN (role of your VLA Foundry jobs), an SSO session (aws sso login --profile MLSageMakerAccess-124224456861), docker, and a Python with boto3 + sagemaker.
set -euo pipefail
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
PY="${IL_AWS_PYTHON:-$HOME/Documents/vla_foundry_internal/.venv/bin/python}"
export AWS_PROFILE="${AWS_PROFILE:-MLSageMakerAccess-124224456861}"
dry=0; for a in "$@"; do [ "$a" = "--dry_run" ] && dry=1; done
if [ "$dry" = 0 ]; then
  : "${SAGEMAKER_ARN:=}"   # optional: default role is service-role/SageMaker-SageMakerAllAccess
  aws sts get-caller-identity --profile "$AWS_PROFILE" >/dev/null || { echo "no valid AWS session: aws sso login --profile $AWS_PROFILE"; exit 1; }
fi
exec "$PY" src/ptr/training/il_s3_utils/launch_il_aws.py "$@"
