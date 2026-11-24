#!/usr/bin/env python3
"""Submit an imitation-learning experiment plan to AWS SageMaker (us-west-2, ECR image, same image/estimator approach as vla_foundry_internal/sagemaker/launch_training.py).

Two submission modes:
  --mode direct  (default)  a plain SageMaker training job (CreateTrainingJob), like vla_foundry_internal/experiments/launch_spatula_toy_direct.py. This is the route that worked for this account:
                            role service-role/SageMaker-SageMakerAllAccess, on-demand ml.p4de.24xlarge, a hard max run time in hours. No queue permission needed.
  --mode queue              through a TRI ``fss-*`` Batch queue (TrainingQueue). batch:SubmitServiceJob was DENIED for this role on fss-ml-/fss-vla-p4de-24xlarge-us-west-2; kept for when access is granted.

    aws sso login --profile MLSageMakerAccess-124224456861
    # optional: export SAGEMAKER_ARN=<role arn>   (default: the working service-role/SageMaker-SageMakerAllAccess role)
    ~/Documents/vla_foundry_internal/.venv/bin/python src/ptr/training/il_s3_utils/launch_il_aws.py --plan src/ptr/training/il_s3_utils/example_plan.json --dry_run
    (same without --dry_run to build + push the image and queue the job; run_il_aws.sh wraps this)

Run it from the ptr repo root with a Python that has boto3 + sagemaker (the VLA Foundry .venv). --dry_run needs neither AWS nor Docker: it stages the build context in a temp folder, prints the
experiments, the S3 input channels and the job settings, and stops.

One job runs the whole plan (entry_il_aws.py): the cache of each task is an S3 input channel (File mode: downloaded to the instance first, the training code memory-maps it), the experiments of the grid
(task x modality x seed x backbone x ...) run on the instance's GPUs at the same time, results are written to /opt/ml/checkpoints which SageMaker syncs to <out_prefix>/<job name>/.
The image holds the code, the ImageNet ResNet18 weights and the plan, so every job is reproducible from its image tag alone (the git diff is saved next to the results).
Nothing is uploaded or submitted without you running this script (it asks you to type 'yes' before creating a job); upload the caches with il_aws_upload_cache.sh first.
Job, image and S3 names are deliberately neutral (exp-<hash>, <user>-exp, .../x1/...); the cost tags (tri.project, tri.owner.email) are kept as the account requires.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from entry_il_aws import expand_plan  # noqa: E402

DEFAULT_REGION = "us-west-2"
# instance type -> (SageMaker instance, GPUs, queue suffix); same queues as vla_foundry_internal/sagemaker/launch_training.py
INSTANCES = {
    "p4d": ("ml.p4d.24xlarge", 8, "p4d-24xlarge-us-west-2"),
    "p4de": ("ml.p4de.24xlarge", 8, "p4de-24xlarge-us-west-2"),
    "p5": ("ml.p5.48xlarge", 8, "p5-48xlarge-us-west-2"),
    "p5en": ("ml.p5en.48xlarge", 8, "p5en-48xlarge-us-west-2"),
    "p6": ("ml.p6-b200.48xlarge", 8, "p6-b200-48xlarge-us-west-2"),
}
DLC_ACCOUNT = "763104351884"
RESNET_WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
ACCOUNT = "124224456861"
DEFAULT_ROLE = f"arn:aws:iam::{ACCOUNT}:role/service-role/SageMaker-SageMakerAllAccess"        # the role that passed in direct mode; ...-us-west-2 role: PassRole denied
DEFAULT_OUT_PREFIX = "s3://tri-ml-datasets-uw2/ptr/yan_zhang/x1/runs"
TRAIN_FILES = ["mmt_online_il.py", "mmt_online_il_dp.py", "mmt_online_il_reg.py", "mmt_online_il_policy.py"]


def run(command: str) -> None:
    print(f"=> {command}", flush=True)
    subprocess.run(command, shell=True, check=True)


def stage_context(dest: Path, plan_path: Path) -> None:
    """Small docker build context: only the files the jobs need."""
    train = dest / "src/ptr/training"
    (train / "il_s3_utils").mkdir(parents=True)
    for name in TRAIN_FILES:
        shutil.copy(REPO_ROOT / "src/ptr/training" / name, train / name)
    shutil.copy(REPO_ROOT / "src/ptr/training/il_s3_utils/entry_il_aws.py", train / "il_s3_utils/entry_il_aws.py")
    unet = dest / "libs/diffusion_policy/diffusion_policy/model/diffusion"
    unet.mkdir(parents=True)
    for f in (REPO_ROOT / "libs/diffusion_policy/diffusion_policy/model/diffusion").glob("*.py"):
        shutil.copy(f, unet / f.name)
    (dest / "assets").mkdir()
    if RESNET_WEIGHTS.exists():
        shutil.copy(RESNET_WEIGHTS, dest / "assets" / RESNET_WEIGHTS.name)
    else:
        print(f"WARNING: {RESNET_WEIGHTS} not found; frozen-backbone experiments will fail in the container")
    reward_attn = REPO_ROOT / "data/vision_color_cue/vision_only/resnet18/middle"      # reward-model attention poolers for --attn_init (hole A = left wrist, hole B = right wrist); 0.8 MB each
    if "reward_attn" in plan_path.read_text():
        (dest / "assets/reward_attn").mkdir()
        for h in "AB":
            if not (reward_attn / f"hole{h}.pt").exists():
                raise SystemExit(f"the plan uses reward_attn but {reward_attn / f'hole{h}.pt'} is missing")
            shutil.copy(reward_attn / f"hole{h}.pt", dest / "assets/reward_attn" / f"hole{h}.pt")
    shutil.copy(plan_path, dest / "plan.json")
    shutil.copy(Path(__file__).parent / "Dockerfile.il", dest / "Dockerfile")


def git_diff_text() -> str:
    """Small provenance note: commit, branch and the SHA-256 of every shipped script (most of them are untracked, so a git diff would be empty or pull in unrelated files)."""
    import hashlib

    def git(*a: str) -> str:
        r = subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO_ROOT)
        return r.stdout.strip() if r.returncode == 0 else ""
    files = [REPO_ROOT / "src/ptr/training" / n for n in TRAIN_FILES] + [REPO_ROOT / "src/ptr/training/il_s3_utils/entry_il_aws.py"]
    lines = [f"commit {git('rev-parse', 'HEAD')} on {git('rev-parse', '--abbrev-ref', 'HEAD')}"] + [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(REPO_ROOT)}" for f in files]
    return "\n".join(lines) + "\n"


def sanitize(name: str) -> str:
    clean = "".join(c if c.isalnum() or c == "-" else "" for c in name.replace("_", "-")).strip("-")
    return clean or "job"


def build_and_push(context: Path, repo: str, region: str, profile: str) -> str:
    os.environ["AWS_PROFILE"] = profile
    account = subprocess.getoutput(f"aws --region {region} --profile {profile} sts get-caller-identity --query Account --output text")
    assert account.isdigit(), f"could not get the AWS account (is the SSO session valid?): {account}"
    full = f"{account}.dkr.ecr.{region}.amazonaws.com/{repo}:latest"
    login = f"aws ecr get-login-password --region {region} --profile {profile} | docker login --username AWS --password-stdin"
    commands = [
        f"{login} {DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com",
        f"docker build --progress=plain -f {context / 'Dockerfile'} --build-arg AWS_REGION={region} -t {repo} {context}",
        f"docker tag {repo} {full}",
        f"{login} {full}",
        f"aws --region {region} ecr describe-repositories --repository-names {repo} --no-cli-pager || aws --region {region} ecr create-repository --repository-name {repo} --no-cli-pager",
    ]
    run("\n".join(f"{c} || exit 1" for c in commands))
    run(f"docker push {full}")
    time.sleep(5)
    return full


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--name_prefix", default="exp", help="job name = <prefix>-<8 hex digits of a hash>; the plan name is not part of it")
    ap.add_argument("--mode", choices=["direct", "queue"], default="direct")
    ap.add_argument("--repo_name", help="ECR repository (default: <user>-exp)")
    ap.add_argument("--yes", action="store_true", help="do not ask for the 'yes' before creating the job")
    ap.add_argument("--user", default="yan.zhang")
    ap.add_argument("--region", default=DEFAULT_REGION)
    ap.add_argument("--profile", default="MLSageMakerAccess-124224456861")
    ap.add_argument("--arn", help="SageMaker execution role ARN (default: $SAGEMAKER_ARN, else service-role/SageMaker-SageMakerAllAccess)")
    ap.add_argument("--instance_type", choices=sorted(INSTANCES), default="p4de")
    ap.add_argument("--queue_name", default="ml")
    ap.add_argument("--priority", type=int, default=1)
    ap.add_argument("--max_run_hours", type=float, default=None, help="hard stop of the job in hours (default: 2 h direct, 24 h queue; the queue launcher of VLA Foundry cannot go below 1 day)")
    ap.add_argument("--volume_size", type=int, default=200, help="instance volume in GB (caches + outputs)")
    ap.add_argument("--out_prefix", default=DEFAULT_OUT_PREFIX, help="S3 prefix for the results: <out_prefix>/<job name>/")
    ap.add_argument("--tag_project", default="MM:PJ-0077", help="tri.project tag (as in the VLA Foundry launcher); confirm with the TRI AWS team")
    ap.add_argument("--image_uri", help="reuse an already pushed image instead of building one")
    ap.add_argument("--local", action="store_true", help="SageMaker local mode (needs docker + the NVIDIA runtime on this machine)")
    ap.add_argument("--dry_run", action="store_true", help="stage the context and print everything, but do not touch AWS or Docker")
    args = ap.parse_args()
    if args.max_run_hours is None:
        args.max_run_hours = 2.0 if args.mode == "direct" else 24.0
    repo_name = args.repo_name or f"{args.user}-exp"

    plan = json.loads(args.plan.read_text())
    experiments = expand_plan(plan)
    instance, gpus, suffix = INSTANCES[args.instance_type]
    k = int(plan.get("gpus_per_experiment", 1))
    if k < 1 or k > gpus:
        raise SystemExit(f"gpus_per_experiment={k} does not fit the {gpus} GPUs of {instance}")
    waves = -(-len(experiments) // (gpus // k))
    channels = {t["channel"]: t["s3"] for t in plan["tasks"].values()}
    stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    job_name = sanitize(f"{args.name_prefix}-{hashlib.sha1((stamp + str(plan.get('name'))).encode()).hexdigest()[:8]}")[:63].rstrip("-")
    out_s3 = f"{args.out_prefix.rstrip('/')}/{job_name}"
    queue_name = f"fss-{args.queue_name}-{suffix}"

    print(f"job {job_name}\n  plan {plan.get('name')}: {len(experiments)} experiments, {k} GPU(s) each, {gpus // k} at a time on {instance} -> {waves} wave(s)")
    for e in experiments:
        print("   ", e["name"])
    print(f"  input channels: {json.dumps(channels, indent=2)}\n  results: {out_s3}/\n  mode {args.mode}" + (f", queue {queue_name}" if args.mode == "queue" else "") + f", {instance}, region {args.region}, profile {args.profile}, max run {args.max_run_hours} h (hard stop), volume {args.volume_size} GB")

    with tempfile.TemporaryDirectory(prefix="il_aws_ctx_") as tmp:
        context = Path(tmp)
        stage_context(context, args.plan)
        (context / "git_diff.txt").write_text(git_diff_text())
        staged = sorted(str(p.relative_to(context)) for p in context.rglob("*") if p.is_file())
        print(f"  staged build context ({len(staged)} files, {sum(p.stat().st_size for p in context.rglob('*') if p.is_file()) / 1e6:.0f} MB): " + ", ".join(staged[:6]) + " ...")
        if args.dry_run:
            print("dry run: nothing built, nothing uploaded, nothing submitted")
            return 0

        arn = args.arn or os.environ.get("SAGEMAKER_ARN") or DEFAULT_ROLE
        for stale in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
            os.environ.pop(stale, None)                       # stale static credentials override the SSO profile (ExpiredTokenException)
        os.environ["AWS_PROFILE"] = args.profile
        print(f"\n=== {args.mode.upper()} SageMaker training job (BILLABLE once a machine is assigned) ===")
        print(f"job name    : {job_name}\ninstance    : 1 x {instance} ({gpus} GPUs)\nmax runtime : {args.max_run_hours} h (hard stop)\nimage repo  : {repo_name} (created if missing)\nrole        : {arn}")
        print(f"results     : {out_s3}/\ncost tags   : tri.project = {args.tag_project}, tri.owner.email = {args.user}@tri.global")
        if not args.yes and not args.local and input("\nType 'yes' to build/push the image and create the job: ").strip() != "yes":
            raise SystemExit("Aborted. Nothing was built, pushed or created.")
        import boto3
        import sagemaker
        from botocore.exceptions import ClientError
        from sagemaker.pytorch import PyTorch

        image = args.image_uri or build_and_push(context, repo_name, args.region, args.profile)
        os.environ["AWS_DEFAULT_REGION"] = args.region
        session = sagemaker.Session(boto_session=boto3.session.Session(profile_name=args.profile, region_name=args.region))
        if args.local:
            from sagemaker.local import LocalSession
            session = LocalSession()
        entry = REPO_ROOT / "src/ptr/training/il_s3_utils/entry_il_aws.py"
        estimator = PyTorch(
            entry_point=str(entry),
            sagemaker_session=session,
            base_job_name=job_name,
            role=arn,
            image_uri=image,
            instance_count=1,
            instance_type="local_gpu" if args.local else instance,
            checkpoint_s3_uri=None if args.local else out_s3,
            checkpoint_local_path=None if args.local else "/opt/ml/checkpoints",
            output_path=f"{out_s3}/model_output",
            input_mode="File",
            max_run=int(args.max_run_hours * 3600),
            environment={"SAGEMAKER_PROGRAM": "/opt/ml/code/src/ptr/training/il_s3_utils/entry_il_aws.py", "PYTHONUNBUFFERED": "1"},
            **({"keep_alive_period_in_seconds": 5 * 60} if args.mode == "queue" else {}),     # warm pool: queue launcher only (as in launch_training.py)
            tags=[{"Key": "tri.project", "Value": args.tag_project}, {"Key": "tri.owner.email", "Value": f"{args.user}@tri.global"}],
            volume_size=args.volume_size,
        )
        if args.local:
            estimator.fit(channels)
            return 0
        if args.mode == "direct":
            try:
                estimator.fit(channels, wait=False, job_name=job_name)
            except ClientError as e:
                err = e.response.get("Error", {})
                print(f"\n{'=' * 70}\nJOB WAS NOT CREATED (nothing is billed)\noperation : {e.operation_name}\nerror code: {err.get('Code')}\nmessage   : {err.get('Message')}\nrole      : {arn}\n{'=' * 70}", file=sys.stderr)
                return 1
            print(f"Created training job {job_name}. Status: aws sagemaker describe-training-job --training-job-name {job_name} --profile {args.profile} --region {args.region} "
                  f"--query '[TrainingJobStatus,SecondaryStatus,FailureReason]' --output text\nResults will appear under {out_s3}/")
            return 0
        from sagemaker.aws_batch.training_queue import TrainingQueue
        queue = TrainingQueue(queue_name=queue_name)
        queue.map(estimator, inputs=[channels], job_names=[job_name], priority=args.priority, share_identifier="default",
                  timeout={"attemptDurationSeconds": int(args.max_run_hours * 3600)})
        print(f"Queued {job_name} to {queue_name}; results will appear under {out_s3}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
