# il_s3_utils: imitation-learning training on AWS (SageMaker + S3)

Same image/estimator pattern as `vla_foundry_internal/sagemaker/launch_training.py` (ECR image, us-west-2, results synced to S3). **Default submission = a direct SageMaker training job** (`--mode direct`): for this account `batch:SubmitServiceJob` is denied on the `fss-ml-`/`fss-vla-p4de` queues, while a direct job with role `service-role/SageMaker-SageMakerAllAccess` on `ml.p4de.24xlarge` worked (p5/p6 did not). `--mode queue` keeps the Batch path. The job asks you to type `yes` before it builds, pushes or creates anything; job/image/S3 names are neutral (`exp-<hash>`, `<user>-exp`, `.../x1/...`), the cost tags are kept. One job runs a whole **plan** on one instance
(8 GPUs on p4d/p4de/p5/p5en/p6): the grid `task x modality x seed x backbone x n_train_eps x ...` runs on the GPUs at the same time, or each experiment is data-parallel over `gpus_per_experiment` GPUs.

| File | What it does |
|---|---|
| `launch_il_aws.py` | stages a small build context (scripts, U-Net code, ResNet18 weights, plan; ~70 MB), builds + pushes the image, queues the job. `--dry_run` touches nothing. |
| `run_il_aws.sh` | wrapper: checks `SAGEMAKER_ARN` and the SSO session, uses the VLA Foundry venv (boto3 + sagemaker). |
| `entry_il_aws.py` | runs inside the container (also runs locally): expands the plan, schedules experiments on the GPUs, trains the regression probe, writes `summary.csv/json` with the best seed per setting. |
| `Dockerfile.il` | AWS PyTorch 2.8 / CUDA 12.9 training image + scipy, opencv, einops. |
| `il_aws_upload_cache.sh` | uploads a task's crop cache (`data/il/<task>`) to S3, shows what it copies and asks first. |
| `il_aws_fetch_run.sh` | downloads a finished job's results to `data/il/runs/aws/<job>/`. |
| `example_plan.json` | 16 experiments: 2 backbones x 2 demo counts x 4 seeds, one task. |
| `pusht_smoke_plan.json` | pipeline test on the public Push-T cache (`data/il/pusht`): 2 runs x 2 GPUs (tests NCCL data-parallel), 10 epochs. Cheap: use `--max_run_hours 1`. |
| `pusht_paper_plan.json` | Push-T at the Diffusion Policy paper recipe: 3050 epochs, batch 64, lr 1e-4 cosine + 500 warm-up steps, horizon 16, 2 observations, 4 seeds at once (1 GPU each). RTX 5090: 7.8 s/epoch (about 6.6 h). **Measured on p4de (smoke job exp-4172eb83, 2 GPUs per run, 2 runs side by side): 17.2 s/epoch**, i.e. slower than the local 5090 (cause not found; probably CPU/data loading, not checked). At that speed 3050 epochs take about 14.5 h, so use `--max_run_hours 24`; 1 GPU per run may be slower or faster, not measured. |

## Workflow
1. Build the cache of each task locally: `mmt_online_il.py build-cache --npz_dir <demos> --out_dir data/il/<task>` (add `--ft_key wrench_at_gripper_tip_in_chassis` if F/T is used).
2. Upload it (asks for confirmation): `./il_aws_upload_cache.sh data/il/<task> <task>`; put the same S3 prefix in the plan's `tasks.<task>.s3`.
3. `aws sso login --profile MLSageMakerAccess-124224456861`, `export SAGEMAKER_ARN=<role>`.
4. `./run_il_aws.sh --plan <plan.json> --dry_run`, then without `--dry_run` (optionally `--local` first, needs docker + NVIDIA runtime).
5. When done: `./il_aws_fetch_run.sh <job name> --only_best`, read `summary.csv`, evaluate the best checkpoints in the simulator (`mmt_online_il_sim_client.py`).

## Plan keys
`tasks` (one cache per task), `fixed` (shared `mmt_online_il_dp.py` arguments), `grid` / `experiments`, `gpus_per_experiment` (1 = sweep, 8 = one data-parallel run), `regression` (+ `regression_args`).
`modality`: `vision` (cameras), `ft` (force/torque, no cameras), `both`, `proprio` (neither). Proprioception (tip pose + gripper) is always in the state.
With `gpus_per_experiment > 1` the batch is the GLOBAL batch and the learning rate is not scaled automatically.

## Known limits
- Seed choice by validation error is a first filter only; validation error does not rank diffusion policies reliably (Push-T: 34.8 vs 36.0 mm for policies scoring 0.90 vs 0.57). Decide by closed-loop simulator success.
- The simulator evaluation does not run in the cloud job (no Genesis scene there): fetch checkpoints and evaluate locally.
- F/T uses the 6-d wrench stored in the cache at each frame (raw, not high-passed). The simulator's wrench is all zeros, so F/T experiments need real-robot demos.
- Multi-GPU NCCL training was only tested as 2 CPU processes (gloo); the instance type, queue and S3 prefix must be confirmed with the TRI AWS team.
