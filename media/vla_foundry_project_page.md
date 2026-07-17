# Learning Modern VLA Models with VLA Foundry — A Structured Skill-Stack Project

> A project-page roadmap for a robot-learning PhD student who knows state-based imitation/RL,
> planning, and control, and wants to add **modern multimodal imitation learning**
> (diffusion policies, flow matching), **VLA modeling** (vision + language + action + force),
> and the **GPU / cluster training** skills needed for a large-scale robot-learning research
> scientist role. Built on TRI's [`vla_foundry`](https://github.com/TRI-ML/vla_foundry).

Companion diagram: `media/diagrams/vla_foundry_flow.drawio` (open in draw.io / VS Code Draw.io
extension). It shows the four-swimlane information flow: **Data → Model → Training/Cluster →
Inference/Sim-Eval**, with a config/registry spine on top.

---

## 0. The one mental model to keep

**One backbone, progressively more modalities and more rigor.** The *same* transformer is
trained as an **LLM**, extended with a ViT into a **VLM**, then extended with a diffusion /
flow-matching **action head** into a **VLA**. Everything is a pure-PyTorch, registry-driven
framework: you pick components by string (`--model.type`, `--data.type`), and `create_model()`
assembles them. The training budget is measured in **samples**, sliced into `num_checkpoints`
windows; the outer loop (`main.py`) selects data and saves checkpoints, the inner loop
(`train.py`) does gradient steps.

The batch-size identity you will use constantly:

```
world_size            = nproc_per_node × nnodes          (SageMaker: instance_count × 8)
accum_freq            = global_batch_size / (world_size × per_gpu_batch_size)   # automatic
total_steps           = total_train_samples / global_batch_size
samples_per_checkpoint= total_train_samples / num_checkpoints
```

Keep `global_batch_size` fixed for a reproducible LR schedule; when you change GPU count,
`accum_freq` adjusts itself.

---

## 1. End-to-end information flow (the whole structure)

### 1.1 Data — `vla_foundry/data/`  (WebDataset + RoboticsProcessor)

```
S3 dataset (shard_*.tar + manifest.jsonl + stats.json)
  → get_datastring_input()             pick shards, dataset_weighting → wds.RandomMix   (dataloader.py:199)
  → WebDataset pipeline                 shuffle → split_by_node/worker → untar → decode+augment  (pipelines/robotics.py:288)
  → extract_robotics_fields             select action/proprio fields, crop T = past+1+future, batched  (:138)
  → RoboticsProcessor.process_inputs    apply_chat_template + tokenize + resize images + normalize(stats)  (processor/robotics_processor.py:211)
  → add_action_and_proprioception_fields  actions = cat(action_fields), proprio = cat(proprio_fields)[:past+1]  (:149)
  → batch dict
```

**Batch dict (robotics)** — `T = past+1+future`, `N = cameras × image_indices`:

| key | shape |
|---|---|
| `input_ids`, `attention_mask` | `[B, L]` |
| `pixel_values` | `[B, N, C, H, W]` (Qwen: flat patches + `image_grid_thw`) |
| `actions` | `[B, T, action_dim]` |
| `proprioception` | `[B, past+1, proprioception_dim]` |
| `past_mask`, `future_mask` | `[B, T]` (observed vs to-generate) |
| `point_cloud` | `[B, T, N, 6]` (ManiFlow only) |

**Normalization is the deploy-parity contract.** `RoboticsNormalizer` (`robotics/normalization.py:29`)
holds `stats.json` and `normalize_tensor`/`denormalize_tensor` (methods: std / percentile / min_max,
`per_timestep` or `global`). `action_dim`/`proprioception_dim` are *derived* from the stats via
`get_field_dimension` (`params/resolve.py`). Multi-dataset mixing merges stats with
`merge_statistics` (t-digest percentiles). **The exact same normalizer is loaded at inference** —
this is why train/deploy match.

The shard format + a new-dataset converter (`BaseRoboticsConverter`) are the extension points
(`data/robotics/README.md`, `preprocess_robotics_to_tar.py`).

### 1.2 Model — `vla_foundry/models/`  (create_model registry)

Registry-driven (`models/registry.py:31,75`): `--model.type` → factory. The three generations
share the registry:

- **LLM**: `transformer` / `transformer_hf`.
- **VLM** (`vlm.py`): `ViT` patch tokens → `ModalityProjector` (pixel-shuffle + Linear) →
  **`masked_scatter` into the placeholder image-token positions** of the LLM's token stream
  (`vlm.py:94`). This is the LLM→VLM fusion. HF variants (`vlm_hf`) wrap PaliGemma / Qwen / SmolVLM.
- **VLA** = a VL backbone feeding an **action head**. The backbone exposes one call,
  `get_action_conditioning(...) → embeddings [B, N, D]` (`vision_language_backbones/base.py:32`).

Two action-head paradigms (the modern-IL core):

- **DiffusionPolicy** (`diffusion_policy/diffusion_policy.py`, **2D image+text**): builds one
  sequence `[conditioning] + [proprio] + [noisy action]` and runs a **decoder-style denoiser
  transformer** (in-context conditioning); predicts noise (DDPM) or velocity (flow matching).
  `generate_actions()` runs the backbone once, then iterates `scheduler.step` over N steps,
  pinning past actions.
- **ManiFlow** (`maniflow/maniflow.py`, **3D point cloud**): a `DP3Encoder` (PointNet + state MLP)
  conditions a **DiTX** diffusion-transformer via **cross-attention + adaLN time modulation**
  (DiT-style). Trained with **flow-matching loss + consistency (EMA self-distillation)** so it
  integrates in very few ODE steps. `sample_ode()` = Euler integration.

Output contract: **action chunk `[B, T, action_dim]`**. Time/proprio handling and the
past/future split are the "action chunking" mechanism. Loss targets are set by the
model-type-specific `BatchHandler` (`models/batch_handlers.py`).

### 1.3 Training / Cluster — `main.py`, `train.py`, `distributed.py`, `sagemaker/`

```
draccus cfg (TrainExperimentParams)   →  main.py checkpoint-window loop
  per window: get_datastring_input → get_wds_dataloader → train_one_checkpoint → save_checkpoint → remote_sync(S3)
train.py inner step: batch_handler.compute_loss → grad-accum(accum_freq) → autocast → clip → optimizer.step → EMA.step
distributed: FSDP2 fully_shard (bottom-up over FSDPBlock / HF block types) or DDP fallback
```

**Scale-out ladder** (the same `main.py`, more env vars):
1. **Single GPU** — `python vla_foundry/main.py ...` (`world_size=1`, plain `.to(device)`).
2. **Multi-GPU, 1 node** — `torchrun --nproc_per_node=8 --nnodes=1 vla_foundry/main.py ... --distributed.fsdp true`.
3. **Cluster** — `uv run --group sagemaker sagemaker/launch_training.py --sagemaker.instance_type p5 --sagemaker.instance_count 2 ...`; SageMaker sets torchrun-style env vars (`distribution={"torch_distributed":{"enabled":True}}`), streams S3 with `FastFile`, needs `secrets.env` (`WANDB_API_KEY`, `HF_TOKEN`).

Checkpoints (`file_utils.py`): rank-0 gathers FSDP shards to full tensors → `config.yaml` +
`checkpoint_*.pt` + `ema_*.pt` + data cursors; `remote_sync` = `aws s3 sync`.
`resume_weights_only=True` = finetune from step 0; `False` = true resume (optimizer + cursors).

### 1.4 Inference / Sim-Eval / Deploy — `inference/`, `eval/`, `packages/grpc-workspace/`

```
checkpoint → inference_policy.py (create_model + load ckpt + RoboticsProcessor)
           → generate_actions(num_flow_steps, open_loop, guidance) → normalizer.denormalize
           → gRPC policy server (:50051)  MultiarmObservation ↔ PosesAndGrippers (robot_gym schema)
           → sim rollout (Drake/Anzu LBM · LIBERO · RoboCasa · RoboSuite · CALVIN)  or  real robot (mmt → ZZK API)
           → success rate + confidence intervals (stats.py STEP test) → leaderboard/dashboard
```

Two eval stacks: **(A)** simple in-process `eval/run_eval.py` for academic benchmarks (what you
run locally); **(B)** production cluster campaigns (`tri/lbm_eval/`) — Ray + Docker, a gRPC server
per GPU serving the checkpoint while a Drake sim drives episodes. The **sim never imports the
model** — it only speaks gRPC — which is what enables the OSS split-venv design.

---

## 2. Datasets & tasks to reuse (no data collection)

You do **not** need to collect data. The repo's `examples/` scripts and tutorials already point at
existing datasets — pick a **track** and reuse it end-to-end (train → sim-eval → deploy).

### What exists in this repo

| Stage | Dataset(s) | Access | Sim eval in-repo? | Wired via |
|---|---|---|---|---|
| LLM | DCLM-baseline, FineWeb-edu (text) | public S3 | n/a | `examples/training/llm_*.sh` |
| VLM | DataComp-12M / DataCompDR-1B (image-caption) | public S3 | n/a | `examples/training/vlm_*.sh` |
| Diffusion policy (2D) | **LeRobot `pusht`** | public (HF) | ✅ `gym-pusht` | `tutorials/lerobot.ipynb` (`--type lerobot`) |
| VLA head vibe-check | **LeRobot `droid_100`** | public (HF) | ➖ generate_actions check only | `training_llm_vlm_vla.ipynb` Stage 3 |
| Robotics diffusion / VLA | **LBM BellPepper**, **PickAndPlaceBox** | TRI S3 | ✅ Drake/Anzu (`lbm_eval`) | `examples/training/diffusion_policy.sh`, `vla_diffusion_*` |
| Multi-task sim benchmark | **LIBERO** (spatial/object/goal/10/90), RoboCasa, RoboSuite (Lift), CALVIN | public benchmarks | ✅ `eval/runners/` | `examples/deployment/{libero,robocasa}.sh` |
| TRI LBM sim tasks | ~50 stage3 tasks; **16 headline** (`tri/oss_eval/task_lists/all_16.txt`) | TRI S3 | ✅ gRPC + Drake campaign | `eval/run_evaluation.py`, `tri/lbm_eval/` |
| Real-robot tasks | stage3_real, wollaston pegboard, garage bench-cleanup | TRI hardware | — | deployment only |

### Two recommended tracks (both zero data collection)

**Track A — fully public, fastest to the full loop (start here):**
1. **`pusht`** (LeRobot) → diffusion policy → close the loop in `gym-pusht` (Tier 3). One task, tiny, no S3.
2. **`droid_100`** → attach a VLA head, `generate_actions` vibe-check (Tier 4.1).
3. **LIBERO** suites → the multi-task benchmark for your statistically-valid A/B (Tier 6). Use a
   lerobot-format LIBERO dataset from HF with the existing `--type lerobot` converter (no new
   converter), train, eval with the in-repo `LiberoRunner`, report per-task success + CIs.

**Track B — TRI-internal, production-grade (your `@tri.global` has S3/AWS-SSO access):**
1. **BellPepper** diffusion policy (`examples/training/diffusion_policy.sh`) → `lbm_eval`.
2. Scale to the **16 LBM tasks** (`all_16.txt`) → gRPC + Drake campaign (`run_evaluation.py`) →
   leaderboard. Closest to a real research-scientist workflow.

### Which task *themes* to pick (and the tie to car-part assembly)
- **Pushing / non-prehensile:** `pusht` — simplest, best for learning the mechanics.
- **Pick-and-place:** `PickAndPlaceBox`, LIBERO-object — the canonical manipulation primitive.
- **Spatial / goal / language:** LIBERO-spatial, LIBERO-goal.
- **Long-horizon:** LIBERO-10, LIBERO-90 — multi-step, where VLAs shine.
- **Insertion / tight-tolerance (closest to your assembly problem):** `PickAndPlaceBox`, the
  **wollaston pegboard-placement** tasks, and tight-tolerance LIBERO tasks — the sim analogues of
  the "reaching with obstacles + tight valid distribution" story from your 2D reacher toy.
- **Bimanual / kitchen (scale):** LBM stage3 bimanual tasks, RoboCasa.

Recommendation: **Track A / `pusht`** first, **LIBERO** for the headline A/B, then add **Track B /
LBM-16** for the production-campaign experience.

---

## 3. The VLA skill-stack curriculum (sequenced experiments)

Each tier is a self-contained experiment with a concrete command and a portfolio deliverable.
Everything below Tier 4 runs on 1–3 GPUs; Tiers 4–6 are where you demonstrate scale + rigor.
**Reuse the datasets from §2** — default to **Track A** (`pusht` → `droid_100` → LIBERO, fully
public); swap in **Track B** (BellPepper → LBM-16) for the TRI production campaign.

### Tier 0 — Setup & orientation
- **0.1** Install (`uv sync && uv pip install -e .`), `pytest tests/essential`.
  *Read:* `docs/getting-started/{installation,quickstart}.md`, `docs/concepts/architecture.md`.
- **0.2** Visualize robot data before training on it — `tutorials/data_visualization.ipynb`
  (Rerun 3D viewer on `PickAndPlaceBox`).
  *Deliverable:* a short "how VLA data is structured" note (shards, `lowdim.npz`, `past/future_mask`).

### Tier 1 — Language backbone (small, fast)
- **1.1** Train an 11M LLM: `bash examples/training/llm_11m.sh` (DCLM text, 1–3 GPUs).
  *Read:* `docs/concepts/{configuration,training-loop}.md`.
- **1.2** Scale it: `llm_1b_small.sh` → `llm_410m_full.sh` (untokenized data, more checkpoints).
  *Read:* `docs/concepts/distributed-training.md` (FSDP2, precision).
  *Deliverable:* loss curves + a note on the batch-size identity and FSDP vs DDP.

### Tier 2 — Vision-Language
- **2.1** The conceptual core: `tutorials/training_llm_vlm_vla.ipynb` **Stages 1→2** (one 100M
  backbone: LLM → VLM on 1 GPU). See the ViT→`masked_scatter`→LLM fusion in code.
- **2.2** Real scale + transfer: `examples/training/vlm_paligemma3b_full_fromllm.sh`
  (**LLM→VLM initialization** via `resume_weights_only`), then swap the vision encoder
  (`extended/vlm/vlm_siglip_paligemma3b.sh`).
  *Deliverable:* caption samples + an ablation "SigLIP vs PaliGemma ViT".

### Tier 3 — Robotics data & your first diffusion policy
- **3.1** *Read:* `docs/guides/{robotics-data,data-preprocessing}.md`.
- **3.2** End-to-end on a real HF dataset: `tutorials/lerobot.ipynb`
  (`lerobot/pusht`: download → `preprocess_robotics_to_tar.py --type lerobot` → train diffusion
  policy → **close the loop in the live `gym-pusht` sim**). Watch that preprocessing
  `past/future_lowdim_steps` matches training `lowdim_past/future_timesteps`.
- **3.3** Canonical robotics entrypoint: `bash examples/training/diffusion_policy.sh` (LBM BellPepper).
  *Deliverable:* a trained diffusion policy + a sim rollout video + a note on **action chunking**
  (`past_mask`/`future_mask`) and DDPM vs flow-matching schedulers.

### Tier 4 — Full VLA (the flagship)
- **4.1** `tutorials/training_llm_vlm_vla.ipynb` **Stage 3** — VLM→VLA via
  `--model.vision_language_backbone.resume_from_checkpoint`; call `generate_actions()` and compare
  to ground truth.
- **4.2** Swap VLA backbones: `vla_diffusion_redbellpepper_paligemma2.sh` vs the
  `qwen_2b_thinking` variant. Multi-task/scale via `resume.sh`, `extended/diffusion_policy/*`
  (multi-dataset mixing, image augmentation + flow-matching).
- **4.3** *(stretch, 3D / force)* ManiFlow flow-matching policy on point-cloud + proprioception
  (and the Unitree G1 tactile/wholebody track under `extended/diffusion_policy/unitree_g1/`).
  *Deliverable:* a "diffusion vs flow-matching action head" writeup (denoising steps vs ODE
  steps, consistency distillation) — a strong portfolio piece.

### Tier 5 — Extending the framework (research-scientist skills)
- **5.1** Add a model: `docs/guides/adding-new-models.md` (`@register_model` +
  `@register_batch_handler`, `FSDPBlock`).
- **5.2** Add a dataset: `tutorials/adding_new_datasets.ipynb` (write a `BaseRoboticsConverter`;
  respect the shard/`stats.json` contract).
  *Deliverable:* a new action head *or* a new data converter, with a test in `tests/`.

### Tier 6 — Evaluation & deployment (capstone: credibility)
- **6.1** Sim eval: `tutorials/sim_evaluation_tutorial.ipynb` (gRPC policy server ↔ Drake sim in
  Docker; scale with `run_evaluation.py --num_gpus ...`). Also try academic runners:
  `examples/deployment/{libero,robocasa}.sh` → `eval/run_eval.py`.
- **6.2** Report results credibly: `tutorials/STATISTICAL_COMPARISON.md` — pre-commit
  `--max_sample_size`, sequential **STEP** test, Beta-posterior + Compact-Letter-Display.
- **6.3** Deploy: `docs/guides/deployment.md` + `examples/deployment/` (gRPC server, Anzu client),
  and the real-robot path `mmt_inference_policy.py → ZZK API`.
  *Deliverable:* a statistically-validated A/B (e.g. two backbones on 16 LIBERO tasks) with
  confidence intervals — the headline result for the project page.

---

## 4. Skills this project demonstrates (for the job)

- **Modern multimodal IL**: diffusion policies + flow matching + consistency distillation;
  action chunking; in-context (decoder) vs DiT (cross-attn/adaLN) conditioning.
- **VLA architecture**: LLM→VLM→VLA transfer, ViT/LLM fusion, swappable HF backbones
  (PaliGemma, Qwen-VL, SmolVLM, SigLIP).
- **Multimodal I/O**: vision, language, proprioception, **force/torque**, point clouds; the
  normalization/deploy-parity discipline.
- **Scale**: single-GPU → FSDP2 multi-GPU → SageMaker multi-node; the batch-size/accumulation
  math; S3 streaming + checkpoint/resume.
- **Rigorous evaluation**: sim benchmarks (LIBERO/RoboCasa/RoboSuite/CALVIN/LBM), gRPC serving,
  sequential statistical testing, leaderboards.
- **Framework engineering**: registry-based extensibility (new models/datasets), reproducible
  configs (draccus), tests.

---

## 5. Key file map (for deep dives)

| Subsystem | Entry files |
|---|---|
| Config/registry | `params/train_experiment_params.py`, `models/registry.py`, `docs/concepts/configuration.md` |
| Data | `data/dataloader.py`, `data/pipelines/robotics.py`, `data/processor/robotics_processor.py`, `data/robotics/normalization.py` |
| Model | `models/__init__.py`, `models/vlm.py`, `models/diffusion_policy/diffusion_policy.py`, `models/maniflow/maniflow.py`, `models/batch_handlers.py` |
| Training | `main.py`, `train.py`, `distributed.py`, `file_utils.py`, `params/{hyper,distributed}_params.py` |
| Cluster | `sagemaker/launch_training.py`, `config_presets/training_jobs/` |
| Inference/Eval | `inference/robotics/inference_policy.py`, `eval/run_eval.py`, `eval/run_evaluation.py`, `packages/grpc-workspace/`, `eval/stats.py` |
| Real robot | `inference/robotics/mmt/mmt_inference_policy.py`, `packages/robot-gym/` |
