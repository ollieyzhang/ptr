# VLA Foundry — Hands-On Labs (step-by-step)

Companion to `vla_foundry_project_page.md` and `diagrams/vla_foundry_flow.drawio`. Each lab is a
self-contained exercise: **Goal → Setup → Commands → Watch → Deliverable → Pitfalls.**

> **How to read the commands.** All runs use `uv run` from the `vla_foundry` repo root. The exact
> flags mirror the repo's `examples/` scripts and `tutorials/` notebooks — presets evolve, so
> before any real run do a **dry run** with `--resolve_configs` (prints/dumps the fully expanded
> config and exits) and open the referenced `examples/*.sh` to confirm current flags. Single-GPU =
> `python vla_foundry/main.py ...` (or `torchrun --nproc_per_node=1`); multi-GPU =
> `torchrun --nproc_per_node=N`. Set `--wandb False` while iterating locally.

Global batch identity (memorize): `global_batch_size = accum_freq × world_size × per_gpu_batch_size`,
`world_size = nproc_per_node × nnodes`. `accum_freq` is computed for you.

---

## Datasets you'll reuse (no data collection)

Every lab reuses an **existing** dataset — nothing to collect. Pick a track:

- **Track A — fully public (default):** `pusht` (LeRobot, Tier 3) → `droid_100` (LeRobot, Tier 4.1)
  → **LIBERO** suites (Tier 6). All downloadable from HuggingFace; LIBERO converts with the existing
  `--type lerobot` converter and evals with the in-repo `LiberoRunner`.
- **Track B — TRI-internal (`@tri.global` S3/AWS-SSO):** `BellPepper` (Tier 3/4) → the **16 LBM
  tasks** `all_16.txt` (Tier 6, gRPC + Drake campaign + leaderboard).

Dataset ↔ lab map:

| Lab | Dataset (reuse) | Sim eval | Access |
|---|---|---|---|
| T1 | DCLM / FineWeb-edu (text) | — | public |
| T2 | DataComp / DataCompDR (image-caption) | — | public |
| T3 | **`lerobot/pusht`** (A) or **BellPepper** (B) | `gym-pusht` / `lbm_eval` | public / TRI |
| T4.1 | **`lerobot/droid_100`** | generate_actions check | public |
| T4.2 | BellPepper (backbone swaps) | `lbm_eval` | TRI |
| T6 | **LIBERO** all_16 (A) or **LBM 16** (B) | `run_eval` / `run_evaluation` | public / TRI |

**Task themes** worth choosing: pushing (`pusht`), pick-and-place (`PickAndPlaceBox`, LIBERO-object),
spatial/goal (LIBERO-spatial/goal), long-horizon (LIBERO-10/90), and — closest to your car-part
**assembly / insertion** problem — `PickAndPlaceBox`, the **wollaston pegboard-placement** tasks, and
tight-tolerance LIBERO tasks (the sim analogue of "reaching with obstacles + tight valid distribution").

---

## Tier 0 — Setup & orientation

### Lab 0.1 — Install & smoke-test
**Goal:** a working env; confirm the framework runs.
```bash
cd vla_foundry_internal
uv sync && uv pip install -e .
uv run pytest tests/essential          # core tests must pass
bash tutorials/install_kernel.sh        # registers the "Python (vla_foundry)" Jupyter kernel
```
**Watch:** all essential tests green. **Deliverable:** note the dependency groups you'll need later
(`--group preprocessing|sagemaker|inference|dashboard|libero`). **Pitfalls:** Python must be 3.12;
some groups (LIBERO, dashboard) install lazily on first use.

### Lab 0.2 — See the data before training on it
**Goal:** internalize the robotics data format.
```bash
# opens a Rerun 3D viewer over a small sample dataset (cameras, poses, point cloud)
bash examples/visualization/visualize_data.sh <s3_or_local_dataset_path> 8
# or run tutorials/data_visualization.ipynb on the vla_foundry kernel
```
**Watch:** per-sample images + low-dim trajectories; the `preprocessing_config.yaml` fields
(cameras, `image_indices`, `past/future_lowdim_steps`). **Deliverable:** a 1-page note: a shard =
tar of samples; each sample = `lowdim.npz` (must contain `past_mask`/`future_mask`) + camera `.jpg`s
+ `language_instructions.json` + `metadata.json`; `T = past+1+future`. **Read:**
`docs/concepts/architecture.md`, `docs/concepts/data-format.md`.

---

## Tier 1 — Language backbone (small, fast)

### Lab 1.1 — Train an 11M LLM
**Goal:** run the full outer/inner loop end-to-end; read the config system.
```bash
cat examples/training/llm_11m.sh          # read it first
bash examples/training/llm_11m.sh          # transformer_11m on DCLM text (1–3 GPUs)
```
Equivalent explicit form (single GPU, tiny budget, to learn the flags):
```bash
uv run python vla_foundry/main.py \
  --model "include vla_foundry/config_presets/models/transformer_11m.yaml" \
  --data.type text_untokenized \
  --data.tokenizer HuggingFaceTB/SmolVLM2-256M-Video-Instruct \
  --data.dataset_manifest ["s3://.../dclm/manifest.jsonl"] \
  --data.dataset_modality ["text"] --data.dataset_weighting [1.0] \
  --data.seq_len 512 \
  --total_train_samples 200000 --num_checkpoints 2 \
  --hparams.per_gpu_batch_size 8 --hparams.global_batch_size 8 \
  --distributed.fsdp False --wandb False
```
**Watch:** `samples_per_sec_per_gpu`, loss trending down; the checkpoint-window prints
(`samples_per_checkpoint = total_train_samples / num_checkpoints`); a `config.yaml` +
`checkpoint_*.pt` written to `save_path`. **Deliverable:** loss curve + a note explaining
`total_steps = total_train_samples / global_batch_size`. **Read:**
`docs/concepts/{configuration,training-loop}.md`. **Pitfalls:** the equality
`accum_freq × world_size × per_gpu == global_batch` must hold or `check_asserts` fails; OOM → lower
`--hparams.per_gpu_batch_size` and/or `--data.seq_len`.

### Lab 1.2 — Scale up & meet FSDP
**Goal:** feel the single-GPU → multi-GPU transition; keep `global_batch_size` fixed.
```bash
bash examples/training/llm_1b_small.sh                      # 1B that fits small HW (2 GPUs)
# 8-GPU FSDP form:
uv run torchrun --nproc_per_node=8 --nnodes=1 vla_foundry/main.py \
  --model "include vla_foundry/config_presets/models/transformer_1b.yaml" \
  --data.type text_untokenized --data.dataset_manifest [...] \
  --total_train_samples 14_000_000 --num_checkpoints 5 \
  --hparams.per_gpu_batch_size 8 --hparams.global_batch_size 512 \
  --distributed.fsdp True --hparams.precision amp_bfloat16 --wandb True
```
**Watch:** with 8 GPUs and the same `global_batch_size`, `accum_freq` drops automatically; GPU mem
lower under FSDP2 vs DDP. **Deliverable:** a short "FSDP2 vs DDP, and the batch-size identity" note.
**Read:** `docs/concepts/distributed-training.md`. **Pitfalls:** always `--resolve_configs` first;
`global_batch_size % (world_size × per_gpu_batch_size) == 0` is required.

---

## Tier 2 — Vision-Language

### Lab 2.1 — LLM → VLM (the conceptual core)
**Goal:** see the ViT→`masked_scatter`→LLM fusion in a shared 100M backbone.
Run **Stages 1→2** of `tutorials/training_llm_vlm_vla.ipynb` (vla_foundry kernel). Stage 1 (LLM) then
Stage 2 (VLM) commands as in the notebook:
```bash
# Stage 1 — 100M LLM (vocab set to match SmolVLM2 tokenizer)
uv run torchrun --nproc_per_node=1 vla_foundry/main.py \
  --model "include vla_foundry/config_presets/models/transformer_100m.yaml" \
  --model.vocab_size 49280 \
  --data.type text_untokenized --data.tokenizer HuggingFaceTB/SmolVLM2-256M-Video-Instruct \
  --data.seq_len 256 --total_train_samples 10000 --wandb False
# Stage 2 — VLM (tiny ViT + image tokens), simple_vlm processor
uv run torchrun --nproc_per_node=1 vla_foundry/main.py \
  --model "include vla_foundry/config_presets/models/vlm_100m.yaml" \
  --data.type image_caption --data.processor simple_vlm --data.img_num_tokens 256 \
  --total_train_samples 3000 --wandb False
```
**Watch:** Stage-2 "vibe check" — caption an image. Note in `vlm.py` that image patch embeddings are
scattered into `image_token_id` positions of the text stream. **Deliverable:** side-by-side
"LLM text sample vs VLM caption" + one paragraph on the fusion mechanism. **Pitfalls:** LLM→VLM
transfer is **not** auto-wired (the connector trains from scratch in Stage 2) — that's expected.

### Lab 2.2 — Real-scale VLM + transfer + encoder swap
**Goal:** LLM→VLM initialization and a vision-encoder ablation.
```bash
cat examples/training/vlm_paligemma3b_full_fromllm.sh   # LLM→VLM via resume_weights_only
bash examples/training/vlm_paligemma3b.sh                # 3B VLM (PaliGemma ViT), 3 GPUs local
bash examples/training/extended/vlm/vlm_siglip_paligemma3b.sh   # swap ViT → SigLIP
```
Key flag pattern for init-from-LLM: `--model.transformer.resume_from_checkpoint <llm_ckpt>
--model.transformer.resume_weights_only True`. **Watch:** captioning quality; wandb
`samples_per_sec_per_gpu`. **Deliverable:** ablation table "SigLIP vs PaliGemma ViT" (same data/steps).
**Read:** `docs/concepts/data-format.md` (image_caption pipeline, dataset mixing). **Pitfalls:** big
VLMs need FSDP + bf16; use SageMaker (Tier below) for the `_full` variants.

---

## Tier 3 — Robotics data & your first diffusion policy

### Lab 3.1 — Preprocess a real dataset to shards
**Goal:** own the raw → WebDataset conversion and the normalization stats.
```bash
uv sync --group=preprocessing
# LeRobot pusht → tar shards (writes manifest.jsonl + stats.json + preprocessing_config.yaml)
bash examples/preprocessing/preprocess_robotics_data_lerobot.sh
# under the hood: uv run vla_foundry/data/preprocessing/preprocess_robotics_to_tar.py \
#     --type lerobot --input <hf_dataset> --output s3://.../pusht/ --past_lowdim_steps P --future_lowdim_steps F
```
**Watch:** the produced `shards/manifest.jsonl`, `stats.json`, and `preprocessing_config.yaml`
(`past_lowdim_steps`, `future_lowdim_steps`). **Deliverable:** confirm `action_fields`/
`proprioception_fields` and that `stats.json` has per-field mean/std/percentiles. **Pitfalls:** the
preprocessing `past/future_lowdim_steps` **must** equal training `lowdim_past/future_timesteps`; run
`ray stop` between runs to avoid stale clusters; `lowdim.npz` must contain `past_mask`/`future_mask`.

### Lab 3.2 — Train a diffusion policy & close the loop in sim
**Goal:** first robot policy; run inference in a live sim.
Run `tutorials/lerobot.ipynb` (download `lerobot/pusht --revision v2.0` → convert → train → rollout in
`gym-pusht`), or the canonical entrypoint:
```bash
cat examples/training/diffusion_policy.sh          # LBM BellPepper diffusion policy
bash examples/training/diffusion_policy.sh          # 2 GPUs, ~100k samples
```
**Watch:** the policy `generate_actions()` output vs ground truth; the `gym-pusht` reset→obs→act loop
executing the first action of each chunk. **Deliverable:** a rollout video + a note on **action
chunking** (`past_mask`/`future_mask`, `action_window`/`open_loop_steps`) and DDPM vs flow-matching
schedulers. **Read:** `docs/guides/robotics-data.md`. **Pitfalls:** the #1 bug is mismatched
past/future steps between preprocessing and training; images must be normalized with the *same*
`RoboticsProcessor` at train and eval.

---

## Tier 4 — Full VLA (the flagship)

### Lab 4.1 — VLM → VLA
**Goal:** attach a diffusion action head to your VLM; automatic transfer.
`tutorials/training_llm_vlm_vla.ipynb` **Stage 3**:
```bash
uv run torchrun --nproc_per_node=1 vla_foundry/main.py \
  --model "include vla_foundry/config_presets/models/vla_diffusion_100m.yaml" \
  --model.vision_language_backbone.resume_from_checkpoint <stage2_vlm_ckpt> \
  --data.type robotics --data.dataset_manifest ["s3://.../droid_100_tar/manifest.jsonl"] \
  --data.action_fields [...] --data.proprioception_fields [...] \
  --total_train_samples 20000 --wandb False
# then: model.generate_actions(**tensors) vs ground-truth actions
```
**Watch:** VLM→VLA transfer **is** automatic via `resume_from_checkpoint`; the action chunk shape
`[B, T, action_dim]`. **Deliverable:** predicted vs ground-truth action-chunk plot. **Pitfalls:**
`action_dim` is derived from `stats.json` — a field mismatch fails at `resolve_derived_fields`.

### Lab 4.2 — Swap VLA backbones (ablation)
**Goal:** show the backbone is a plug-in.
```bash
bash examples/training/vla_diffusion_redbellpepper_paligemma2.sh          # PaliGemma2 backbone
bash examples/training/vla_diffusion_redbellpepper_qwen_2b_thinking.sh     # Qwen3-VL-2B backbone
```
**Deliverable:** ablation "PaliGemma2 vs Qwen-VL backbone" on the same task/eval. **Pitfalls:** Qwen
needs `image_grid_thw`; different VLMs expect different image sizes/processors.

### Lab 4.3 — (Stretch) Flow-matching / 3D / force-torque — ManiFlow
**Goal:** modern few-step flow-matching policy on point cloud + proprioception (F/T lives in the
low-dim fields). Configure `--model.type maniflow` with `--data.use_point_cloud True`; the
`DP3Encoder` consumes `point_cloud [B,T,N,6]` + `proprioception`, `DiTX` predicts a flow velocity,
trained with flow + consistency loss. For a humanoid variant see
`examples/training/extended/diffusion_policy/unitree_g1/` (tactile/wholebody obs 32→98D).
**Deliverable:** a **"diffusion vs flow-matching action head"** writeup — DDPM N-step denoising vs
few-step ODE (`sample_ode`) + consistency distillation; where F/T enters (proprio tokens vs DP3
state-MLP). This is the strongest portfolio piece for a research role. **Pitfalls:** ManiFlow needs
`set_ema_model()` before consistency training; `flow_batch_ratio + consistency_batch_ratio == 1`.

---

## Tier 5 — Extending the framework

### Lab 5.1 — Add a new model (registry + FSDP)
**Goal:** the research-scientist skill: drop in your own architecture.
Follow `docs/guides/adding-new-models.md`: define a `ModelParams` dataclass, implement the model with
blocks inheriting `FSDPBlock`, decorate with `@register_model("my_head")`, add the import to
`models/__init__.py`, and register a `@register_batch_handler`. Verify with `list_registered_models()`
and select via `--model.type my_head`. **Deliverable:** a new action head (e.g., a variant of the
diffusion head) + a `tests/` unit test. **Pitfalls:** scalar (0-dim) params can't be FSDP-sharded —
exclude them; custom blocks must be discoverable by the FSDP wrapper.

### Lab 5.2 — Add a new dataset (converter)
**Goal:** support your own raw robot logs.
`tutorials/adding_new_datasets.ipynb`: subclass `BaseRoboticsConverter` (implement the required
methods incl. `extract_sample_data`), register in `converters/__init__.py` + `preprocess_params.py`,
then `preprocess_robotics_to_tar.py --type my_format ...`. **Deliverable:** a working converter that
emits valid shards (`stats.json` + `past_mask`/`future_mask`), verified by visualizing (Lab 0.2) and
training a tiny policy on it. **Pitfalls:** build `stats_sample` **before** adding masks; increment the
Ray `logger_actor` counters.

---

## Tier 6 — Evaluation & deployment (capstone)

### Lab 6.1 — Sim evaluation (local + scaled)
**Goal:** the checkpoint → gRPC server → sim → success-rate flow.
```bash
# academic runners (in-process)
bash examples/deployment/libero.sh     # → vla_foundry/eval/run_eval.py --env libero_* --task <id> --model_path <ckpt>
uv run vla_foundry/eval/run_eval.py --env lbm_eval --task pick_and_place_box \
  --model_path <ckpt> --num_rollouts 20 --num_steps 400
# scaled multi-GPU sim (gRPC server per GPU ↔ Drake sim in Docker)
uv run vla_foundry/eval/run_evaluation.py --checkpoint <ckpt_dir> \
  --tasks all_16 --num_gpus 4 --tasks_per_gpu 2 --max_sample_size 200 \
  --num_flow_steps 8 --open_loop_steps 8
```
**Watch:** `Task accuracy = successes / rollouts`; the policy server logs on `:50051`; the sim speaks
gRPC only (never imports the model). **Deliverable:** per-task success table for your Tier-4 policy.
**Pitfalls:** `--max_sample_size` is **required** (validity of the sequential test); Docker needs
`--runtime=nvidia`; distinguish a gRPC/server crash from a genuine eval failure.
**Read:** `tutorials/sim_evaluation_tutorial.ipynb`.

### Lab 6.2 — Report results credibly (the credibility layer)
**Goal:** statistically-valid A/B — the thing that makes a portfolio result trustworthy.
Follow `tutorials/STATISTICAL_COMPARISON.md`: pre-commit `--max_sample_size` **before** collecting
data; run both models to the **same** `--output_dir`; view Beta-posterior violins + Compact Letter
Display (models not sharing a letter differ significantly); STEP sequential test / Bonferroni.
```bash
uv sync --group dashboard
uv run vla_foundry/eval/results_explorer.py <output_dir>   # dashboard (port ~8505)
```
**Deliverable:** the **headline result** for the project page — e.g. PaliGemma2 vs Qwen-VL backbone on
16 LIBERO tasks with 95% CIs and significance letters. **Pitfalls:** choosing `max_sample_size`
*after* peeking invalidates the sequential test.

### Lab 6.3 — Deploy (gRPC + real robot)
**Goal:** serve a checkpoint like production.
```bash
cat docs/guides/deployment.md
bash examples/deployment/lbm_eval/launch_inference_policy.sh   # DiffusionPolicy gRPC server (:50051)
# real robot (MMT/ZZK): rsync code, then run the inference policy against the robot host
bash examples/deployment/run_mmt_inference_policy.sh --checkpoint_dir <ckpt> --zzk_api_client_path <dir>
```
**Watch:** `MultiarmObservation ↔ PosesAndGrippers` over gRPC; `mmt_inference_policy.py` validates
that every trained field maps to the ZZK API (no silent zero-padding). **Deliverable:** a short
deployment README + a demo clip (sim client or real robot). **Pitfalls:** `num_flow_steps` /
`open_loop_steps` trade inference latency vs smoothness; gripper debouncing thresholds matter on
hardware.

---

## Suggested project-page narrative (order of the README)
1. **Motivation** — one backbone, more modalities, more rigor.
2. **LLM → VLM → VLA** (Tiers 1–4) with loss curves + vibe checks.
3. **Modern IL deep dive** — diffusion vs flow-matching (Tier 4.3), the money figure.
4. **Scale** — single-GPU → FSDP → SageMaker (Tier 1.2 + the SageMaker launch).
5. **Extending the framework** (Tier 5) — your own head/dataset.
6. **Rigorous eval** (Tier 6) — statistically-validated A/B with CIs = the headline result.
7. **Deployment** — gRPC serving + real robot.

Each tier's *Deliverable* is a figure/table/clip; string them together and this is a complete
large-scale-robot-learning portfolio.
