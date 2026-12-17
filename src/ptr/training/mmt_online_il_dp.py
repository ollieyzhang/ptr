#!/usr/bin/env python3
"""Diffusion-policy imitation learning on the sim demos (conditional 1D U-Net head), see mmt_online_il.py for the data, the sample layout and the vision encoder.

    A: from-scratch ResNet18 + attention, 400 demos:
       libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_dp.py --backbone scratch --n_train_eps 400 --out_dir data/il/runs/dp_scratch_400
    B: frozen ImageNet ResNet18, trained attention, 30 demos:
       libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_dp.py --backbone frozen --n_train_eps 30 --out_dir data/il/runs/dp_frozen_30
    state-only baseline: add ``--cameras`` with no value.

Several GPUs (data parallel): ``torchrun --nproc_per_node=8 src/ptr/training/mmt_online_il_dp.py ...``. ``--batch`` is then the GLOBAL batch (split evenly over the GPUs), each GPU gets its own
random shift/noise stream, the EMA and checkpoints live on rank 0 and only rank 0 validates. The learning rate is NOT scaled with the number of GPUs: pass the value you want.
``--save_every N`` additionally keeps the EMA weights of every N-th epoch as ``epoch_XXXX.pt`` (for the simulator evaluation of intermediate checkpoints, see mmt_online_il_sim_client.py).

Head: ConditionalUnet1D of libs/diffusion_policy (FiLM conditioning on the flattened observation features), DDPM training (100 steps, squared-cosine betas, epsilon prediction),
deterministic DDIM sampling (16 steps) for validation. An EMA copy of encoder + U-Net is the one that is evaluated and saved. best.pt = lowest validation position error.
Validation: ``chunk_metrics`` of sampled chunks vs the demo chunks on episodes 400-449 (every ``--val_stride`` frame); the hold-still baseline is printed for scale.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (_REPO_ROOT, _REPO_ROOT / "libs/diffusion_policy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D  # noqa: E402
from src.ptr.training.mmt_online_il import (DemoSet, ObsEncoder, add_common_args, baseline_metrics, chunk_metrics, count_params, load_data,  # noqa: E402
                                            prepare_images, split_episodes)


class Schedule:
    """DDPM noise schedule (squared cosine, as diffusers' squaredcos_cap_v2) and the DDIM sampler."""

    def __init__(self, T: int = 100, device="cpu"):
        f = lambda t: math.cos((t / T + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = torch.tensor([min(1 - f(i + 1) / f(i), 0.999) for i in range(T)], dtype=torch.float32)
        self.T, self.alpha_bar = T, torch.cumprod(1 - betas, 0).to(device)

    def add_noise(self, x0, noise, t):
        ab = self.alpha_bar[t].view(-1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def ddim(self, eps_fn, shape, device, steps: int = 16, generator=None) -> torch.Tensor:
        x = torch.randn(shape, device=device, generator=generator)
        ts = torch.linspace(self.T - 1, 0, steps, device=device).round().long()
        for i, t in enumerate(ts):
            ab = self.alpha_bar[t]
            ab_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=device)
            eps = eps_fn(x, t.expand(shape[0])).float()
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x


class DPModel(nn.Module):
    def __init__(self, backbone: str, cameras, crops: dict, obs_steps: int, horizon: int, action_dim: int, state_dim: int, down_dims=(128, 256, 512), pool: str = "attention"):
        super().__init__()
        if horizon % 4:
            raise ValueError("horizon must be divisible by 4 (U-Net down/up-sampling)")
        self.horizon, self.action_dim = horizon, action_dim
        self.encoder = ObsEncoder(backbone, cameras, crops, obs_steps, state_dim=state_dim, pool=pool)
        self.unet = ConditionalUnet1D(action_dim, global_cond_dim=self.encoder.cond_dim, diffusion_step_embed_dim=128, down_dims=list(down_dims), kernel_size=5, n_groups=8,
                                      cond_predict_scale=True)


    def forward(self, images: dict, state: torch.Tensor, noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Noise prediction for noisy action chunks (B, H, A) at diffusion steps t (B,); the whole thing runs inside forward so DistributedDataParallel synchronizes its gradients."""
        return self.unet(noisy, t, global_cond=self.encoder.cond(self.encoder.vision(images), state))


class Ema:
    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.model, self.decay, self.n = copy.deepcopy(model).eval(), decay, 0
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(p.detach(), 1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


@torch.no_grad()
def predict_chunks(model: DPModel, sched: Schedule, images: dict, state: torch.Tensor, device, steps: int = 16, generator=None) -> torch.Tensor:
    """Normalized action chunks (B, H, 10) for a batch of observations."""
    cond = model.encoder.cond(model.encoder.vision(images), state)
    shape = (state.shape[0], model.horizon, model.action_dim)
    return sched.ddim(lambda x, t: model.unet(x, t, global_cond=cond), shape, device, steps, generator)


@torch.no_grad()
def evaluate(model: DPModel, sched: Schedule, loader, action_norm, device, cameras, steps: int = 16) -> dict:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(0)
    preds, gts = [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = predict_chunks(model, sched, prepare_images(batch, cameras, device, False), batch["state"].to(device), device, steps, gen)
        preds.append(pred.float().cpu().numpy()); gts.append(batch["action"].numpy())
    return chunk_metrics(np.concatenate(preds), np.concatenate(gts), action_norm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--val_stride", type=int, default=2)
    ap.add_argument("--ddim_steps", type=int, default=16)
    ap.add_argument("--down_dims", type=int, nargs=3, default=[128, 256, 512])
    ap.add_argument("--save_every", type=int, default=0, help="also keep the EMA weights of every N-th epoch as epoch_XXXX.pt (0 = only best.pt / last.pt)")
    ap.add_argument("--ddp_backend", default="nccl", help="gloo allows a multi-process test on one GPU")
    ap.add_argument("--max_steps", type=int, help="stop after this many optimizer steps (smoke test)")
    args = ap.parse_args()

    world, rank, local_rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    distributed, is_main = world > 1, rank == 0
    if args.batch % world:
        raise SystemExit(f"--batch {args.batch} must be divisible by the number of GPUs ({world})")
    per_gpu_batch = args.batch // world
    if distributed:
        if args.device == "cuda":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(args.ddp_backend)
    dev = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else args.device)
    torch.manual_seed(args.seed + rank); np.random.seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    say = print if is_main else (lambda *a, **k: None)

    data = load_data(args.cache_dir, args.obs_steps, args.horizon, use_ft=args.use_ft)
    train_eps = split_episodes("train", args.n_train_eps, data.kind)
    tr, va = data.frames(train_eps), data.frames(split_episodes("val", kind=data.kind))[::args.val_stride]
    state_norm, action_norm = data.fit_normalizers(tr)
    cams = tuple(data.cameras if args.cameras is None else args.cameras)
    train_set, val_set = DemoSet(data, tr, state_norm, action_norm, cams), DemoSet(data, va, state_norm, action_norm, cams)
    kw = dict(num_workers=args.workers, pin_memory=dev.type == "cuda", persistent_workers=args.workers > 0)
    sampler = torch.utils.data.distributed.DistributedSampler(train_set, world, rank, shuffle=True, drop_last=True, seed=args.seed) if distributed else None
    train_loader = torch.utils.data.DataLoader(train_set, per_gpu_batch, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    val_loader = torch.utils.data.DataLoader(val_set, 128, shuffle=False, **kw) if is_main else None

    model_state_dim = 0 if args.no_state else data.state_dim
    model = DPModel(args.backbone, cams, data.meta["crops"], args.obs_steps, args.horizon, data.action_dim, model_state_dim, args.down_dims, args.pool)
    if args.attn_init and args.pool != "attention":
        raise SystemExit("--attn_init needs --pool attention")
    if args.attn_init:
        if args.backbone != "frozen" or not cams:
            raise SystemExit("--attn_init needs --backbone frozen and at least one camera (the reward-model attention reads frozen ImageNet ResNet18 features)")
        model.encoder.init_attention(dict(a.split("=", 1) for a in args.attn_init), args.attn_freeze)
    elif args.attn_freeze:
        raise SystemExit("--attn_freeze needs --attn_init")
    model = model.to(dev)
    ema, sched = Ema(model), Schedule(100, dev)
    train_model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if dev.type == "cuda" else None) if distributed else model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-6)
    total = args.epochs * len(train_loader)
    lr_at = lambda s: args.lr * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    n_all, n_train = count_params(model)
    say(f"train frames {len(tr)} ({len(train_eps)} eps), val frames {len(va)}; params {n_all / 1e6:.1f}M, trainable {n_train / 1e6:.1f}M; cameras {cams or 'none (state only)'}; "
        f"{world} GPU(s), batch {args.batch} ({per_gpu_batch} per GPU), {len(train_loader)} steps per epoch")
    say("baselines (val):", json.dumps(baseline_metrics(data, va, action_norm)))
    config = {**vars(args), "cameras": list(cams), "kind": data.kind, "state_dim": model_state_dim, "action_dim": data.action_dim, "crops": data.meta["crops"],
              "state_norm": state_norm.state_dict(), "action_norm": action_norm.state_dict(), "goal_xyz": data.meta.get("goal_xyz"), "goal_R": data.meta.get("goal_R"), "ft_key": data.meta.get("ft_key"), "world_size": world}
    if is_main:
        (out / "config.json").write_text(json.dumps(config, indent=1))
    save = lambda name: torch.save({"config": config, "ema": ema.model.state_dict()}, out / name)

    step, best, log = 0, float("inf"), (open(out / "train_log.jsonl", "a") if is_main else None)
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train(); t0, losses = time.time(), []
        for batch in train_loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x0 = batch["action"].to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                t = torch.randint(0, sched.T, (x0.shape[0],), device=dev)
                noise = torch.randn_like(x0)
                eps = train_model(prepare_images(batch, cams, dev, True, args.aug_pad), batch["state"].to(dev), sched.add_noise(x0, noise, t), t)
            loss = nn.functional.mse_loss(eps.float(), noise)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0); opt.step(); ema.update(model)
            losses.append(loss.item()); step += 1
            if args.max_steps and step >= args.max_steps:
                break
        last = bool(args.max_steps and step >= args.max_steps)
        row = {"epoch": epoch, "step": step, "loss": float(np.mean(losses)), "sec": round(time.time() - t0, 1)}
        if is_main:
            if epoch % args.eval_every == 0 or epoch == args.epochs or last:
                row["val"] = evaluate(ema.model, sched, val_loader, action_norm, dev, cams, args.ddim_steps)
                if row["val"]["pos_mm"] < best:
                    best = row["val"]["pos_mm"]; save("best.pt")
            save("last.pt")
            if args.save_every and epoch % args.save_every == 0:
                save(f"epoch_{epoch:04d}.pt")
            print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()
        if distributed:
            dist.barrier()                                                    # rank 0 may be busy validating or saving
        if last:
            break
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
