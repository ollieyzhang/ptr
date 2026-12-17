#!/usr/bin/env python3
"""Regression head on top of a trained (and now frozen) ResNet18 + attention encoder from mmt_online_il_dp.py.

Reads a diffusion run folder (config.json + best.pt), computes the encoder features of every frame once (eval mode, no augmentation), and trains an MLP that regresses the whole
normalized 16 x 10 relative action chunk from [features of the 5 observation steps, tip pose in the insertion frame] with MSE. Same data, split, normalization and metrics as the diffusion run,
so the numbers are directly comparable (the encoder is the only thing that differs between the two diffusion runs it is probed with).

    libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_reg.py --dp_run data/il/runs/dp_scratch_200 --out_dir data/il/runs/reg_scratch_200
    libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_reg.py --dp_run data/il/runs/dp_frozen_30  --out_dir data/il/runs/reg_frozen_30

``--ckpt last.pt`` probes the last instead of the best diffusion checkpoint. The regression head is a probe of the features, not the final policy: it predicts one chunk (the mean of the demos
given the observation), so it cannot represent several ways to do the task.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.training.mmt_online_il import (Normalizer, ObsEncoder, baseline_metrics, chunk_metrics, count_params, load_data,  # noqa: E402
                                            prepare_images, split_episodes)


@torch.no_grad()
def encode_all(encoder: ObsEncoder, data, frames: np.ndarray, cams, device, batch: int = 256) -> torch.Tensor:
    """Per-frame vision features (N, vision_dim) for the given frames (rows of other frames stay zero)."""
    feats = torch.zeros(data.N, encoder.vision_dim, device=device)
    for s in range(0, len(frames), batch):
        idx = frames[s:s + batch]
        b = {c: torch.from_numpy(np.ascontiguousarray(data.images[c][idx]))[:, None] for c in cams}      # (B, 1, H, W, 3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats[torch.from_numpy(idx).to(device)] = encoder.vision(prepare_images(b, cams, device, False))[:, 0].float()
    return feats


def build_inputs(feats: torch.Tensor | None, data, state_norm: Normalizer, frames: np.ndarray, device) -> torch.Tensor:
    oi = torch.from_numpy(data.obs_idx[frames]).to(device)                       # (M, T)
    state = torch.from_numpy(state_norm.norm(data.state)).to(device)[oi]         # (M, T, 10)
    parts = [state] if feats is None else [feats[oi], state]
    return torch.cat(parts, -1).flatten(1)


class RegHead(nn.Module):
    def __init__(self, in_dim: int, horizon: int, action_dim: int, hidden: int = 1024, p: float = 0.1):
        super().__init__()
        self.horizon, self.action_dim = horizon, action_dim
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, horizon * action_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.horizon, self.action_dim)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dp_run", required=True, help="folder of a mmt_online_il_dp.py run")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--cache_dir", help="default: the one the diffusion run used")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(Path(args.dp_run) / args.ckpt, map_location="cpu")
    cfg = ck["config"]
    cams = tuple(cfg["cameras"])
    data = load_data(args.cache_dir or cfg["cache_dir"], cfg["obs_steps"], cfg["horizon"], load_images=bool(cams), use_ft=bool(cfg.get("use_ft", False)))
    state_norm, action_norm = Normalizer.from_state(cfg["state_norm"]), Normalizer.from_state(cfg["action_norm"])
    splits = {s: data.frames(split_episodes(s, cfg["n_train_eps"], data.kind)) for s in ("train", "val", "test")}

    feats = None
    if cams:
        enc = ObsEncoder(cfg["backbone"], cams, cfg["crops"], cfg["obs_steps"], state_dim=cfg["state_dim"], pool=cfg.get("pool", "attention"))
        enc.load_state_dict({k[len("encoder."):]: v for k, v in ck["ema"].items() if k.startswith("encoder.")})
        enc = enc.to(dev).eval()
        needed = np.unique(np.concatenate([data.obs_idx[f].ravel() for f in splits.values()]))
        t0 = time.time(); feats = encode_all(enc, data, needed, cams, dev); print(f"encoded {len(needed)} frames in {time.time() - t0:.0f}s, vision_dim {enc.vision_dim}")
        del enc
    X = {s: build_inputs(feats, data, state_norm, f, dev) for s, f in splits.items()}
    Y = {s: torch.from_numpy(action_norm.norm(data.actions[f])).to(dev) for s, f in splits.items()}
    print({s: tuple(x.shape) for s, x in X.items()}, "| baselines (val):", json.dumps(baseline_metrics(data, splits["val"], action_norm)))

    head = RegHead(X["train"].shape[1], cfg["horizon"], cfg["action_dim"], args.hidden).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    n = len(X["train"]); steps_per = n // args.batch; total = args.epochs * steps_per
    print(f"head params {count_params(head)[0] / 1e6:.1f}M, train samples {n}")

    @torch.no_grad()
    def evaluate(split: str) -> dict:
        head.eval()
        return chunk_metrics(head(X[split]).cpu().numpy(), Y[split].cpu().numpy(), action_norm)

    step, best, log = 0, float("inf"), open(out / "reg_log.jsonl", "a")
    for epoch in range(1, args.epochs + 1):
        head.train(); perm = torch.randperm(n, device=dev); losses = []
        for b in range(steps_per):
            for g in opt.param_groups:
                g["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * step / total))
            idx = perm[b * args.batch:(b + 1) * args.batch]
            loss = nn.functional.mse_loss(head(X["train"][idx]), Y["train"][idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item()); step += 1
        row = {"epoch": epoch, "loss": float(np.mean(losses))}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            row["val"] = evaluate("val")
            if row["val"]["pos_mm"] < best:
                best = row["val"]["pos_mm"]; torch.save({"head": head.state_dict(), "dp_config": cfg, "dp_ckpt": str(Path(args.dp_run) / args.ckpt), "hidden": args.hidden}, out / "best.pt")
        print(json.dumps(row), flush=True); log.write(json.dumps(row) + "\n"); log.flush()

    best_ck = torch.load(out / "best.pt", map_location=dev); head.load_state_dict(best_ck["head"])
    result = {"val": evaluate("val"), "test": evaluate("test"), "test_hold_still": baseline_metrics(data, splits["test"], action_norm)["hold_still"]}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print("final (best-val head):", json.dumps(result))


if __name__ == "__main__":
    main()
