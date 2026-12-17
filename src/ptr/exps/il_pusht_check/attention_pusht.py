#!/usr/bin/env python3
"""Attention maps of the diffusion policy's vision encoder on Push-T rollouts (NOT the mmt robot; sanity check of the imitation-learning pipeline).

    libs/genesis_gs_sim/.venv/bin/python src/ptr/exps/il_pusht_check/attention_pusht.py --run data/il/runs/pusht_dp_scratch --success_seed 100002 --fail_seed 100004 100030 --out_dir <folder>

Seeds 100000..max(seed) are rolled out in order with the same policy sampler state as eval_pusht.py, so a seed that succeeded (failed) there does so here. At every env step the latest 96 x 96
frame goes through the encoder (ResNet18 to layer3 -> 6 x 6 = 36 tokens) and the learned-attention pooler; its 2 queries each give a softmax over the 36 tokens (``Pool`` returns it).
Output per episode: a montage png (rows: frame, query 1, query 2; columns: evenly spaced steps) and an mp4 with the same three panels. Each map is scaled to its own maximum for display,
so only the pattern, not the absolute value, is comparable between frames. Attention shows where the pooler reads, it is not proof of what the policy uses.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pusht import PushTImageEnv, Policy  # noqa: E402  (also puts the repo, diffusion_policy and the Push-T site folder on sys.path)
from src.ptr.training.mmt_online_il import imagenet_normalize  # noqa: E402


@torch.no_grad()
def attention_of(policy: Policy, image01: np.ndarray) -> np.ndarray:
    """image01 (3, H, W) in [0, 1] -> (K, gh, gw) attention of the pooler over the token grid (summing to 1 per query)."""
    cam = policy.model.encoder.cams["rgb"]
    x = imagenet_normalize(torch.from_numpy(image01)[None, None].float().to(policy.dev))[:, 0]
    f = cam.stem(x)
    gh, gw = f.shape[-2:]
    _, att = cam.pool(f.flatten(2).transpose(1, 2) + cam.pos)
    return att[0].float().cpu().numpy().reshape(-1, gh, gw)


def overlay(frame_rgb: np.ndarray, att: np.ndarray, size: int) -> np.ndarray:
    base = cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_NEAREST)
    heat = cv2.resize(att / max(att.max(), 1e-9), (size, size), interpolation=cv2.INTER_LINEAR)
    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (0.45 * base + 0.55 * color).astype(np.uint8)


def rollout_with_attention(env, policy: Policy, seed: int, n_action_steps: int, max_steps: int) -> dict:
    env.seed(seed)
    obs = env.reset()
    n_obs = policy.cfg["obs_steps"]
    hist = collections.deque([obs] * n_obs, maxlen=n_obs)
    frames, atts, best, done, t = [(obs["image"] * 255).round().astype(np.uint8).transpose(1, 2, 0)], [attention_of(policy, obs["image"])], 0.0, False, 0
    while not done and t < max_steps:
        chunk = policy.chunk(np.stack([o["image"] for o in hist]), np.stack([o["agent_pos"] for o in hist]).astype(np.float32))
        for a in chunk[:n_action_steps]:
            obs, reward, done, _ = env.step(a); hist.append(obs); best = max(best, float(reward)); t += 1
            frames.append((obs["image"] * 255).round().astype(np.uint8).transpose(1, 2, 0)); atts.append(attention_of(policy, obs["image"]))
            if done or t >= max_steps:
                break
    return {"frames": frames, "atts": atts, "max_reward": best, "success": bool(done), "steps": t}


def save_outputs(ep: dict, tag: str, seed: int, out: Path, size: int = 192, cols: int = 8) -> None:
    n = len(ep["frames"])
    caption = f"{tag} seed {seed}: max reward {ep['max_reward']:.2f}, {'reached 0.95' if ep['success'] else 'did not reach 0.95'}, {ep['steps']} steps"
    idx = np.linspace(0, n - 1, cols).round().astype(int)
    rows = [np.concatenate([cv2.resize(ep["frames"][i], (size, size), interpolation=cv2.INTER_NEAREST) for i in idx], 1)]
    for q in range(ep["atts"][0].shape[0]):
        rows.append(np.concatenate([overlay(ep["frames"][i], ep["atts"][i][q], size) for i in idx], 1))
    img = np.concatenate(rows, 0)
    for c, i in enumerate(idx):
        cv2.putText(img, f"t={i}", (c * size + 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2); cv2.putText(img, f"t={i}", (c * size + 4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    for r, name in enumerate(["frame"] + [f"query {q + 1}" for q in range(len(rows) - 1)]):
        cv2.putText(img, name, (4, r * size + size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2); cv2.putText(img, name, (4, r * size + size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    bar = np.full((26, img.shape[1], 3), 255, np.uint8); cv2.putText(bar, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.imwrite(str(out / f"attention_{tag}_seed{seed}.png"), cv2.cvtColor(np.concatenate([bar, img], 0), cv2.COLOR_RGB2BGR))
    w = cv2.VideoWriter(str(out / f"attention_{tag}_seed{seed}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (size * len(rows), size + 26))
    for i in range(n):
        panels = [cv2.resize(ep["frames"][i], (size, size), interpolation=cv2.INTER_NEAREST)] + [overlay(ep["frames"][i], ep["atts"][i][q], size) for q in range(len(rows) - 1)]
        f = np.concatenate([bar[:26, :size * len(rows)].copy(), np.concatenate(panels, 1)], 0)
        cv2.putText(f, f"{tag} seed {seed}  step {i}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    w.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="diffusion run folder (not a regression run)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--success_seed", type=int, required=True)
    ap.add_argument("--fail_seed", type=int, nargs="+", required=True)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--n_action_steps", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--ddim_steps", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    policy = Policy(Path(args.run), args.ckpt, torch.device(args.device), args.ddim_steps)
    if policy.is_reg:
        raise SystemExit("give a diffusion run: the regression model reuses that run's encoder")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    env, wanted = PushTImageEnv(), {args.success_seed: "success", **{s: "fail" for s in args.fail_seed}}
    for seed in range(args.seed0, max(wanted) + 1):
        ep = rollout_with_attention(env, policy, seed, args.n_action_steps, args.max_steps)
        print(f"seed {seed}: max reward {ep['max_reward']:.3f} success {ep['success']}", flush=True)
        if seed in wanted:
            if ep["success"] != (wanted[seed] == "success"):
                print(f"WARNING: seed {seed} was expected to be a {wanted[seed]}")
            save_outputs(ep, wanted[seed], seed, out)


if __name__ == "__main__":
    main()
