#!/usr/bin/env python3
"""Closed-loop Push-T evaluation (NOT the mmt robot: a public sanity check of the imitation-learning pipeline) of the policies of src/ptr/training/mmt_online_il_dp.py (diffusion) and mmt_online_il_reg.py (regression) -- the sanity check of the two pipelines on a public task.

    libs/genesis_gs_sim/.venv/bin/python src/ptr/exps/il_pusht_check/eval_pusht.py --run data/il/runs/pusht_dp --episodes 50
    libs/genesis_gs_sim/.venv/bin/python src/ptr/exps/il_pusht_check/eval_pusht.py --run data/il/runs/pusht_reg --episodes 50

``--run`` is a diffusion run folder (config.json + ckpt) or a regression run folder (best.pt holding the head and the path of the diffusion run whose frozen encoder it uses).

Protocol as the Diffusion Policy PushTImageRunner: environment seeds 100000..100000+N-1, the observation history is the last ``obs_steps`` env steps (the first frame repeated at the start),
the policy predicts a 16-step chunk of absolute agent targets and the first ``--n_action_steps`` (8) are executed, at most 300 env steps, the episode ends when the coverage exceeds 0.95.
Reported: mean over episodes of the maximum reward (= Diffusion Policy's test_mean_score; reward = coverage / 0.95 clipped to 1) and the fraction of episodes that reached the 0.95 coverage.
The Diffusion Policy paper reports about 0.9 for its image-based policies after full training (about 3000 epochs); a short run will be lower.
The simulator needs pymunk < 7, pygame, shapely, matplotlib (installed in data/pusht_il/site) and the gym -> gymnasium alias below.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
_REPO_ROOT = Path(__file__).resolve().parents[4]
for p in (_REPO_ROOT / "libs/diffusion_policy", _REPO_ROOT / "data/pusht_il/site", _REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import gymnasium  # noqa: E402

sys.modules.setdefault("gym", gymnasium); sys.modules.setdefault("gym.spaces", gymnasium.spaces)       # Diffusion Policy's env imports `gym`

from diffusion_policy.env.pusht.pusht_image_env import PushTImageEnv  # noqa: E402
from src.ptr.training.mmt_online_il import Normalizer, ObsEncoder, imagenet_normalize  # noqa: E402
from src.ptr.training.mmt_online_il_dp import DPModel, Schedule, predict_chunks  # noqa: E402
from src.ptr.training.mmt_online_il_reg import RegHead  # noqa: E402


class Policy:
    """Loads a diffusion or a regression run; ``chunk(images, states)`` -> absolute action targets (H, 2)."""

    def __init__(self, run: Path, ckpt: str, device, ddim_steps: int):
        self.dev, self.ddim_steps = device, ddim_steps
        reg_path = run / "best.pt"
        ck = torch.load(reg_path if (run / "reg_log.jsonl").exists() else run / ckpt, map_location="cpu")
        self.is_reg = "head" in ck
        dp_ck = torch.load(ck["dp_ckpt"], map_location="cpu") if self.is_reg else ck
        cfg = self.cfg = dp_ck["config"]
        self.state_norm, self.action_norm = Normalizer.from_state(cfg["state_norm"]), Normalizer.from_state(cfg["action_norm"])
        self.cams = tuple(cfg["cameras"])
        if self.is_reg:
            self.enc = ObsEncoder(cfg["backbone"], self.cams, cfg["crops"], cfg["obs_steps"], state_dim=cfg["state_dim"])
            self.enc.load_state_dict({k[len("encoder."):]: v for k, v in dp_ck["ema"].items() if k.startswith("encoder.")}); self.enc = self.enc.to(device).eval()
            self.head = RegHead(self.enc.cond_dim, cfg["horizon"], cfg["action_dim"], ck["hidden"]); self.head.load_state_dict(ck["head"]); self.head = self.head.to(device).eval()
        else:
            self.model = DPModel(cfg["backbone"], self.cams, cfg["crops"], cfg["obs_steps"], cfg["horizon"], cfg["action_dim"], cfg["state_dim"], cfg["down_dims"])
            self.model.load_state_dict(ck["ema"]); self.model = self.model.to(device).eval()
            self.sched, self.gen = Schedule(100, device), torch.Generator(device=device).manual_seed(0)

    @torch.no_grad()
    def chunk(self, images: np.ndarray, states: np.ndarray) -> np.ndarray:        # images (T, 3, H, W) in [0, 1], states (T, 2)
        imgs = {c: imagenet_normalize(torch.from_numpy(images)[None].float().to(self.dev)) for c in self.cams}
        state = torch.from_numpy(self.state_norm.norm(states))[None].to(self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.is_reg:
                vis = self.enc.vision(imgs)
                out = self.head(self.enc.cond(vis, state).float())
            else:
                out = predict_chunks(self.model, self.sched, imgs, state, self.dev, self.ddim_steps, self.gen)
        return self.action_norm.denorm(out[0].float().cpu().numpy())


def rollout(env: PushTImageEnv, policy: Policy, seed: int, n_action_steps: int, max_steps: int) -> tuple[float, bool, int, list]:
    env.seed(seed)
    obs = env.reset()
    hist = collections.deque([obs] * policy.cfg["obs_steps"], maxlen=policy.cfg["obs_steps"])
    best, done, t, executed = 0.0, False, 0, []
    while not done and t < max_steps:
        actions = policy.chunk(np.stack([o["image"] for o in hist]), np.stack([o["agent_pos"] for o in hist]).astype(np.float32))
        for a in actions[:n_action_steps]:
            obs, reward, done, _ = env.step(a); executed.append(np.array(a, np.float32))
            hist.append(obs); best = max(best, float(reward)); t += 1
            if done or t >= max_steps:
                break
    return best, bool(done), t, executed


def write_video(path: Path, seed: int, actions: list, label: str, size: int = 384, fps: int = 10) -> float:
    """Replays the recorded actions (same seed, deterministic physics) in a larger render and writes an mp4 with a caption. Returns the max reward of the replay."""
    import cv2
    env = PushTImageEnv(render_size=size); env.seed(seed); env.reset()
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    best = 0.0
    for k, a in enumerate([None] + list(actions)):
        if a is not None:
            _, r, _, _ = env.step(a); best = max(best, float(r))
        frame = np.ascontiguousarray(env.render("rgb_array"))
        cv2.putText(frame, f"{label}  step {k}  reward {best:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(frame, f"{label}  step {k}  reward {best:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        w.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    w.release()
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--n_action_steps", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--ddim_steps", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--video_dir", help="also write mp4 replays of some successful and some failed episodes to this folder")
    ap.add_argument("--n_videos", type=int, default=3, help="per outcome (success / failure)")
    args = ap.parse_args()
    run = Path(args.run)
    policy = Policy(run, args.ckpt, torch.device(args.device), args.ddim_steps)
    if policy.cfg["kind"] != "pusht":
        raise SystemExit("this evaluation is for Push-T runs only")
    env, rows, t0, recorded = PushTImageEnv(), [], time.time(), {}
    for k in range(args.episodes):
        best, success, steps, executed = rollout(env, policy, args.seed0 + k, args.n_action_steps, args.max_steps)
        recorded[args.seed0 + k] = executed
        rows.append({"seed": args.seed0 + k, "max_reward": best, "success": success, "steps": steps})
        print(f"seed {args.seed0 + k}: max reward {best:.3f} success {success} steps {steps} | running mean {np.mean([r['max_reward'] for r in rows]):.3f} ({time.time() - t0:.0f}s)", flush=True)
    result = {"mean_max_reward": float(np.mean([r["max_reward"] for r in rows])), "success_rate": float(np.mean([r["success"] for r in rows])), "episodes": args.episodes, "rows": rows}
    if args.video_dir:
        vd = Path(args.video_dir); vd.mkdir(parents=True, exist_ok=True)
        ok = [r for r in rows if r["success"]][:args.n_videos]
        bad = sorted([r for r in rows if not r["success"]], key=lambda r: r["max_reward"])
        bad = ([bad[0], bad[len(bad) // 2], bad[-1]] if len(bad) >= 3 else bad)[:args.n_videos]          # worst, median, best of the failures
        for tag, group in (("success", ok), ("fail", bad)):
            for r in group:
                label = f"{run.name} {tag} seed {r['seed']}"
                replay = write_video(vd / f"{run.name}_{tag}_seed{r['seed']}.mp4", r["seed"], recorded[r["seed"]], label)
                if abs(replay - r["max_reward"]) > 1e-4:
                    print(f"WARNING: replay of seed {r['seed']} gave max reward {replay:.4f}, the rollout had {r['max_reward']:.4f}")
        print(f"videos: {sorted(p.name for p in vd.glob(run.name + '_*.mp4'))}")
    (run / "pusht_eval.json").write_text(json.dumps(result, indent=1))
    print(f"RESULT {run.name}: mean max reward {result['mean_max_reward']:.3f}, success rate {result['success_rate']:.2f} over {args.episodes} episodes")


if __name__ == "__main__":
    main()
