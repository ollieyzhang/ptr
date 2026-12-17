#!/usr/bin/env python3
"""
Reach2DTrainer — single-process HIL-SERL (RLPD) trainer for the 2D reacher toy.

The end-to-end check that hil-serl actually LEARNS (the flow tests only proved
data moves). Reuses serl_launcher's SAC algorithm + RLPD 50/50 sampling with plain
online + demo/intervention ReplayBufferDataStores, running actor and learner in one
process (agentlace's 2-process path is validated separately and can be swapped in).

The SAC agent is built inline here (state-only variant of SACAgent.create) so each
task's training script is self-contained — copy this pattern for other tasks.

Outputs (saved to --out_dir, default sim/PTRSim/tmp/): three figures + metrics.json —
  1. demo_distribution.png : where the demonstrations start (partial coverage)
  2. training_curve.png     : eval success (full start distribution) vs env steps
  3. final_rollouts.png     : greedy trajectories from a grid of starts after RL

Online intervention: in --render mode a human drives with arrow/WASD keys (needs
pygame + a display); the env returns info["intervene_action"] and the transition
is routed to the demo buffer. For a headless/background run, --auto_intervene uses
a scripted oracle (move toward the goal) as a stand-in "human" so the intervention
data-path is exercised without a display.

Usage (run from sim/PTRSim/, matching the rest of PTRSim's runs/*.py scripts):
    .venv/bin/python envs/reach2d_env.py --n_demos 30 \
        --init_region -1 -0.3 -1 -0.3 --out demos_2d.pkl
    .venv/bin/python training/train_reach2d.py --demo_path demos_2d.pkl \
        --total_steps 20000 --utd 4   # saves to tmp/ by default; pass --out_dir to override
    # live human interventions (needs: uv add pygame):
    .venv/bin/python training/train_reach2d.py --demo_path demos_2d.pkl --render
    # headless intervention demo (scripted oracle):
    .venv/bin/python training/train_reach2d.py --demo_path demos_2d.pkl --auto_intervene
"""
from __future__ import annotations

import json
import pickle as pkl
import signal
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

_PTRSIM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PTRSIM_ROOT))

from envs.reach2d_env import Reach2DConfig, Reach2DEnv

_DEFAULT_OUT_DIR = str(_PTRSIM_ROOT / "tmp")


class Reach2DTrainer:
    """Single-process RLPD trainer for Reach2DEnv (reusable pattern for other tasks)."""

    def __init__(self, env_cfg: Reach2DConfig | None = None, *, demo_path: str | None = None,
                 seed: int = 0, render: bool = False, batch_size: int = 256,
                 cta_ratio: int = 2, discount: float = 0.97, utd: int = 1,
                 training_starts: int = 500, random_steps: int = 500,
                 ensemble_size: int = 2, subsample_size: int = 0, capacity: int = 200_000,
                 out_dir: str = _DEFAULT_OUT_DIR, auto_intervene: bool = False,
                 auto_intervene_prob: float = 0.1, label: str = "", grid_size: int = 41):
        from serl_launcher.data.data_store import ReplayBufferDataStore

        self.cfg = env_cfg or Reach2DConfig()
        self.seed = seed
        self.batch_size = batch_size
        self.cta_ratio = cta_ratio
        self.discount = discount
        self.utd = utd
        self.training_starts = training_starts
        self.random_steps = random_steps
        self.out_dir = Path(out_dir)
        self.label = label                               # output-filename prefix (condition tag)
        self.auto_intervene = auto_intervene
        self.auto_intervene_prob = auto_intervene_prob
        self.grid_size = grid_size
        self._airng = np.random.default_rng(seed + 7)   # auto-intervention RNG
        self.eval_history: list[tuple[int, float]] = []
        self.value_error_history: list[tuple[int, float]] = []
        self.grid_history: list[dict] = []
        self.demo_transitions: list[dict] = []

        self.env = Reach2DEnv(self.cfg, render_mode="human" if render else None)
        self.agent = self._build_agent(
            seed, self.env.observation_space.sample(), self.env.action_space.sample(),
            discount, ensemble_size, subsample_size)

        self.replay = ReplayBufferDataStore(self.env.observation_space, self.env.action_space, capacity=capacity)
        self.demo = ReplayBufferDataStore(self.env.observation_space, self.env.action_space, capacity=capacity)
        if demo_path:
            with open(demo_path, "rb") as f:
                self.demo_transitions = pkl.load(f)
            for tr in self.demo_transitions:
                self.demo.insert(tr)
        print(f"demo buffer: {len(self.demo)}  |  online buffer: {len(self.replay)}")

    # ---------------------------------------------------------------- SAC agent
    @staticmethod
    def _build_agent(seed, sample_obs, sample_action, discount, ensemble_size, subsample_size):
        """State-only SACAgent: serl_launcher's SAC + a trivial state encoder
        (no image encoders). Reuses SACAgent.create + serl networks."""
        import jax
        import flax.linen as nn
        from serl_launcher.agents.continuous.sac import SACAgent
        from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
        from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
        from serl_launcher.networks.mlp import MLP

        class StateEncoder(nn.Module):
            @nn.compact
            def __call__(self, observations, *args, **kwargs):
                s = observations["state"]
                if s.ndim == 2:
                    s = s.reshape(-1)
                elif s.ndim == 3:
                    s = s.reshape(s.shape[0], -1)
                return s

        enc = StateEncoder()
        net_kwargs = dict(hidden_dims=[256, 256], activations=nn.tanh,
                          use_layer_norm=True, activate_final=True)
        critic_backbone = ensemblize(partial(MLP, **net_kwargs), ensemble_size)(name="critic_ensemble")
        critic_def = partial(Critic, encoder=enc, network=critic_backbone)(name="critic")
        policy_def = Policy(
            encoder=enc, network=MLP(**net_kwargs), action_dim=sample_action.shape[-1],
            tanh_squash_distribution=True, std_parameterization="exp",
            std_min=1e-5, std_max=5, name="actor")
        temperature_def = GeqLagrangeMultiplier(
            init_value=1e-2, constraint_shape=(), constraint_type="geq", name="temperature")
        return SACAgent.create(
            jax.random.PRNGKey(seed), sample_obs, sample_action,
            actor_def=policy_def, critic_def=critic_def, temperature_def=temperature_def,
            discount=discount, backup_entropy=False,
            critic_ensemble_size=ensemble_size,
            critic_subsample_size=(subsample_size or None),
            image_keys=["state"])

    # ---------------------------------------------------------------- sampling
    def _sample_rlpd(self):
        """RLPD batch: half online + half demo (online-only until demo can fill)."""
        from serl_launcher.utils.train_utils import concat_batches
        half = self.batch_size // 2
        if len(self.demo) >= half and len(self.replay) >= half:
            rb = next(self.replay.get_iterator(sample_args={"batch_size": half}))
            db = next(self.demo.get_iterator(sample_args={"batch_size": half}))
            return concat_batches(rb, db, axis=0)
        return next(self.replay.get_iterator(sample_args={"batch_size": self.batch_size}))

    def _learn(self):
        crit = frozenset({"critic"})
        full = frozenset({"critic", "actor", "temperature"})
        for _ in range(self.utd):
            for _ in range(self.cta_ratio - 1):
                self.agent, _ = self.agent.update(self._sample_rlpd(), networks_to_update=crit)
            self.agent, _ = self.agent.update(self._sample_rlpd(), networks_to_update=full)

    def _oracle_action(self, pos) -> np.ndarray:
        """Scripted 'human' intervention: unit step toward the goal (+ noise)."""
        d = np.asarray(self.cfg.goal_center, np.float32) - np.asarray(pos, np.float32)
        a = d / (np.linalg.norm(d) + 1e-9)
        return np.clip(a + self._airng.normal(0, 0.1, 2), -1, 1).astype(np.float32)

    # ---------------------------------------------------------------- eval / rollout
    def _make_eval_env(self):
        eval_cfg = Reach2DConfig(
            init_regions=[(-self.cfg.bounds, self.cfg.bounds, -self.cfg.bounds, self.cfg.bounds)],
            goal_center=self.cfg.goal_center, goal_radius=self.cfg.goal_radius,
            max_step=self.cfg.max_step, max_steps=self.cfg.max_steps, obstacles=self.cfg.obstacles)
        return Reach2DEnv(eval_cfg)

    def _rollout(self, env, start=None, seed=0, greedy=True):
        """Roll out the current policy; return (trajectory (T,2), success)."""
        import jax
        obs, _ = env.reset(seed=seed)
        if start is not None:                       # force a specific start
            env._pos = np.asarray(start, np.float32)
            obs = env._obs()
        if env._in_goal(env._pos):                  # start already in goal -> success
            return np.asarray([env._pos.copy()]), True
        traj, key, done, info = [env._pos.copy()], jax.random.PRNGKey(seed), False, {}
        while not done:
            key, sk = jax.random.split(key)
            a = np.asarray(jax.device_get(self.agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=greedy)))
            obs, _, terminated, truncated, info = env.step(a)
            traj.append(env._pos.copy())
            done = terminated or truncated
        return np.asarray(traj), bool(info.get("is_success", False))

    def evaluate(self, n_episodes: int = 20) -> float:
        """Greedy success rate over the FULL start distribution."""
        env = self._make_eval_env()
        succ = sum(self._rollout(env, seed=self.seed + 1000 + i)[1] for i in range(n_episodes))
        return succ / max(n_episodes, 1)

    # ---------------------------------------------------------------- grid diagnostics
    def _grid_xs(self) -> np.ndarray:
        b = self.cfg.bounds
        return np.linspace(-0.95 * b, 0.95 * b, self.grid_size, dtype=np.float32)

    def _eval_grid(self):
        """Greedy-policy value V(s) = min-over-ensemble Q(s, pi(s)) and critic
        disagreement std-over-ensemble Q(s, pi(s)), over a fixed grid spanning
        the domain. Pure inference (no rng draws), so this never perturbs the
        training PRNG stream — safe to call from inside the training loop."""
        import jax
        xs = self._grid_xs()
        xx, yy = np.meshgrid(xs, xs, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)
        obs = jax.device_put({"state": pts.reshape(-1, 1, 2)})
        actions = np.asarray(self.agent.forward_policy(obs, train=False).mode())
        q = np.asarray(self.agent.forward_critic(obs, jax.device_put(actions), None, train=False))
        value = q.min(axis=0).reshape(self.grid_size, self.grid_size)
        disagree = q.std(axis=0).reshape(self.grid_size, self.grid_size)
        return value, disagree

    def _occupancy_grid(self, from_demo: bool = False) -> np.ndarray:
        """2D histogram of states actually inserted into a buffer so far
        (online replay by default; the static demo buffer for offline runs,
        which never grows an online buffer)."""
        b = self.cfg.bounds
        edges = np.linspace(-b, b, self.grid_size + 1)
        store = self.demo if from_demo else self.replay
        n = len(store)
        if n == 0:
            return np.zeros((self.grid_size, self.grid_size))
        states = np.asarray(store.dataset_dict["observations"]["state"][:n]).reshape(n, 2)
        hist, _, _ = np.histogram2d(states[:, 0], states[:, 1], bins=[edges, edges])
        return hist

    def _value_proxy_mse(self, value: np.ndarray) -> float:
        """MSE between the learned value grid and an analytic proxy V*(s) for
        optimal straight-line reaching: gamma^(steps_to_go-1), steps_to_go =
        ceil(dist-to-goal-boundary / max_step). Valid here because the online
        config has no obstacles and max_steps=100 always suffices; it's an
        approximation (assumes an achievable straight path), not exact ground
        truth, but is comparable across checkpoints/conditions."""
        xs = self._grid_xs()
        xx, yy = np.meshgrid(xs, xs, indexing="ij")
        gx, gy = self.cfg.goal_center
        d = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
        steps_to_go = np.ceil(np.maximum(d - self.cfg.goal_radius, 0) / self.cfg.max_step)
        v_star = np.where(d <= self.cfg.goal_radius, 1.0,
                          self.discount ** np.maximum(steps_to_go - 1, 0))
        return float(np.mean((value - v_star) ** 2))

    def _snapshot_grids(self, step: int, occupancy_from_demo: bool = False):
        value, disagree = self._eval_grid()
        occupancy = self._occupancy_grid(from_demo=occupancy_from_demo)
        self.grid_history.append({"step": step, "value": value, "disagree": disagree,
                                  "occupancy": occupancy})
        self.value_error_history.append((step, self._value_proxy_mse(value)))

    def _save_grid_frames(self, filename: str):
        if not self.grid_history:
            return
        steps = np.array([g["step"] for g in self.grid_history])
        value = np.stack([g["value"] for g in self.grid_history])
        disagree = np.stack([g["disagree"] for g in self.grid_history])
        occupancy = np.stack([g["occupancy"] for g in self.grid_history])
        np.savez(self.out_dir / filename, steps=steps, value=value, disagree=disagree,
                 occupancy=occupancy, grid_x=self._grid_xs(),
                 goal_center=np.asarray(self.cfg.goal_center, np.float32),
                 goal_radius=self.cfg.goal_radius, bounds=self.cfg.bounds)
        print(f"wrote {self.out_dir / filename}")

    # ---------------------------------------------------------------- main loop
    def train(self, total_steps: int = 20_000, eval_every: int = 2000, eval_episodes: int = 20):
        import jax
        key = jax.random.PRNGKey(self.seed)
        goal = np.asarray(self.cfg.goal_center, np.float32)
        obs, _ = self.env.reset(seed=self.seed)
        n_ep, ep_succ, n_intvn, t0 = 0, 0, 0, time.time()

        for step in range(total_steps):
            if step < self.random_steps:
                action = self.env.action_space.sample()
            else:
                key, sk = jax.random.split(key)
                action = np.asarray(jax.device_get(self.agent.sample_actions(
                    observations=jax.device_put(obs), seed=sk, argmax=False)))

            # Headless "human" intervention: scripted oracle takes over sometimes.
            forced = False
            if self.auto_intervene and step >= self.random_steps:
                pos = obs["state"][0]
                if (np.linalg.norm(pos - goal) > self.cfg.goal_radius
                        and self._airng.random() < self.auto_intervene_prob):
                    action = self._oracle_action(pos)
                    forced = True

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            intervened = forced or ("intervene_action" in info)
            if "intervene_action" in info:          # live keyboard override
                action = info["intervene_action"]
            if intervened:
                n_intvn += 1

            transition = dict(
                observations=obs, actions=np.asarray(action, np.float32),
                next_observations=next_obs, rewards=float(reward),
                masks=1.0 - float(terminated), dones=bool(terminated))
            self.replay.insert(transition)          # online: ALWAYS
            if intervened:
                self.demo.insert(transition)        # demo/intervention buffer: on override
            obs = next_obs

            if len(self.replay) >= self.training_starts:
                self._learn()

            if terminated or truncated:
                ep_succ += int(info.get("is_success", False))
                n_ep += 1
                obs, _ = self.env.reset()

            if (step + 1) % eval_every == 0:
                sr = self.evaluate(eval_episodes)
                self.eval_history.append((step + 1, sr))
                self._snapshot_grids(step + 1)
                sps = (step + 1) / (time.time() - t0)
                print(f"[step {step+1:6d}] eval success {sr:5.1%} | "
                      f"train episodes {n_ep} (succ {ep_succ}) | interventions {n_intvn} | "
                      f"{sps:.0f} env-steps/s")

        self.env.close()
        self._save_outputs(n_intvn)
        print("done.")

    # ---------------------------------------------------------------- figures
    def _fname(self, base: str) -> str:
        """Prefix an output filename with the condition label (e.g. no_intvn_metrics.json)."""
        return f"{self.label}_{base}" if self.label else base

    def _save_outputs(self, n_intvn: int):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        final_sr = self.eval_history[-1][1] if self.eval_history else float("nan")
        with open(self.out_dir / self._fname("metrics.json"), "w") as f:
            json.dump({"eval_history": self.eval_history, "final_success": final_sr,
                       "interventions": n_intvn, "auto_intervene": self.auto_intervene,
                       "n_demos_transitions": len(self.demo_transitions),
                       "value_error_history": self.value_error_history,
                       "goal_center": list(self.cfg.goal_center),
                       "goal_radius": self.cfg.goal_radius}, f, indent=2)
        self._save_grid_frames(self._fname("value_frames.npz"))
        try:
            import matplotlib
            matplotlib.use("Agg")   # headless
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"matplotlib unavailable ({e}); wrote metrics.json only. `uv add matplotlib`.")
            return
        self._plot_demo_distribution(plt)
        self._plot_training_curve(plt)
        self._plot_final_rollouts(plt)
        print(f"figures + metrics saved to {self.out_dir}/")

    def _draw_scene(self, ax):
        b = self.cfg.bounds
        ax.set_xlim(-b, b); ax.set_ylim(-b, b); ax.set_aspect("equal")
        for (xlo, xhi, ylo, yhi) in self.cfg.obstacles:
            ax.add_patch(__import__("matplotlib").patches.Rectangle(
                (xlo, ylo), xhi - xlo, yhi - ylo, color="0.4"))
        gx, gy = self.cfg.goal_center
        ax.add_patch(__import__("matplotlib").patches.Circle(
            (gx, gy), self.cfg.goal_radius, color="green", alpha=0.3))
        ax.plot([gx], [gy], "g*", ms=12)

    def _plot_demo_distribution(self, plt):
        fig, ax = plt.subplots(figsize=(5, 5))
        self._draw_scene(ax)
        starts, prev_done = [], True
        for tr in self.demo_transitions:
            p = np.asarray(tr["observations"]["state"]).reshape(-1)[:2]
            if prev_done:
                starts.append(p)
            ax.plot(p[0], p[1], ".", color="tab:blue", ms=2, alpha=0.25)
            prev_done = bool(tr["dones"])
        if starts:
            s = np.asarray(starts)
            ax.scatter(s[:, 0], s[:, 1], c="red", s=30, label="demo starts", zorder=5)
        ax.set_title(f"Demonstration coverage ({len(starts)} demos)")
        ax.legend(loc="upper left")
        fig.savefig(self.out_dir / self._fname("demo_distribution.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    def _plot_training_curve(self, plt):
        if not self.eval_history:
            return
        steps, sr = zip(*self.eval_history)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(steps, [s * 100 for s in sr], "-o")
        ax.set_xlabel("env steps"); ax.set_ylabel("eval success (%)")
        ax.set_ylim(-2, 102); ax.grid(alpha=0.3)
        tag = "with interventions" if self.auto_intervene else "no interventions"
        ax.set_title(f"Online RLPD ({tag}, full start distribution)")
        fig.savefig(self.out_dir / self._fname("training_curve.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

    def _rollout_grid_figure(self, plt, out_name, title, grid=6):
        """Greedy rollouts from a grid of starts across the full domain; save PNG +
        raw data. Reused by both the online-final and offline (demos-only) figures
        so they share the SAME start positions and are directly comparable."""
        env = self._make_eval_env()
        fig, ax = plt.subplots(figsize=(5, 5))
        self._draw_scene(ax)
        xs = np.linspace(-0.9 * self.cfg.bounds, 0.9 * self.cfg.bounds, grid)
        n_succ, n_eval, rollouts = 0, 0, []
        for i, sx in enumerate(xs):
            for j, sy in enumerate(xs):
                start = np.array([sx, sy], np.float32)
                if env._in_goal(start):          # trivial start (already in goal) -> exclude
                    ax.plot(sx, sy, "x", color="0.6", ms=6)
                    rollouts.append({"traj": start.reshape(1, 2), "success": True, "trivial": True})
                    continue
                n_eval += 1
                traj, ok = self._rollout(env, start=start, seed=self.seed + i * grid + j)
                n_succ += ok
                rollouts.append({"traj": traj, "success": bool(ok), "trivial": False})
                ax.plot(traj[:, 0], traj[:, 1], "-", lw=1,
                        color=("tab:green" if ok else "tab:red"), alpha=0.7)
                ax.plot(traj[0, 0], traj[0, 1], ".", color="black", ms=4)
        ax.set_title(f"{title}: {n_succ}/{n_eval} non-trivial starts reach goal")
        fig.savefig(self.out_dir / f"{out_name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        with open(self.out_dir / f"{out_name}_data.pkl", "wb") as f:
            pkl.dump({"rollouts": rollouts, "n_success": int(n_succ), "n_eval": int(n_eval),
                      "grid": grid, "goal_center": list(self.cfg.goal_center),
                      "goal_radius": self.cfg.goal_radius, "bounds": self.cfg.bounds,
                      "obstacles": list(self.cfg.obstacles)}, f)
        return int(n_succ)

    def _plot_final_rollouts(self, plt, grid=6):
        self._rollout_grid_figure(plt, self._fname("final_rollouts"), "Final greedy rollouts", grid)

    # ---------------------------------------------------------------- offline (demos only)
    def train_offline(self, n_updates: int, eval_every: int = 2500, eval_episodes: int = 20):
        """Train the SAC agent PURELY on the demo buffer (no env interaction, no
        interventions), then plot greedy rollouts from the same grid as the online
        run. Shows that demonstrations alone don't generalize past their coverage."""
        import json
        crit = frozenset({"critic"})
        full = frozenset({"critic", "actor", "temperature"})

        def demo_batch():
            return next(self.demo.get_iterator(sample_args={"batch_size": self.batch_size}))

        for u in range(n_updates):
            for _ in range(self.cta_ratio - 1):
                self.agent, _ = self.agent.update(demo_batch(), networks_to_update=crit)
            self.agent, _ = self.agent.update(demo_batch(), networks_to_update=full)
            if (u + 1) % eval_every == 0:
                sr = self.evaluate(eval_episodes)
                self.eval_history.append((u + 1, sr))
                self._snapshot_grids(u + 1, occupancy_from_demo=True)
                print(f"[offline update {u+1:6d}] eval success {sr:5.1%} "
                      f"(full start distribution)")

        self.out_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # Label prefixes the WHOLE basename (not via self._fname, which would
        # duplicate "demo_only" if label already encodes it, e.g. "s0_demo_only").
        prefix = f"{self.label}_" if self.label else "demo_only_"
        rollouts_name = f"{prefix}rollouts"
        n = self._rollout_grid_figure(plt, rollouts_name, "Demos-only (offline RL) rollouts")
        if self.eval_history:   # offline learning curve (updates vs eval success)
            steps, sr = zip(*self.eval_history)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(steps, [s * 100 for s in sr], "-o", color="tab:red")
            ax.set_xlabel("offline updates"); ax.set_ylabel("eval success (%)")
            ax.set_ylim(-2, 102); ax.grid(alpha=0.3)
            ax.set_title("Demos-only (offline IL) — eval success")
            fig.savefig(self.out_dir / f"{prefix}training_curve.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
        with open(self.out_dir / f"{prefix}metrics.json", "w") as f:
            json.dump({"eval_history": self.eval_history, "n_updates": n_updates,
                       "grid_success": n,
                       "value_error_history": self.value_error_history}, f, indent=2)
        self._save_grid_frames(f"{prefix}value_frames.npz")
        print(f"demos-only: {n}/36 grid starts reach goal -> {self.out_dir}/{rollouts_name}.png")


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo_path", default=None)
    p.add_argument("--total_steps", type=int, default=20000)
    p.add_argument("--training_starts", type=int, default=500)
    p.add_argument("--random_steps", type=int, default=500)
    p.add_argument("--utd", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--cta_ratio", type=int, default=2)
    p.add_argument("--discount", type=float, default=0.97)
    p.add_argument("--critic_ensemble_size", type=int, default=2)
    p.add_argument("--critic_subsample_size", type=int, default=0)
    p.add_argument("--goal", type=float, nargs=2, default=[0.8, 0.8])
    p.add_argument("--goal_radius", type=float, default=0.15)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--dense", action="store_true")
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--eval_episodes", type=int, default=20)
    p.add_argument("--render", action="store_true", help="Live pygame render + keyboard intervention.")
    p.add_argument("--auto_intervene", action="store_true", help="Headless scripted-oracle interventions.")
    p.add_argument("--auto_intervene_prob", type=float, default=0.1)
    p.add_argument("--out_dir", default=_DEFAULT_OUT_DIR)
    p.add_argument("--label", default="",
                   help="Output-filename prefix tagging the condition, e.g. `no_intvn` -> "
                        "no_intvn_metrics.json / no_intvn_training_curve.png / "
                        "no_intvn_final_rollouts(_data).*. Keeps conditions side by side.")
    p.add_argument("--offline_updates", type=int, default=0,
                   help="If >0: train PURELY on demos for this many steps (no env, no "
                        "interventions), then plot demo_only_rollouts.png and exit.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = Reach2DConfig(
        init_regions=[(-1.0, 1.0, -1.0, 1.0)],   # online: full start distribution
        goal_center=tuple(args.goal), goal_radius=args.goal_radius,
        max_steps=args.max_steps, dense=args.dense)
    trainer = Reach2DTrainer(
        cfg, demo_path=args.demo_path, seed=args.seed, render=args.render,
        batch_size=args.batch_size, cta_ratio=args.cta_ratio, discount=args.discount,
        utd=args.utd, training_starts=args.training_starts, random_steps=args.random_steps,
        ensemble_size=args.critic_ensemble_size, subsample_size=args.critic_subsample_size,
        out_dir=args.out_dir, auto_intervene=args.auto_intervene,
        auto_intervene_prob=args.auto_intervene_prob, label=args.label)
    if args.offline_updates > 0:
        trainer.train_offline(args.offline_updates, eval_episodes=args.eval_episodes)
    else:
        trainer.train(args.total_steps, eval_every=args.eval_every, eval_episodes=args.eval_episodes)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
