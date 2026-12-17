#!/usr/bin/env python3
"""
Reach2DEnv — a 2D circle-robot reaching task, a toy testbed for the hil-serl
online-RL pipeline before moving to the real robot.

A circle robot lives in the square domain [-1, 1] x [-1, 1]. Each step it commands
a small delta (the action); it must reach a goal region. The observation is
state-only ({"state": (1, 2)} = the robot's [x, y]) and the action is a 2-D delta
in [-1, 1] scaled by ``max_step`` — the SAME contract our state-only SAC agent and
buffers expect, so this env drops straight into the hil-serl loop.

Why this exists
---------------
The flow tests proved data moves through hil-serl correctly; they never checked the
algorithm *learns*. This env does: give demonstrations that cover only PART of the
start-state distribution, then let online RL + human (keyboard) interventions fill
the rest — HIL-SERL's core thesis. It's also the seed for the later "why IL fails"
demo: turn on U-shape obstacles to shrink the valid state distribution (reaching
with obstacles ≈ a car-part assembly / insertion task).

Key features
------------
  * Partial-coverage starts: ``init_regions`` is a list of rectangles; demos use a
    subset, online uses the full domain.
  * Sparse reward (1.0 inside the goal region), terminated on reach, truncated at
    ``max_steps``. ``dense=True`` gives a shaped reward for debugging.
  * Obstacles: functional axis-aligned-rectangle collision + a ``u_shape()``
    factory. OFF by default (``obstacles=[]``); turn on later to shrink the
    reachable distribution.
  * Keyboard intervention + rendering via pygame (OPTIONAL, lazy-imported). The env
    core is pure numpy and runs headless. In render_mode="human", arrow/WASD keys
    drive the robot and the transition is flagged via info["intervene_action"] —
    exactly what the hil-serl actor loop routes to the demo buffer.

Observation : {"state": Box((1, 2), float32)}   ([x, y] in [-1, 1])
Action      : Box((2,), float32) in [-1, 1]      (delta, scaled by max_step)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import gymnasium as gym
    from gymnasium.spaces import Box, Dict as DictSpace
except ImportError as e:
    raise ImportError("Reach2DEnv requires gymnasium (`uv add gymnasium`).") from e

Rect = tuple[float, float, float, float]  # (x_lo, x_hi, y_lo, y_hi)


def u_shape(center=(0.0, 0.0), width=0.9, height=0.9, thickness=0.18,
            opening: str = "up") -> list[Rect]:
    """Return three rectangles forming a U (opening toward ``opening``).

    Use as ``obstacles`` to force the robot around/into a pocket — a stand-in for
    the tight valid state distribution of an insertion/assembly task. Shrink
    ``width``/grow ``thickness`` to tighten the reachable corridor.
    """
    cx, cy = center
    w, h, t = width / 2, height / 2, thickness
    # Base + two walls; rotate the layout by choosing which side stays open.
    base = (cx - w, cx + w, cy - h, cy - h + t)          # bottom bar
    left = (cx - w, cx - w + t, cy - h, cy + h)          # left wall
    right = (cx + w - t, cx + w, cy - h, cy + h)         # right wall
    rects = {"up": [base, left, right],
             "down": [(cx - w, cx + w, cy + h - t, cy + h), left, right],
             "left": [right, (cx - w, cx + w, cy - h, cy - h + t),
                      (cx - w, cx + w, cy + h - t, cy + h)],
             "right": [left, (cx - w, cx + w, cy - h, cy - h + t),
                       (cx - w, cx + w, cy + h - t, cy + h)]}
    return rects.get(opening, [base, left, right])


@dataclass
class Reach2DConfig:
    bounds: float = 1.0                                   # domain is [-bounds, bounds]^2
    # Start-state distribution: list of (x_lo,x_hi,y_lo,y_hi). Default = full domain.
    init_regions: list[Rect] = field(default_factory=lambda: [(-1.0, 1.0, -1.0, 1.0)])
    goal_center: tuple[float, float] = (0.8, 0.8)
    goal_radius: float = 0.15
    robot_radius: float = 0.05                            # for collision + rendering
    max_step: float = 0.05                                # action scale (delta per step)
    max_steps: int = 100                                  # truncation horizon
    dense: bool = False                                   # dense shaping vs sparse
    step_penalty: float = 0.0                             # per-step cost (optional)
    obstacles: list[Rect] = field(default_factory=list)   # [] = none (default)
    action_noise: float = 0.0                             # std of gaussian on applied delta

    @property
    def state_dim(self) -> int:
        return 2


class Reach2DEnv(gym.Env):
    """2D reaching task compatible with the hil-serl state-only pipeline."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, config: Reach2DConfig | None = None, *, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or Reach2DConfig()
        self.render_mode = render_mode
        b = self.cfg.bounds
        self.observation_space = DictSpace(
            {"state": Box(-b, b, shape=(1, self.cfg.state_dim), dtype=np.float32)})
        self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self._pos = np.zeros(2, np.float32)
        self._t = 0
        # pygame handles (created lazily on first human render)
        self._screen = None
        self._clock = None

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> dict:
        return {"state": self._pos.reshape(1, 2).astype(np.float32)}

    def _in_goal(self, pos: np.ndarray) -> bool:
        return float(np.linalg.norm(pos - np.asarray(self.cfg.goal_center))) <= self.cfg.goal_radius

    def _collides(self, pos: np.ndarray) -> bool:
        """True if the robot center is inside any obstacle rectangle (inflated by
        the robot radius). Axis-aligned; cheap and good enough for the toy."""
        r = self.cfg.robot_radius
        for (xlo, xhi, ylo, yhi) in self.cfg.obstacles:
            if (xlo - r) <= pos[0] <= (xhi + r) and (ylo - r) <= pos[1] <= (yhi + r):
                return True
        return False

    def _sample_start(self, rng) -> np.ndarray:
        """Sample a collision-free, non-goal start from init_regions."""
        b = self.cfg.bounds
        for _ in range(1000):
            xlo, xhi, ylo, yhi = self.cfg.init_regions[rng.integers(len(self.cfg.init_regions))]
            pos = np.array([rng.uniform(max(xlo, -b), min(xhi, b)),
                            rng.uniform(max(ylo, -b), min(yhi, b))], np.float32)
            if not self._collides(pos) and not self._in_goal(pos):
                return pos
        return pos  # give up after many tries; return last sample

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._pos = self._sample_start(self.np_random)
        self._t = 0
        if self.render_mode == "human":
            self.render()
        return self._obs(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, np.float32), -1.0, 1.0)

        # Human-in-the-loop: keyboard overrides the policy action when driving.
        intervene = self._poll_intervention()
        applied = intervene if intervene is not None else action

        delta = applied * self.cfg.max_step
        if self.cfg.action_noise > 0:
            delta = delta + self.np_random.normal(0, self.cfg.action_noise, size=2).astype(np.float32)

        # Per-axis move with obstacle rejection (slide along walls).
        b = self.cfg.bounds
        nxt = self._pos.copy()
        for i in (0, 1):
            trial = nxt.copy()
            trial[i] = np.clip(nxt[i] + delta[i], -b, b)
            if not self._collides(trial):
                nxt = trial
        self._pos = nxt
        self._t += 1

        reached = self._in_goal(self._pos)
        if self.cfg.dense:
            reward = -float(np.linalg.norm(self._pos - np.asarray(self.cfg.goal_center)))
        else:
            reward = 1.0 if reached else 0.0
        reward -= self.cfg.step_penalty

        terminated = bool(reached)
        truncated = self._t >= self.cfg.max_steps
        info: dict = {"is_success": reached}
        if intervene is not None:
            info["intervene_action"] = np.asarray(applied, np.float32)

        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------- demonstration collection
    @staticmethod
    def _demo_transition(obs, action, next_obs, reward, terminated):
        """One transition in the hil-serl demo-buffer schema."""
        return dict(
            observations=obs, actions=np.asarray(action, np.float32),
            next_observations=next_obs, rewards=float(reward),
            masks=1.0 - float(terminated), dones=bool(terminated))

    def _scripted_episode(self, goal, noise, rng):
        """Proportional controller straight to the goal; (transitions, reached)."""
        obs, _ = self.reset()
        transitions, reached = [], False
        while True:
            pos = obs["state"][0]
            d = np.asarray(goal, np.float32) - pos
            n = np.linalg.norm(d)
            action = d / n if n > 1e-6 else np.zeros(2, np.float32)
            action = np.clip(action + rng.normal(0, noise, 2), -1, 1).astype(np.float32)
            next_obs, reward, terminated, truncated, _ = self.step(action)
            transitions.append(self._demo_transition(obs, action, next_obs, reward, terminated))
            obs = next_obs
            if terminated:
                reached = True
                break
            if truncated:
                break
        return transitions, reached

    def _keyboard_episode(self):
        """Teleop one episode; the human's action (info['intervene_action']) is
        recorded as the demo action. Requires render_mode='human' + pygame."""
        obs, _ = self.reset()
        transitions, reached = [], False
        while True:
            next_obs, reward, terminated, truncated, info = self.step(np.zeros(2, np.float32))
            action = info.get("intervene_action", np.zeros(2, np.float32))
            transitions.append(self._demo_transition(obs, action, next_obs, reward, terminated))
            obs = next_obs
            if terminated:
                reached = True
                break
            if truncated:
                break
        return transitions, reached

    def collect_demos(self, n_demos: int, *, mode: str = "scripted", goal=None,
                      noise: float = 0.1, rng=None, verbose: bool = True) -> list[dict]:
        """Collect ``n_demos`` SUCCESSFUL demonstrations as a list of transition
        dicts (hil-serl demo format). Only reached-goal episodes are kept.

        mode='scripted' drives to the goal headlessly (reproducible); 'keyboard'
        teleoperates with arrow/WASD keys (needs render_mode='human' + pygame).
        Draw partial coverage by constructing the env with a restricted
        ``init_regions`` before calling this.
        """
        goal = np.asarray(goal if goal is not None else self.cfg.goal_center, np.float32)
        rng = rng if rng is not None else np.random.default_rng(0)
        demos, kept, attempts = [], 0, 0
        while kept < n_demos:
            attempts += 1
            if mode == "keyboard":
                if verbose:
                    print(f"[demo {kept + 1}/{n_demos}] drive the circle to the green goal...")
                transitions, reached = self._keyboard_episode()
            else:
                transitions, reached = self._scripted_episode(goal, noise, rng)
            if reached:
                demos.extend(transitions)
                kept += 1
            elif attempts > n_demos * 20:
                if verbose:
                    print("Too many failed attempts; check goal reachability from init_regions.")
                break
        if verbose:
            print(f"collected {kept} demos ({len(demos)} transitions)")
        return demos

    # ------------------------------------------------- rendering + keyboard (pygame)
    def _ensure_pygame(self):
        import pygame  # lazy: only needed for human render / keyboard
        if self._screen is None:
            pygame.init()
            self._px = 600  # window size in pixels
            self._screen = pygame.display.set_mode((self._px, self._px))
            pygame.display.set_caption("Reach2D — arrows/WASD to intervene")
            self._clock = pygame.time.Clock()
        return pygame

    def _to_px(self, xy):
        b = self.cfg.bounds
        u = (np.asarray(xy) + b) / (2 * b)          # -> [0,1]
        return int(u[0] * self._px), int((1 - u[1]) * self._px)  # flip y for screen

    def render(self):
        if self.render_mode != "human":
            return None
        pygame = self._ensure_pygame()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None
        s = self._screen
        s.fill((245, 245, 245))
        # obstacles
        for (xlo, xhi, ylo, yhi) in self.cfg.obstacles:
            x0, y0 = self._to_px((xlo, yhi))
            x1, y1 = self._to_px((xhi, ylo))
            pygame.draw.rect(s, (90, 90, 90), pygame.Rect(x0, y0, x1 - x0, y1 - y0))
        # goal
        gc = self._to_px(self.cfg.goal_center)
        pygame.draw.circle(s, (60, 180, 75),
                           gc, int(self.cfg.goal_radius / (2 * self.cfg.bounds) * self._px))
        # robot
        rc = self._to_px(self._pos)
        pygame.draw.circle(s, (30, 90, 220),
                           rc, max(4, int(self.cfg.robot_radius / (2 * self.cfg.bounds) * self._px)))
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])
        return None

    def _poll_intervention(self) -> np.ndarray | None:
        """Read the keyboard in human mode; return a normalized [-1,1] action when
        any movement key is held, else None. Arrow keys or WASD.

        This is the HIL hook: when the human drives, the actor stores the human's
        action and routes the transition to the demo buffer.
        """
        if self.render_mode != "human" or self._screen is None:
            return None
        import pygame
        keys = pygame.key.get_pressed()
        dx = (keys[pygame.K_RIGHT] or keys[pygame.K_d]) - (keys[pygame.K_LEFT] or keys[pygame.K_a])
        dy = (keys[pygame.K_UP] or keys[pygame.K_w]) - (keys[pygame.K_DOWN] or keys[pygame.K_s])
        if dx == 0 and dy == 0:
            return None
        v = np.array([dx, dy], np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else None   # unit-magnitude teleop action

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None


def save_demos(transitions: list[dict], path: str) -> None:
    """Pickle a list of demo transitions for use as a training --demo_path."""
    import pickle
    with open(path, "wb") as f:
        pickle.dump(transitions, f)
    print(f"saved {len(transitions)} transitions -> {path}")


if __name__ == "__main__":
    # CLI: collect demonstrations from a (partial) start region and save them.
    # Run from sim/PTRSim/ (matching the rest of PTRSim's runs/*.py scripts):
    #   .venv/bin/python envs/reach2d_env.py --n_demos 30 \
    #       --init_region -1 -0.3 -1 -0.3 --out demos_2d.pkl
    #   .venv/bin/python envs/reach2d_env.py --mode keyboard --n_demos 10 --out demos_2d.pkl
    import argparse

    ap = argparse.ArgumentParser(description="Collect Reach2D demonstrations.")
    ap.add_argument("--out", default="demos_2d.pkl")
    ap.add_argument("--n_demos", type=int, default=20)
    ap.add_argument("--mode", choices=["scripted", "keyboard"], default="scripted")
    ap.add_argument("--init_region", type=float, nargs=4, default=[-1.0, -0.3, -1.0, -0.3],
                    metavar=("XLO", "XHI", "YLO", "YHI"),
                    help="Partial start region the demos are drawn from.")
    ap.add_argument("--goal", type=float, nargs=2, default=[0.8, 0.8])
    ap.add_argument("--goal_radius", type=float, default=0.15)
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = Reach2DConfig(
        init_regions=[tuple(a.init_region)], goal_center=tuple(a.goal),
        goal_radius=a.goal_radius, max_steps=a.max_steps)
    env = Reach2DEnv(cfg, render_mode="human" if a.mode == "keyboard" else None)
    env.reset(seed=a.seed)
    demos = env.collect_demos(a.n_demos, mode=a.mode, noise=a.noise,
                              rng=np.random.default_rng(a.seed))
    save_demos(demos, a.out)
    env.close()
