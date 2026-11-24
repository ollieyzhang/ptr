#!/usr/bin/env python3
"""Loopback test of the token path (no robot): the PRODUCTION learner and actor of training/mmt_online_rl.py as two processes on localhost (agentlace), with token observations
(use_vision=True, pool=attention) and a stub env that emits verifiable token windows.

What runs: ``--learner`` (real PlaceMiddleCamEnv(fake_env=True) for the spaces, TokenReplayBuffer, SAC updates, snapshots, weight broadcast) and ``--actor`` (the same task and agent; ``make_env`` is
replaced by a stub env that never touches a robot). The stub's episodes are deterministic: every transition carries a code (episode, tick) in ``state[0, 0]`` and its token ticks are a function of (episode, tick),
so after the run every stored transition can be checked bit for bit: windows, next windows, masks, dones, rewards. Episodes alternate between ending by termination and by truncation (no ``dones``), and
every third episode has an expert-intervention segment (routed to the demo buffer, sparse in time).

Checks: both processes exit cleanly; the learner's snapshot holds every transition the actor sent (or the drops are reported); each stored window is exact; the demo buffer holds exactly the intervention steps;
the learner trained (agent checkpoint step) and the actor received weight updates; the frame store is about one tick per transition; and crash-resume: a restarted learner restores the same buffers.
Usage (repo root): uv run python src/ptr/tests/test_token_loopback.py [--steps 400] [--step-dt 0.02] [--pool attention|fixed_map]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle as pkl
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

GRID_A, GRID_B, TOKEN_DIM, STACK = 196, 252, 256, 5
INTERVENE_ACTION = 0.25


# ---------------------------------------------------------------------------------- the deterministic episode generator (shared by the stub env and the checker)
def ep_len(ep: int) -> int:
    return 24 + (ep % 4)


def terminated_at_end(ep: int) -> bool:
    return ep % 2 == 0


def intervening(ep: int, t: int) -> bool:
    return ep % 3 == 1 and 6 <= t < 11


def tick_tokens(ep: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(ep * 100003 + t)
    return r.normal(size=(GRID_A, TOKEN_DIM)).astype(np.float16), r.normal(size=(GRID_B, TOKEN_DIM)).astype(np.float16)


def window(ep: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    """The last STACK ticks ending at t, the first tick repeated before the episode start (like the env)."""
    idx = [max(0, t - STACK + 1 + j) for j in range(STACK)]
    return np.stack([tick_tokens(ep, i)[0] for i in idx]), np.stack([tick_tokens(ep, i)[1] for i in idx])


def code(ep: int, t: int) -> int:
    return ep * 1000 + t


def expected_schedule(n_steps: int) -> dict:
    """What the actor sends in n_steps steps. The actor ships a batch only at episode ends (client.update() on done) and does not flush before 'actor-done', so a final unfinished episode never
    reaches the learner: ``complete`` = the (episode, tick) pairs of the finished episodes, ``partial`` = the unfinished last episode."""
    complete, partial, sent, ep = [], [], 0, 0
    while sent < n_steps:
        cur = []
        for t in range(ep_len(ep)):
            if sent >= n_steps:
                break
            sent += 1
            cur.append((ep, t))
        (complete if len(cur) == ep_len(ep) else partial).extend(cur)
        ep += 1
    demo = sum(intervening(e, t) for e, t in complete)
    return dict(sent=sent, complete=complete, partial=partial, demo=demo)


# ---------------------------------------------------------------------------------- child processes (learner / actor)
def run_child(role: str, a) -> None:
    import dataclasses
    import importlib
    cfg = importlib.import_module("src.ptr.config.place_middle_cam_config")
    cfg._find_zebase_root = lambda: None                                           # no mmt_zebase checkout lookup (the gains tag does not exist yet)
    cfg.POLICY_INPUT_DEFAULT = dataclasses.replace(cfg.POLICY_INPUT_DEFAULT, use_vision=True, pool=a.pool)
    from absl import app
    from src.ptr.training import mmt_online_rl as rl

    common = ["x", "--task", "place_middle_cam", "--debug", "--seed", str(a.seed), "--port_number", str(a.port), "--broadcast_port", str(a.port + 1),
              "--random_steps", "60", "--critic_ensemble_size", "2", "--critic_subsample_size", "0", "--cta_ratio", "2", "--batch_size", "32",
              "--training_starts", str(a.training_starts), "--steps_per_update", "5", "--replay_buffer_capacity", str(a.capacity)]
    if role == "learner":
        sys.argv = common + ["--learner", "--checkpoint_path", a.ckpt]
    else:
        import gymnasium as gym
        real_make_env = rl.make_env

        class StubTokenEnv(gym.Env):
            def __init__(self, real):
                self.observation_space, self.action_space = real.observation_space, real.action_space
                self.ep, self.t = -1, 0

            def current_ee_pose(self):                                  # the training loop logs the initial pose of every episode
                return np.zeros(6)

            def _obs(self):
                s = self.observation_space["state"].sample() * 0.0
                s[0, 0] = code(self.ep, self.t)
                wa, wb = window(self.ep, self.t)
                return {"state": s.astype(np.float32), "vision_A": wa, "vision_B": wb}

            def reset(self, *, seed=None, options=None):
                self.ep, self.t = self.ep + 1, 0
                return self._obs(), {}

            def step(self, action):
                time.sleep(a.step_dt)
                info = {}
                if intervening(self.ep, self.t):
                    info["intervene_action"] = np.full(self.action_space.shape, INTERVENE_ACTION, np.float32)
                self.t += 1
                done = self.t >= ep_len(self.ep)
                terminated = done and terminated_at_end(self.ep)
                return self._obs(), float(terminated), terminated, done and not terminated, info

        def make_env(task_cls, **kw):
            return StubTokenEnv(real_make_env(task_cls, **{**kw, "fake_env": True}))      # the real fake env only supplies the spaces; the actor never touches a robot

        rl.make_env = make_env
        from agentlace.trainer import TrainerClient
        counter = Path(a.ckpt) / "actor_net_updates.json"
        orig = TrainerClient.recv_network_callback

        def counting(self, fn):
            n = {"n": 0}

            def wrapped(params):
                n["n"] += 1
                counter.write_text(json.dumps(n))
                return fn(params)
            return orig(self, wrapped)

        TrainerClient.recv_network_callback = counting
        sys.argv = common + ["--actor", "--ip", "localhost", "--robot", "tzkmc0003", "--checkpoint_path", a.ckpt, "--actor_max_steps", str(a.steps)]
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        app.run(rl.main)
    except SystemExit as e:
        if e.code not in (0, None):
            raise


# ---------------------------------------------------------------------------------- checker
def check_buffer(path: Path, name: str, expect_rows: int | None, only_intervention: bool) -> dict:
    """Load a learner snapshot into a TokenReplayBuffer and verify every row against the generator."""
    import gymnasium as gym
    from src.ptr.training.token_replay_buffer import TokenReplayBuffer
    snap = pkl.load(open(path, "rb"))
    assert snap.get("kind") == "token", f"{name}: not a token snapshot"
    n = snap["size"]
    sp = gym.spaces.Dict({"state": gym.spaces.Box(-np.inf, np.inf, snap["obs"]["state"].shape[1:], np.float32),
                          "vision_A": gym.spaces.Box(-np.inf, np.inf, (STACK, GRID_A, TOKEN_DIM), np.float16),
                          "vision_B": gym.spaces.Box(-np.inf, np.inf, (STACK, GRID_B, TOKEN_DIM), np.float16)})
    ac = gym.spaces.Box(-1, 1, snap["actions"].shape[1:], np.float32)
    buf = TokenReplayBuffer(sp, ac, capacity=snap["capacity"], token_keys=("vision_A", "vision_B"))
    buf.load_snapshot(snap)
    assert n == len(buf)
    seen, bad = set(), []
    for lo in range(0, n, 64):
        b = buf.sample(min(64, n - lo), indx=np.arange(lo, min(n, lo + 64)))
        for i in range(len(b["rewards"])):
            c = int(round(float(b["observations"]["state"][i, 0, 0])))
            ep, t = divmod(c, 1000)
            oa, ob = window(ep, t)
            na, nb = window(ep, t + 1)
            last = t + 1 == ep_len(ep)
            ok = (np.array_equal(b["observations"]["vision_A"][i], oa) and np.array_equal(b["observations"]["vision_B"][i], ob)
                  and np.array_equal(b["next_observations"]["vision_A"][i], na) and np.array_equal(b["next_observations"]["vision_B"][i], nb)
                  and int(round(float(b["next_observations"]["state"][i, 0, 0]))) == c + 1
                  and bool(b["dones"][i]) == (last and terminated_at_end(ep)) and float(b["masks"][i]) == (0.0 if (last and terminated_at_end(ep)) else 1.0)
                  and float(b["rewards"][i]) == float(last and terminated_at_end(ep)))
            if only_intervention:
                ok = ok and intervening(ep, t) and np.allclose(b["actions"][i], INTERVENE_ACTION)
            elif intervening(ep, t):
                ok = ok and np.allclose(b["actions"][i], INTERVENE_ACTION)                  # the actor stores the expert action in the online buffer too
            else:
                ok = ok and bool(np.isfinite(b["actions"][i]).all()) and float(np.abs(b["actions"][i]).max()) <= 1.0 + 1e-6
            if not ok or (ep, t) in seen:
                bad.append((ep, t))
            seen.add((ep, t))
    return dict(rows=n, bad=bad, frames=buf.frames_stored(), valid=buf.n_valid(), seen=seen)


def wait_for(path: Path, pattern: str, timeout: float, procs=()) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if path.exists() and re.search(pattern, path.read_text(errors="ignore")):
            return True
        if any(p.poll() is not None for p in procs):
            return path.exists() and bool(re.search(pattern, path.read_text(errors="ignore")))
        time.sleep(1.0)
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["parent", "learner", "actor"], default="parent")
    ap.add_argument("--steps", type=int, default=500, help="actor steps (transitions sent)")
    ap.add_argument("--step-dt", type=float, default=0.1, help="stub env step time in s (the real robot: 0.2); must be slow enough that the learner has compiled and trained before the actor finishes")
    ap.add_argument("--pool", default="attention", choices=["attention", "fixed_map"])
    ap.add_argument("--port", type=int, default=5688)
    ap.add_argument("--capacity", type=int, default=2000)
    ap.add_argument("--training-starts", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--work-dir", default=None, help="where the run is written (default: a new folder in the system temp dir)")
    ap.add_argument("--timeout", type=float, default=900)
    a = ap.parse_args(argv)
    if a.role != "parent":
        run_child(a.role, a)
        return 0

    import tempfile
    work = Path(a.work_dir or tempfile.mkdtemp(prefix="token_loopback_"))
    (work / "learner").mkdir(parents=True, exist_ok=True)
    (work / "actor").mkdir(parents=True, exist_ok=True)
    print(f"work dir: {work}")
    results = []

    def check(ok, msg):
        results.append(bool(ok))
        print(("  [PASS] " if ok else "  [FAIL] ") + msg, flush=True)

    base = [sys.executable, str(Path(__file__).resolve()), "--steps", str(a.steps), "--step-dt", str(a.step_dt), "--pool", a.pool, "--port", str(a.port),
            "--capacity", str(a.capacity), "--training-starts", str(a.training_starts), "--seed", str(a.seed)]
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONPATH": str(_REPO_ROOT)}
    lrn_log, act_log = work / "learner.log", work / "actor.log"
    lrn = subprocess.Popen(base + ["--role", "learner", "--ckpt", str(work / "learner")], stdout=open(lrn_log, "w"), stderr=subprocess.STDOUT, env=env, cwd=_REPO_ROOT)
    print("learner started; waiting for it to build the agent ...", flush=True)
    if not wait_for(lrn_log, r"starting learner loop", 300, [lrn]):
        print(lrn_log.read_text(errors="ignore")[-3000:])
        lrn.kill()
        return 1
    t0 = time.time()
    # the real actor runs on the robot PC's CPU (jax-cpu); on this one machine the two JAX processes would also fight over the GPU memory (CUDA out of memory in the learner)
    act = subprocess.Popen(base + ["--role", "actor", "--ckpt", str(work / "actor")], stdout=open(act_log, "w"), stderr=subprocess.STDOUT, env={**env, "JAX_PLATFORMS": "cpu"}, cwd=_REPO_ROOT)
    print(f"actor started ({a.steps} steps, step dt {a.step_dt}s) ...", flush=True)
    t_end = time.time() + a.timeout
    while time.time() < t_end and (act.poll() is None or lrn.poll() is None):
        if lrn.poll() not in (None, 0):                                          # the learner died: stop waiting for the actor
            act.kill()
            break
        time.sleep(2)
    else:
        if act.poll() is None or lrn.poll() is None:
            act.kill(), lrn.kill()
            check(False, "timeout: a process did not finish")
    for proc in (act, lrn):
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    print(f"run took {time.time() - t0:.0f} s", flush=True)
    check(act.returncode == 0, f"actor exited cleanly (code {act.returncode})")
    check(lrn.returncode == 0, f"learner exited cleanly (code {lrn.returncode})")
    if act.returncode != 0 or lrn.returncode != 0:
        print("--- actor log tail ---\n" + act_log.read_text(errors="ignore")[-2500:] + "\n--- learner log tail ---\n" + lrn_log.read_text(errors="ignore")[-2500:])

    exp = expected_schedule(a.steps)
    rb, db = work / "learner" / "replay_buffer.pkl", work / "learner" / "demo_buffer.pkl"
    check(rb.exists() and db.exists(), "learner wrote both buffer snapshots")
    if rb.exists() and db.exists():
        online = check_buffer(rb, "online", None, False)
        demo = check_buffer(db, "demo", None, True)
        check(not online["bad"], f"online buffer: all {online['rows']} stored transitions have exact windows, flags, rewards ({len(online['bad'])} bad)")
        check(not demo["bad"], f"demo buffer: all {demo['rows']} stored transitions are expert steps with exact windows ({len(demo['bad'])} bad)")
        print(f"  actor ran {exp['sent']} steps: {len(exp['complete'])} in finished episodes, {len(exp['partial'])} in the unfinished last episode; learner holds {online['rows']} online / {demo['rows']} demo", flush=True)
        lost = [e for e in exp["complete"] if e not in online["seen"]]
        check(not lost, f"every transition of every finished episode reached the learner ({len(lost)} lost)")
        check(not (online["seen"] - set(exp["complete"]) - set(exp["partial"])), "nothing unexpected in the online buffer")
        print(f"  (the unfinished last episode is shipped only at its end: {len(exp['partial'])} transitions not delivered, existing behaviour of actor())", flush=True)
        check(demo["seen"] == {e for e in exp["complete"] if intervening(*e)}, f"the demo buffer holds exactly the {exp['demo']} expert steps of the finished episodes")
        check(online["frames"] <= 1.1 * online["rows"] + 10 and online["valid"] == online["rows"],
              f"one tick per transition: {online['frames']} frames for {online['rows']} transitions, {online['valid']} valid")
    ck = [p.name for p in (work / "learner").glob("checkpoint_*")]
    step = max([int(re.sub(r"\D", "", n) or 0) for n in ck] or [0])
    check(step > 0, f"the learner trained (latest agent checkpoint step {step})")
    csvs = sorted((work / "learner").glob("onlinerl_learner_*.csv"))
    if csvs:
        rows = [l.split(",") for l in csvs[-1].read_text().splitlines()[1:] if l.strip()]
        if len(rows) > 2:
            dt = float(rows[-1][1]) - float(rows[0][1])
            print(f"  learner: {int(rows[-1][0]) - int(rows[0][0])} steps in {dt:.0f} s = {(int(rows[-1][0]) - int(rows[0][0])) / max(dt, 1e-9):.1f} steps/s (cta_ratio 2, batch 32)", flush=True)
    nupd = json.loads((work / "actor" / "actor_net_updates.json").read_text())["n"] if (work / "actor" / "actor_net_updates.json").exists() else 0
    check(nupd >= 2, f"the actor received {nupd} weight broadcasts")

    # crash-resume: a restarted learner must restore the same buffers
    if rb.exists() and db.exists():
        resume_log = work / "resume.log"
        res = subprocess.Popen(base + ["--role", "learner", "--ckpt", str(work / "learner"), "--training-starts", "100000"], stdout=open(resume_log, "w"), stderr=subprocess.STDOUT, env=env, cwd=_REPO_ROOT)
        got = wait_for(resume_log, r"demo buffer: \d+", 300, [res])
        res.terminate()
        try:
            res.wait(timeout=30)
        except subprocess.TimeoutExpired:
            res.kill()
        txt = resume_log.read_text(errors="ignore")
        m = re.search(r"restored online buffer: (\d+)", txt)
        d = re.search(r"demo buffer: (\d+)", txt)
        check(got and m and d and int(m.group(1)) == online["rows"] and int(d.group(1)) == demo["rows"],
              f"crash-resume: a restarted learner restored {m.group(1) if m else '?'} online / {d.group(1) if d else '?'} demo transitions (saved {online['rows']} / {demo['rows']})")
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


def test_token_loopback():
    """pytest entry: the whole loopback run (about 2-3 minutes, GPU)."""
    assert main([]) == 0


if __name__ == "__main__":
    sys.exit(main())
