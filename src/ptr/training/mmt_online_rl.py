#!/usr/bin/env python3
"""
MMT_Zebase online-RL training entry point (hil-serl RLPD, state-only).

This is the project's analogue of hil-serl ``examples/train_rlpd.py``, wired to
our own ``MmtOnlineRlEnv`` + a state-only SAC agent + agentlace. Run it as either
the **learner** (GPU/CPU box, no robot) or the **actor** (robot PC):

Outputs (automatic, under src/ptr/training/outputs/, --no_save to disable the
CSV/meta.json part): --checkpoint_path defaults to a STABLE, task-scoped dir here
(reused every run of the same --task, so learner()'s crash-resume -- agent +
replay/demo buffer snapshots, per episode -- just works without passing the flag;
pass --checkpoint_path explicitly for a genuinely separate experiment). Separately,
actor() and learner() each save their own timestamped per-run CSV + meta.json
(env-side diagnostics on the actor; buffer/update metrics on the learner -- see
each function's docstring), mirroring tests/4test_onlinerl_loop.py's log format.

Actor/learner stopping: --actor_max_steps bounds the actor's real env-interaction
budget (what you'd actually tune for an experiment's length -- ~5 Hz, so e.g.
100_000 steps is ~5.5 hours). On reaching it, the actor sends the learner an
"actor-done" signal (_trainer_config()'s extra request type) and the learner stops
shortly after, doing one final save. --max_steps is the learner's OWN, much larger
gradient-step count, kept only as an absolute fallback cap in case that signal is
ever missed -- do NOT use it to bound experiment length; a learner step (one SAC
update, resampled from whatever's in the buffer) and an actor step (one real
control-loop tick) run at very different rates (~30-70/s vs ~5/s), so the two were
never comparable even though they used to share one flag.

    # learner (binds agentlace ports 5588/5589; builds env with fake_env=True, so it
    # never connects to a robot -- no --robot/--zzk_api_client_path needed):
    uv run python src/ptr/training/mmt_online_rl.py --learner \
        --demo_path demos.pkl --checkpoint_path ckpt/

    # actor (real robot; connects to the learner's IP). --robot selects a
    # configs/mmt/robots.yaml profile (hostname/port/zzk_api_client_path/arm) --
    # same mechanism as tests/4test_onlinerl_loop.py's --robot loopback/tzkm0004.
    # NOTE: robots.yaml's default_robot is the REAL robot -- always pass --robot
    # explicitly (loopback for sim, or the real robot's name).
    uv run python src/ptr/training/mmt_online_rl.py --actor --ip <learner_ip> \
        --robot tzkm0004

Single-box deployment (learner + actor on the SAME robot PC)
------------------------------------------------------------
Run them as TWO processes on --ip localhost (separate GILs, so the learner's
compute can't stall the 5 Hz control loop). This is the current setup: JAX is
CPU-only here (the GPU/driver doesn't match hil-serl's pinned jaxlib-CUDA yet),
which is fine for state-only — the CPU learner does ~30-70 updates/s, well above
the 5 Hz actor.

    # terminal A — learner (CPU)
    uv run python src/ptr/training/mmt_online_rl.py --learner --checkpoint_path ckpt/
    # terminal B — actor (CPU) -- --robot loopback for the mmt_zebase loopback sim,
    # or --robot tzkm0004 (etc.) for a real robot profile in configs/mmt/robots.yaml
    uv run python src/ptr/training/mmt_online_rl.py --actor --ip localhost --robot loopback

CPU core pinning with `taskset` (do this if the control loop jitters)
---------------------------------------------------------------------
Both processes' XLA CPU backends try to grab ALL cores, so the learner can starve
the actor's timing. Pin them to disjoint core sets so the control loop always has
dedicated CPUs (adjust the ranges to your core count, e.g. a 16-core box):

    taskset -c 0-1  uv run python src/ptr/training/mmt_online_rl.py --actor   --ip localhost --robot loopback  # actor: 2 cores (tiny inference)
    taskset -c 2-15 uv run python src/ptr/training/mmt_online_rl.py --learner --checkpoint_path ckpt/  # learner: the rest

Check core count with `nproc`. Skip pinning for a first run; only add it if you
observe 5 Hz control-loop jitter. When the GPU/jaxlib is fixed, move the learner
to GPU instead (then pinning is unnecessary).

Single-process deployment (ONE process, no agentlace)
------------------------------------------------------
``--single_process`` runs env + agent + learner updates inline in one loop, the
same wiring validated in ``tests/test_onlinerl_loop.py``'s ``run_loopback``, plus
wandb logging. Crash-resume checkpointing (what ``--learner``/``--actor`` already
have) is NOT yet wired for this mode -- pending it being tested standalone -- so a
crash currently loses the whole run's buffers, not just the in-progress episode.
Simpler than the two-process split (no agentlace server/client, no weight
broadcast — the agent is updated in place) at
the cost of actor and learner compute sharing one GIL; fine as long as SAC
updates stay comfortably faster than the 5 Hz control loop needs (state-only
CPU updates do — see above). Prefer the two-process split once/if a GPU learner
or an image-based agent makes learner compute heavy enough to jitter the
control loop.

    uv run python src/ptr/training/mmt_online_rl.py --single_process \
        --task reach --checkpoint_path ckpt/ --robot loopback

Design (mirrors train_rlpd.py, simplified for our setup):
  * State-only observation (no images) -> plain ReplayBufferDataStore + a plain
    SACAgent over a flat state vector (see make_sac_state_agent). This is the
    configuration validated in tests/test_onlinerl_training.py.
  * Fixed gripper -> action is a 6-D normalized delta_pose, no grasp_penalty.
    (For a learned gripper, switch to the hybrid agent + include_grasp_penalty;
    left as a follow-up.)
  * RLPD 50/50 sampling (online replay + demo/intervention buffer), cta_ratio
    critic updates + 1 full update per learner step, periodic weight broadcast.

This module SUPERSEDES the old ``OnlineRLTrainer`` robot-I/O class, whose role is
now filled by ``src/ptr/envs/mmt_online_rl_env.py``.
"""
import csv
import glob
import json
import os
import pickle as pkl
import signal
import sys
import time
from collections import deque
from datetime import datetime
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

# Make ``src.ptr...`` importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agentlace.data.data_store import QueuedDataStore
from agentlace.trainer import TrainerClient, TrainerConfig, TrainerServer
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.data.data_store import ReplayBufferDataStore
from serl_launcher.utils.train_utils import concat_batches

from src.ptr.config.robot_config import resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import MmtOnlineRlEnv
from src.ptr.training.transition_routing import classify_transition

FLAGS = flags.FLAGS
flags.DEFINE_boolean("learner", False, "Run as the learner (GPU box, no robot).")
flags.DEFINE_boolean("actor", False, "Run as the actor (robot PC).")
flags.DEFINE_boolean(
    "single_process", False,
    "Run env + agent + learner updates in ONE process, no agentlace (mirrors "
    "tests/test_onlinerl_loop.py's run_loopback, validated there against the real "
    "MmtOnlineRlEnv). Use for a single-machine deployment; --learner/--actor is for "
    "the two-box (robot PC + GPU box) split instead.")
flags.DEFINE_string("ip", "yan-pc.local", "IP address of the learner (actor uses this).")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_multi_string("demo_path", None, "Pickled demo transitions for the demo buffer.")
flags.DEFINE_string("checkpoint_path", None, "Directory to save/restore agent checkpoints.")
flags.DEFINE_boolean("debug", False, "Disable wandb logging.")
# robot (actor/single_process only; --learner never connects, see main()). Resolved via
# resolve_robot_params -- same CLI > env > configs/mmt/robots.yaml profile > built-in
# precedence as tests/4test_onlinerl_loop.py. NOTE: robots.yaml's default_robot is the
# REAL robot "tzkm0004" -- if --robot is left unset, this resolves to the real robot,
# not loopback; pass --robot loopback explicitly for loopback/sim runs.
flags.DEFINE_string("robot", None, "Robot profile name in configs/mmt/robots.yaml "
                                    "(default: file's default_robot).")
flags.DEFINE_string("config", None, "Path to a robots YAML (default: configs/mmt/robots.yaml).")
flags.DEFINE_string("zzk_api_client_path", None,
                    "Override: dir with zzk_api_client.py + .so (actor).")
flags.DEFINE_string("robot_hostname", None, "Override robot host/IP (actor).")
flags.DEFINE_integer("robot_port", None, "Override ZZK API port (actor).")
flags.DEFINE_enum("arm", None, ["left", "right"], "Override which arm.")
flags.DEFINE_boolean("enable_compliance", True, "Use the compliant controller (actor).")
# task selection: loads src/ptr/config/<task>_config.py (env_config + make_reward + hyperparams)
flags.DEFINE_string("task", "pick", "Task name -> src/ptr/config/<task>_config.py.")
# RL hyperparameters (hil-serl DefaultTrainingConfig defaults)
flags.DEFINE_integer("batch_size", 256, "RLPD batch size (half online + half demo).")
flags.DEFINE_integer("cta_ratio", 2, "Critic updates per learner step.")
flags.DEFINE_float("discount", 0.97, "Discount factor.")
flags.DEFINE_integer("replay_buffer_capacity", 200_000, "Learner buffer capacity.")
flags.DEFINE_integer("random_steps", 0, "Actor random-action warmup steps.")
flags.DEFINE_integer("training_starts", 100, "Transitions before the learner trains.")
flags.DEFINE_float(
    "sim_intervene_prob", 0.0,
    "single_process debug knob: fraction of non-intervened steps to SIMULATE as "
    "interventions, exercising the demo buffer without a live teleoperator "
    "(0 = only route real teleop interventions to the demo buffer).")
flags.DEFINE_integer("steps_per_update", 50, "Learner steps between weight broadcasts.")
flags.DEFINE_integer(
    "actor_max_steps", 1_000_000,
    "Actor: real env-interaction step budget. On reaching this, the actor sends "
    "the learner an 'actor-done' signal and stops -- see actor()/learner(). "
    "Independent of --max_steps (a learner gradient-step is NOT the same thing as "
    "an actor env-step -- they run at very different rates, ~30-70/s vs ~5/s -- "
    "sharing one flag between them made the learner finish, and stop training, "
    "long before the actor had collected meaningful coverage).")
flags.DEFINE_integer(
    "max_steps", 1_000_000,
    "Learner: absolute gradient-step safety cap. In normal operation the learner "
    "stops on the actor's 'actor-done' signal (see --actor_max_steps) well before "
    "this; this is just a fallback if that signal is never received.")
flags.DEFINE_integer("log_period", 10, "Learner logging period.")
flags.DEFINE_integer("checkpoint_period", 0,
                     "DEPRECATED/optional: fixed-step checkpoint period. Crash-resume now "
                     "saves every episode (on env reset); leave 0 to rely on that.")
flags.DEFINE_integer("checkpoint_keep", 20, "Number of agent checkpoints to retain.")
flags.DEFINE_integer("critic_ensemble_size", 2, "Q-ensemble size (2 = clipped double-Q).")
flags.DEFINE_integer("critic_subsample_size", 0, "REDQ target subsample (0 = use all).")
flags.DEFINE_boolean(
    "no_save", False,
    "Disable the per-run CSV log + meta.json under src/ptr/training/outputs/ "
    "(saved by default). Does NOT affect --checkpoint_path crash-resume saving.")


def print_green(x):
    print("\033[92m {}\033[00m".format(x))


# ZzkApiStatus v5 active_command_source enum -- mirrors src/ptr/tests/_common.py::SOURCE_NAMES
# (not imported from there: training/ shouldn't depend on tests/).
_SOURCE_NAMES = {0: "unknown", 1: "policy", 2: "teleop"}

# ---------------------------------------------------------------------------
# Saved-run outputs (CSV/meta.json), separate from FLAGS.checkpoint_path (crash-
# resume): this is a fresh, timestamped file every time actor()/learner() starts,
# so you get one CSV per run even when checkpoint_path is being reused/resumed.
# ---------------------------------------------------------------------------
_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def _training_output_path(filename: str) -> Path:
    """Path for a saved-run file (CSV, meta.json), inside this training/ folder's
    outputs/ subfolder (created on demand) -- same convention as
    src/ptr/tests/outputs/ (see _common.py::output_path)."""
    _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return _OUTPUTS_DIR / filename


def _flatten_scalars(d, prefix=""):
    """Recursively pull only scalar (ndim==0) entries out of a (possibly nested)
    agent.update() metrics dict into a flat {"dotted.key": float} dict, so the CSV
    log doesn't need to hardcode critic/actor/temperature key names."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten_scalars(v, prefix=f"{key}."))
        else:
            arr = np.asarray(v)
            if arr.ndim == 0:
                out[key] = float(arr)
    return out


# ---------------------------------------------------------------------------
# Crash-resume persistence for the replay buffers.
#
# hil-serl checkpoints the agent (actor+critic+optimizer via flax), but NOT the
# replay buffers -- they live only in the learner's RAM. On a real robot the
# collected transitions are the expensive asset, so we snapshot both buffers to
# disk every episode (see learner()), alongside the agent checkpoint. A crash
# then costs at most the one in-progress episode.
#
# We save only the FILLED portion of the ring (rows [:size]) and restore it into
# a fresh, same-capacity buffer, preserving _insert_index/_size exactly.
# ---------------------------------------------------------------------------
def _copy_filled(node, size):
    """Recursively copy the first `size` rows of a (possibly nested) dataset_dict."""
    if isinstance(node, np.ndarray):
        return node[:size].copy()
    if isinstance(node, dict):
        return {k: _copy_filled(v, size) for k, v in node.items()}
    raise TypeError(f"unexpected dataset_dict node: {type(node)}")


def _write_filled(dst, src, size):
    """Recursively write `src` into the first `size` rows of dst (nested dataset_dict)."""
    if isinstance(dst, np.ndarray):
        dst[:size] = src
    elif isinstance(dst, dict):
        for k in dst:
            _write_filled(dst[k], src[k], size)
    else:
        raise TypeError(f"unexpected dataset_dict node: {type(dst)}")


def save_buffer(buffer, path):
    """Atomically snapshot a ReplayBufferDataStore's filled transitions to `path`.

    Copies the arrays under the buffer's lock (fast memcpy), then pickles/writes
    outside the lock so the learner's sampler is barely blocked. Temp-file +
    os.replace makes the on-disk file atomic (never a half-written snapshot)."""
    with buffer._lock:
        snap = {
            "size": buffer._size,
            "insert_index": buffer._insert_index,
            "capacity": buffer._capacity,
            "data": _copy_filled(buffer.dataset_dict, buffer._size),
        }
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pkl.dump(snap, f, protocol=pkl.HIGHEST_PROTOCOL)
    os.replace(tmp, path)   # atomic on POSIX


def restore_buffer(buffer, path):
    """Restore a snapshot written by save_buffer into `buffer`. Returns #transitions."""
    with open(path, "rb") as f:
        snap = pkl.load(f)
    if snap["size"] > buffer._capacity:
        raise ValueError(
            f"snapshot has {snap['size']} transitions > buffer capacity {buffer._capacity}")
    with buffer._lock:
        _write_filled(buffer.dataset_dict, snap["data"], snap["size"])
        buffer._size = snap["size"]
        buffer._insert_index = snap["insert_index"] % buffer._capacity
    return snap["size"]


def _buffer_paths(ckpt_path):
    """(online_buffer, demo_buffer) snapshot file paths inside the checkpoint dir."""
    return (os.path.join(ckpt_path, "replay_buffer.pkl"),
            os.path.join(ckpt_path, "demo_buffer.pkl"))


# ---------------------------------------------------------------------------
# State-only SAC agent (validated in tests/test_onlinerl_training.py).
# Mirrors SACAgent.create_pixels but with a trivial state encoder, no images.
# ---------------------------------------------------------------------------
def make_sac_state_agent(seed, sample_obs, sample_action, discount,
                         ensemble_size=2, subsample_size=0):
    import flax.linen as nn
    from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
    from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
    from serl_launcher.networks.mlp import MLP

    class StateEncoder(nn.Module):
        """Pull "state" from the obs dict and collapse the obs_horizon dim."""
        @nn.compact
        def __call__(self, observations, *args, **kwargs):
            s = observations["state"]
            if s.ndim == 2:      # (T, C) unbatched
                s = s.reshape(-1)
            elif s.ndim == 3:    # (B, T, C)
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
        image_keys=["state"],   # so SACAgent.update (sac.py:286) skips _unpack
    )


def make_env(env_config, fake_env: bool, reward_fn, state_fn, action_fn, intervene_fn=None,
             zzk_api_client_path=None, robot_hostname="localhost", robot_port=8888):
    """Build MmtOnlineRlEnv from a task's env_config + assemble_state + denormalize_action.
    Optional intervene_fn (task's normalize_action) surfaces server-side teleop as
    info["intervene_action"]. Learner uses fake_env=True (connection params unused)."""
    return MmtOnlineRlEnv(
        env_config, fake_env=fake_env, reward_fn=reward_fn,
        state_fn=state_fn, action_fn=action_fn, intervene_fn=intervene_fn,
        zzk_api_client_path=zzk_api_client_path,
        robot_hostname=robot_hostname, robot_port=robot_port,
        enable_compliance=FLAGS.enable_compliance,
    )


def sample_rlpd(replay, demo, batch_size):
    """RLPD batch: half online + half demo, concatenated (train_rlpd.py:288-334).
    Falls back to online-only if the demo buffer can't yet fill its half."""
    half = batch_size // 2
    if len(demo) >= half and len(replay) >= half:
        rb = next(replay.get_iterator(sample_args={"batch_size": half}))
        db = next(demo.get_iterator(sample_args={"batch_size": half}))
        return concat_batches(rb, db, axis=0)
    return next(replay.get_iterator(sample_args={"batch_size": batch_size}))


def _trainer_config():
    """Same ports as serl_launcher.utils.launcher.make_trainer_config (5588/5589),
    built locally (not from that vendored helper) so we can add "actor-done" to
    request_types -- the actor's signal that it hit --actor_max_steps, so the
    learner (running on its own, much faster, unrelated step count) knows to stop
    too instead of training forever after the actor's already done collecting."""
    return TrainerConfig(
        port_number=5588, broadcast_port=5589,
        request_types=["send-stats", "actor-done"],
    )


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    """Actor loop: act with the current policy, ship transitions, receive weights.

    Per-step CSV log (env-side diagnostics: reward, safety-latch/ZZK-arbitration
    state, intervention routing) under src/ptr/training/outputs/ -- same columns as
    tests/4test_onlinerl_loop.py's run_loopback, MINUS replay/demo buffer size and
    update count (those live in the separate learner() process -- see its own CSV
    log for that half). Saved by default; --no_save to skip. Fresh, timestamped
    file every time the actor (re)starts."""
    csv_file = writer = None
    if not FLAGS.no_save:
        run_id = f"{FLAGS.task}_{datetime.now():%Y%m%d_%H%M%S}"
        csv_path = _training_output_path(f"onlinerl_actor_{run_id}.csv")
        csv_file = open(csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["step", "wall_time", "reward", "r_step", "n_ep", "n_intvn",
                          "intvn_per_100", "route", "safety_latch", "safety_reason",
                          "cmd_source", "policy_interrupted", "terminated", "truncated"])
        csv_file.flush()
        meta_path = csv_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name, "mode": "actor",
                "task": FLAGS.task, "robot": FLAGS.robot, "seed": FLAGS.seed,
            }, f, indent=2)
        print_green(f"actor step log -> {csv_path}")
        print_green(f"metadata -> {meta_path}")

    client = TrainerClient(
        "actor_env", FLAGS.ip, _trainer_config(),
        data_stores={"actor_env": data_store, "actor_env_intvn": intvn_data_store},
        wait_for_server=True, timeout_ms=3000)

    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    obs, _ = env.reset()
    running_return, total_r, n_ep, n_intvn = 0.0, 0.0, 0, 0
    intvn_window = deque(maxlen=100)   # trailing up-to-100-step window -> intervention rate
    pbar = tqdm.tqdm(range(FLAGS.actor_max_steps), dynamic_ncols=True)
    for step in pbar:
        if step < FLAGS.random_steps:
            action = env.action_space.sample()
        else:
            sampling_rng, key = jax.random.split(sampling_rng)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=key, argmax=False)))

        next_obs, reward, terminated, truncated, info = env.step(action)
        # HIL: an intervention overrides the action AND routes the transition to
        # the demo buffer (train_rlpd.py:178-202).
        route = classify_transition(info)
        if route == "demo":
            action = info.pop("intervene_action")

        # Safety hold ("skip"): the env's safety latch is engaged and the expert is NOT
        # actively teleoperating, so the policy is stopped and the arm holds — that is not
        # a policy transition. The expert's teleop steps ("demo") ARE stored.
        if route != "skip":
            running_return += reward
            total_r += reward
            transition = dict(
                observations=obs, actions=np.asarray(action, np.float32),
                next_observations=next_obs, rewards=float(reward),
                masks=1.0 - float(terminated),   # bootstrap through truncation, not termination
                dones=bool(terminated))
            data_store.insert(transition)          # online replay
            if route == "demo":
                intvn_data_store.insert(transition)  # demo buffer: only on expert override
                n_intvn += 1
        intvn_window.append(1 if route == "demo" else 0)

        if writer is not None:
            status = getattr(env, "_status", None) or {}
            cmd_source = _SOURCE_NAMES.get(status.get("active_command_source"), "?")
            writer.writerow([step, f"{time.time():.3f}", f"{reward:.4f}",
                              f"{total_r/max(step+1,1):.4f}", n_ep, n_intvn,
                              sum(intvn_window), route, getattr(env, "_expert_control", None),
                              getattr(env, "_safety_reason", None) or "", cmd_source,
                              bool(status.get("policy_interrupted")),
                              bool(terminated), bool(truncated)])
            csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see bottom of file)

        obs = next_obs
        if terminated or truncated:
            n_ep += 1
            # Order matters for crash-resume: ship this episode's transitions FIRST,
            # then signal episode-end. The learner handles both on one thread in order,
            # so its per-episode snapshot includes the data we just shipped.
            client.update()                     # ship this episode's data
            client.request("send-stats", {"environment": info})  # -> learner save
            pbar.set_description(f"return: {running_return:.2f}")
            running_return = 0.0
            obs, _ = env.reset()

    # Reached --actor_max_steps: tell the learner to stop too (see _trainer_config's
    # "actor-done" -- otherwise the learner just keeps training on a frozen dataset
    # long after the actor has stopped collecting).
    print_green(f"actor reached --actor_max_steps={FLAGS.actor_max_steps}; "
                f"notifying learner to stop")
    client.request("actor-done", {})
    client.stop()   # stops the broadcast-listener thread (recv_network_callback spawns
                     # it non-daemon -- without this the process hangs forever, still
                     # silently applying weight broadcasts nobody uses, never exiting)
    if csv_file is not None:
        csv_file.close()


##############################################################################


def _resume_step(ckpt_path):
    """Learner/loop step to resume from: latest saved checkpoint's step + 1, else 0."""
    if ckpt_path and os.path.exists(ckpt_path) and checkpoints.latest_checkpoint(ckpt_path):
        return int(os.path.basename(checkpoints.latest_checkpoint(ckpt_path))[11:]) + 1
    return 0


def _make_online_buffers(env):
    """Construct the online/demo RLPD buffers and preload FLAGS.demo_path. No
    crash-resume restore -- see _build_online_buffers for that."""
    replay_buffer = ReplayBufferDataStore(
        env.observation_space, env.action_space, capacity=FLAGS.replay_buffer_capacity)
    demo_buffer = ReplayBufferDataStore(
        env.observation_space, env.action_space, capacity=FLAGS.replay_buffer_capacity)

    for path in (FLAGS.demo_path or []):
        with open(path, "rb") as f:
            for transition in pkl.load(f):
                demo_buffer.insert(transition)
    return replay_buffer, demo_buffer


def _build_online_buffers(env):
    """_make_online_buffers, then restore any crash-resume snapshot from
    FLAGS.checkpoint_path (supersedes the demo_path preload, since a saved
    demo-buffer snapshot already contains it -- see save_all in learner())."""
    replay_buffer, demo_buffer = _make_online_buffers(env)
    if FLAGS.checkpoint_path:
        rb_path, db_path = _buffer_paths(os.path.abspath(FLAGS.checkpoint_path))
        if os.path.exists(rb_path):
            print_green(f"restored online buffer: {restore_buffer(replay_buffer, rb_path)}")
        if os.path.exists(db_path):
            print_green(f"restored demo buffer: {restore_buffer(demo_buffer, db_path)}")
    print_green(f"demo buffer: {len(demo_buffer)}  |  online buffer: {len(replay_buffer)}")
    return replay_buffer, demo_buffer


def _build_wandb_logger(description):
    """make_wandb_logger, or None if --debug or wandb isn't set up."""
    if FLAGS.debug:
        return None
    try:
        from serl_launcher.utils.launcher import make_wandb_logger
        return make_wandb_logger(project="mmt-online-rl", description=description, debug=False)
    except Exception as e:   # wandb optional
        print_green(f"wandb disabled ({e})")
        return None


def learner(agent, replay_buffer, demo_buffer, wandb_logger=None):
    """Learner loop: fill -> RLPD updates -> periodic weight broadcast.

    Crash-resume: every time the actor finishes an episode (env reset) it pings us
    via the "send-stats" request; we then snapshot both replay buffers AND the agent
    checkpoint to FLAGS.checkpoint_path. So an unexpected process/robot stop loses at
    most the one in-progress episode. Saves run on THIS (main) thread -- the callback
    only bumps an episode counter -- so there is no cross-thread race on `agent`/buffers.

    Separately, a per-learner-step CSV log (buffer growth, update metrics, latest
    episode return/length) is saved under src/ptr/training/outputs/ -- --no_save to
    skip. Unlike checkpoint_path (kept STABLE across restarts so crash-resume can
    find it), this log gets a fresh, timestamped filename every time the learner
    (re)starts, even when resuming training from a previous checkpoint."""
    ckpt_path = os.path.abspath(FLAGS.checkpoint_path) if FLAGS.checkpoint_path else None
    rb_path, db_path = _buffer_paths(ckpt_path) if ckpt_path else (None, None)

    start_step = _resume_step(ckpt_path)
    step = start_step
    # Shared with the save path: newest agent + grad-step, the episode counter, and
    # the actor-done flag the request callback sets (dict writes are atomic under
    # the GIL -- safe to read from the main thread despite being set on the
    # server's callback thread).
    latest = {"agent": agent, "step": step, "episodes": 0, "actor_done": False}
    saved_episodes = 0
    last_episode = {"return": None, "length": None}   # from RecordEpisodeStatistics, via request_callback

    csv_file = writer = None
    if not FLAGS.no_save:
        run_id = f"{FLAGS.task}_{datetime.now():%Y%m%d_%H%M%S}"
        csv_path = _training_output_path(f"onlinerl_learner_{run_id}.csv")
        csv_file = open(csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["step", "wall_time", "replay_size", "demo_size", "n_ep",
                          "last_ep_return", "last_ep_length", "update_metrics_json"])
        csv_file.flush()
        meta_path = csv_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name, "mode": "learner",
                "task": FLAGS.task, "checkpoint_path": ckpt_path, "seed": FLAGS.seed,
                "discount": FLAGS.discount, "batch_size": FLAGS.batch_size,
                "cta_ratio": FLAGS.cta_ratio, "training_starts": FLAGS.training_starts,
                "resumed_from_step": start_step,
            }, f, indent=2)
        print_green(f"learner step log -> {csv_path}")
        print_green(f"metadata -> {meta_path}")

    def save_all():
        """Persist both buffers + the agent (params+optimizer) as one episode snapshot."""
        if not ckpt_path:
            return
        try:
            os.makedirs(ckpt_path, exist_ok=True)
            save_buffer(replay_buffer, rb_path)     # the irreplaceable data first
            save_buffer(demo_buffer, db_path)
            checkpoints.save_checkpoint(            # actor+critic+temperature+optimizer
                ckpt_path, latest["agent"].state, step=int(latest["step"]),
                keep=FLAGS.checkpoint_keep, overwrite=True)
        except Exception as e:   # a transient disk error must not kill training
            print_green(f"[warn] checkpoint save failed: {e}")

    def request_callback(req_type: str, payload: dict) -> dict:
        if req_type == "send-stats":
            latest["episodes"] += 1        # episode ended (env reset) -> due for a save
            episode = (payload.get("environment") or {}).get("episode")   # RecordEpisodeStatistics
            if episode:
                last_episode["return"], last_episode["length"] = episode.get("r"), episode.get("l")
            if wandb_logger is not None:
                wandb_logger.log(payload, step=latest["step"])
        elif req_type == "actor-done":
            latest["actor_done"] = True   # -> checked each iteration of both loops below
            print_green("received actor-done -- will stop once the current step finishes")
        else:
            raise AssertionError(f"Invalid request type: {req_type}")
        return {}

    server = TrainerServer(_trainer_config(), request_callback=request_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # Wait until enough online data has arrived (still snapshot warmup episodes).
    # actor_done also breaks this: if the actor finishes before training_starts is
    # ever reached (e.g. a short --actor_max_steps test run), don't wait forever.
    pbar = tqdm.tqdm(total=FLAGS.training_starts, initial=len(replay_buffer),
                     desc="filling replay buffer")
    while len(replay_buffer) < FLAGS.training_starts and not latest["actor_done"]:
        if latest["episodes"] > saved_episodes:
            save_all()
            saved_episodes = latest["episodes"]
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1)
    pbar.close()

    if latest["actor_done"] and len(replay_buffer) < FLAGS.training_starts:
        print_green(f"actor finished before training_starts was reached "
                    f"({len(replay_buffer)}/{FLAGS.training_starts}) -- skipping "
                    f"training, saving what was collected.")
        save_all()
        if csv_file is not None:
            csv_file.close()
        return

    server.publish_network(agent.state.params)   # initial network to the actor
    print_green("sent initial network to actor")

    crit_set = frozenset({"critic"})
    full_set = frozenset({"critic", "actor", "temperature"})
    for step in tqdm.tqdm(range(start_step, FLAGS.max_steps), dynamic_ncols=True, desc="learner"):
        if latest["actor_done"]:   # primary stop condition -- --max_steps is just a fallback cap
            break
        for _ in range(FLAGS.cta_ratio - 1):     # cta_ratio-1 critic-only updates
            agent, _ = agent.update(sample_rlpd(replay_buffer, demo_buffer, FLAGS.batch_size),
                                    networks_to_update=crit_set)
        agent, update_info = agent.update(       # 1 full update
            sample_rlpd(replay_buffer, demo_buffer, FLAGS.batch_size),
            networks_to_update=full_set)

        if step > 0 and step % FLAGS.steps_per_update == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if wandb_logger is not None and step % FLAGS.log_period == 0:
            wandb_logger.log(update_info, step=step)

        # Sampled at the same cadence as wandb -- a per-update-step CSV row at the
        # learner's ~30-70/s rate would be excessive disk I/O for a numeric-only log.
        if writer is not None and step % FLAGS.log_period == 0:
            writer.writerow([step, f"{time.time():.3f}", len(replay_buffer), len(demo_buffer),
                              latest["episodes"], last_episode["return"], last_episode["length"],
                              json.dumps(_flatten_scalars(update_info))])
            csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see bottom of file)

        # Publish the newest agent/step for the save path, then snapshot on each
        # episode boundary (the actor's "send-stats" bumped latest["episodes"]).
        latest["agent"], latest["step"] = agent, step
        if latest["episodes"] > saved_episodes:
            save_all()
            saved_episodes = latest["episodes"]

    # Loop exited -- either actor_done fired, or --max_steps (the fallback cap) was
    # hit. Either way, do one final save so nothing since the last episode boundary
    # is lost, then stop cleanly.
    save_all()
    print_green(f"learner stopping (actor_done={latest['actor_done']}, "
                f"step={latest['step']})")
    if csv_file is not None:
        csv_file.close()


##############################################################################


def train_single_process(agent, env, replay_buffer, demo_buffer, wandb_logger=None):
    """Env-step + SAC update in ONE loop, no agentlace client/server.

    Production analogue of tests/test_onlinerl_loop.py's run_loopback: same
    env<->agent<->RLPD-buffers wiring, validated there against the real
    MmtOnlineRlEnv (loopback + real robot). Because actor and learner are the same
    process here, there is no network to publish weights over -- `agent` is updated
    in place and the very next `sample_actions` call already sees the new params.

    No crash-resume yet: unlike learner(), this does not snapshot buffers/agent to
    FLAGS.checkpoint_path -- add it here once that path has been tested standalone.
    """
    crit_set = frozenset({"critic"})
    full_set = frozenset({"critic", "actor", "temperature"})
    sampling_rng = jax.random.PRNGKey(FLAGS.seed + 1)     # separate from agent-init rng
    irng = np.random.default_rng(FLAGS.seed + 7)          # simulated-intervention coin flips

    obs, _ = env.reset()
    running_return, n_upd = 0.0, 0
    pbar = tqdm.tqdm(range(FLAGS.max_steps), dynamic_ncols=True, desc="single_process")
    for step in pbar:
        if step < FLAGS.random_steps:
            action = env.action_space.sample()
        else:
            sampling_rng, key = jax.random.split(sampling_rng)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=key, argmax=False)))

        next_obs, reward, terminated, truncated, info = env.step(action)

        # Real interventions arrive as info["intervene_action"] (server-side teleop).
        # Optionally SIMULATE some to exercise the demo-buffer / RLPD-50/50 path when
        # no live teleoperator is available (off by default; see --sim_intervene_prob).
        route = classify_transition(info)
        if route == "demo":
            action = info.pop("intervene_action")
        elif route == "online" and FLAGS.sim_intervene_prob and irng.random() < FLAGS.sim_intervene_prob:
            action = env.action_space.sample()    # synthetic teleop stand-in
            route = "demo"

        if route != "skip":   # skip pure safety-holds -- not a policy transition
            running_return += reward
            transition = dict(
                observations=obs, actions=np.asarray(action, np.float32),
                next_observations=next_obs, rewards=float(reward),
                masks=1.0 - float(terminated), dones=bool(terminated))
            replay_buffer.insert(transition)
            if route == "demo":
                demo_buffer.insert(transition)
        obs = next_obs

        if len(replay_buffer) >= FLAGS.training_starts:   # RLPD: cta_ratio-1 critic + 1 full
            for _ in range(FLAGS.cta_ratio - 1):
                agent, _ = agent.update(sample_rlpd(replay_buffer, demo_buffer, FLAGS.batch_size),
                                        networks_to_update=crit_set)
            agent, update_info = agent.update(sample_rlpd(replay_buffer, demo_buffer, FLAGS.batch_size),
                                              networks_to_update=full_set)
            n_upd += 1
            if wandb_logger is not None and step % FLAGS.log_period == 0:
                wandb_logger.log(update_info, step=step)

        if terminated or truncated:
            if wandb_logger is not None and "episode" in info:
                wandb_logger.log({"environment": info}, step=step)
            pbar.set_description(f"return: {running_return:.2f} | updates: {n_upd}")
            running_return = 0.0
            obs, _ = env.reset()


##############################################################################


def main(_):
    modes = (FLAGS.actor, FLAGS.learner, FLAGS.single_process)
    assert sum(modes) == 1, "Set exactly one of --actor / --learner / --single_process."
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    # Load the task config module: src/ptr/config/<task>_config.py (no registry).
    import importlib
    task = importlib.import_module(f"src.ptr.config.{FLAGS.task}_config")
    for attr in ("env_config", "make_reward", "assemble_state", "denormalize_action"):
        if not hasattr(task, attr):
            raise AttributeError(f"config/{FLAGS.task}_config.py must define `{attr}`")
    # Task hyperparams override built-in flag defaults; explicit CLI flags still win.
    for k, v in getattr(task, "hyperparams", {}).items():
        if k in FLAGS and FLAGS[k].using_default_value:
            setattr(FLAGS, k, v)

    # Auto-save location: src/ptr/training/outputs/. Kept STABLE (task-scoped, no
    # timestamp) across runs -- unlike the actor()/learner() CSV logs, this path
    # must stay the SAME every time you rerun the same task, or learner()'s
    # crash-resume (save_all()) can never find/restore a previous checkpoint.
    # Pass --checkpoint_path explicitly to start a genuinely separate experiment.
    if not FLAGS.checkpoint_path:
        FLAGS.checkpoint_path = str(_training_output_path(f"{FLAGS.task}_ckpt"))
        print_green(f"--checkpoint_path not set -> defaulting to "
                    f"{FLAGS.checkpoint_path} (reused every run for this task, so "
                    f"crash-resume + buffer persistence work automatically)")

    # learner (fake_env) never connects to a robot at all -- skip resolving robot
    # params entirely so it doesn't require --zzk_api_client_path/a robots.yaml entry.
    zzk_api_client_path, robot_hostname, robot_port = None, "localhost", 8888
    if not FLAGS.learner:
        p = resolve_robot_params(FLAGS)
        task.env_config.arm = p["arm"]   # robots.yaml/CLI arm wins over the task default
        zzk_api_client_path = p["zzk_api_client_path"]
        robot_hostname, robot_port = p["robot_hostname"], p["robot_port"]
        print_green(f"robot='{p['robot']}'  {robot_hostname}:{robot_port}  "
                    f"arm={task.env_config.arm}")

    # learner (fake_env) never steps, so it needs no reward; actor and single_process
    # both step the real env and need the real reward.
    reward_fn = task.make_reward() if not FLAGS.learner else None

    env = make_env(task.env_config, fake_env=FLAGS.learner, reward_fn=reward_fn,
                   state_fn=task.assemble_state, action_fn=task.denormalize_action,
                   intervene_fn=getattr(task, "normalize_action", None),
                   zzk_api_client_path=zzk_api_client_path,
                   robot_hostname=robot_hostname, robot_port=robot_port)
    if not FLAGS.learner:
        env = RecordEpisodeStatistics(env)   # provides info["episode"] on done

    agent = make_sac_state_agent(
        FLAGS.seed, env.observation_space.sample(), env.action_space.sample(),
        discount=FLAGS.discount, ensemble_size=FLAGS.critic_ensemble_size,
        subsample_size=FLAGS.critic_subsample_size)

    if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path) \
            and checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)):
        agent = agent.replace(state=checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path), agent.state))
        print_green("restored agent from checkpoint")

    if FLAGS.learner:
        replay_buffer, demo_buffer = _build_online_buffers(env)
        wandb_logger = _build_wandb_logger("mmt_rlpd_state")
        print_green("starting learner loop")
        learner(agent, replay_buffer, demo_buffer, wandb_logger=wandb_logger)

    elif FLAGS.single_process:
        replay_buffer, demo_buffer = _make_online_buffers(env)   # no crash-resume yet
        wandb_logger = _build_wandb_logger("mmt_rlpd_state_single_process")
        print_green("starting single-process loop")
        train_single_process(agent, env, replay_buffer, demo_buffer, wandb_logger=wandb_logger)

    else:  # actor
        data_store = QueuedDataStore(50_000)
        intvn_data_store = QueuedDataStore(50_000)
        print_green("starting actor loop")
        actor(agent, data_store, intvn_data_store, env, sampling_rng)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(main)
