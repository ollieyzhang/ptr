#!/usr/bin/env python3
"""
MMT_Zebase online-RL training entry point (hil-serl RLPD, state-only).

This is the project's analogue of hil-serl ``examples/train_rlpd.py``, wired to
our own ``MmtOnlineRlEnv`` + a state-only SAC agent + agentlace. Run it as either
the **learner** (GPU/CPU box, no robot) or the **actor** (robot PC):

Outputs (automatic, under src/ptr/training/outputs/, --no_save to disable the
CSV/meta.json part): --checkpoint_path defaults to a task-scoped dir here, and
either way (default or explicit) is kept STABLE across runs -- re-running with
the same path resumes it (learner()'s crash-resume: agent state + replay/demo
buffer snapshots). Pass a different --checkpoint_path to start a genuinely
separate experiment (e.g. a new hyperparameter variant), rather than expecting
an auto-generated name to keep runs apart -- that was tried and reverted (see
git history) because it silently broke resume: passing the SAME literal path to
both --actor and --learner ended up pointing them at two different auto-
timestamped folders, since only one of them re-stamped it. actor() and
learner() each save their own INDEPENDENTLY timestamped per-run CSV + meta.json
INSIDE that same --checkpoint_path directory regardless (env-side diagnostics on
the actor; buffer/update metrics on the learner -- see each function's
docstring), mirroring tests/4test_onlinerl_loop.py's log format -- so every
ckpt/replay-buffer snapshot and the several runs' worth of logs that produced it
live together in one folder, identifiable by their own CSV/meta.json filename
timestamps. --actor and --learner must be given the exact SAME --checkpoint_path
(no default-guessing on the actor side) so the actor restores from and logs
alongside the learner's checkpoint dir.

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
    # src/ptr/config/robots.yaml profile (hostname/port/zzk_api_client_path/arm) --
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
    # or --robot tzkm0004 (etc.) for a real robot profile in src/ptr/config/robots.yaml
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
import optax
import tqdm
from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

# Make ``src.ptr...`` importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agentlace.data.data_store import QueuedDataStore
from src.ptr.training.token_replay_buffer import TokenReplayBuffer, token_obs_keys
from agentlace.trainer import TrainerClient, TrainerConfig, TrainerServer
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.common.common import JaxRLTrainState
from serl_launcher.data.data_store import ReplayBufferDataStore
from serl_launcher.utils.train_utils import concat_batches

from src.ptr.config.robot_config import resolve_robot_params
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
flags.DEFINE_integer(
    "port_number", 5588,
    "agentlace TrainerServer request/reply port. Override to run a second "
    "--learner (e.g. an offline replay-buffer ablation) on a machine that "
    "already has one bound to the default port -- actor and learner must "
    "agree on this value.")
flags.DEFINE_integer(
    "broadcast_port", 5589,
    "agentlace TrainerServer weight-broadcast port -- see --port_number.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_multi_string("demo_path", None, "Pickled demo transitions for the demo buffer.")
flags.DEFINE_string(
    "checkpoint_path", None,
    "Directory to save/restore agent checkpoints. Kept STABLE (no auto-"
    "timestamp) across runs -- rerunning with the same path resumes from it "
    "(learner()'s crash-resume: agent state + replay/demo buffers). Pass a "
    "different path to start a genuinely separate experiment. --actor and "
    "--learner must be given the SAME --checkpoint_path so their per-run CSV "
    "logs (each independently timestamped, see _run_output_path) land "
    "together and the actor restores from the learner's checkpoint dir.")
flags.DEFINE_boolean("debug", False, "Disable wandb logging.")
# robot (actor/single_process only; --learner never connects, see main()). Resolved via
# resolve_robot_params -- same CLI > env > src/ptr/config/robots.yaml profile > built-in
# precedence as tests/4test_onlinerl_loop.py. NOTE: robots.yaml's default_robot is the
# REAL robot "tzkm0004" -- if --robot is left unset, this resolves to the real robot,
# not loopback; pass --robot loopback explicitly for loopback/sim runs.
flags.DEFINE_string("robot", None, "Robot profile name in src/ptr/config/robots.yaml "
                                    "(default: file's default_robot).")
flags.DEFINE_string("config", None, "Path to a robots YAML (default: src/ptr/config/robots.yaml).")
flags.DEFINE_string("zzk_api_client_path", None,
                    "Override: dir with zzk_api_client.py + .so (actor).")
flags.DEFINE_string("robot_hostname", None, "Override robot host/IP (actor).")
flags.DEFINE_integer("robot_port", None, "Override ZZK API port (actor).")
flags.DEFINE_enum("arm", None, ["left", "right"], "Override which arm.")
flags.DEFINE_boolean("enable_compliance", True, "Use the compliant controller (actor).")
flags.DEFINE_boolean(
    "visualize_reward", True,
    "Publish camera+wrench+reward+termination for tests/reward_viewer_while_learning.py "
    "to watch live, in a SEPARATE process (on by default -- see envs/mmt_online_rl_env.py's "
    "RewardVizPublisher; never blocks the actor's control loop). No-op for --learner "
    "(fake_env=True, no robot/camera to publish).")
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
flags.DEFINE_integer(
    "best_checkpoint_window", 30,
    "Learner: rolling window size (episodes) for tracking a success-rate-based "
    "'best' checkpoint -- see learner()'s docstring. A window, not a strict "
    "consecutive-streak count: a single unlucky episode doesn't reset it, only "
    "shifts the average slightly, which is far less sensitive to per-episode "
    "noise (episode outcomes here are a noisy signal -- environment/exploration "
    "variance, plus the reward classifier's own success_prob_threshold isn't "
    "ground truth). Whenever the rolling success rate over the last N episodes "
    "sets a NEW BEST, the agent is snapshotted to <checkpoint_path>/"
    "best_checkpoint/ -- a SEPARATE flax checkpoint dir, never pruned by "
    "--checkpoint_keep's rotation, so the best-seen model survives regardless "
    "of what training does afterward (e.g. a later decline from something "
    "outside the algorithm's control, like grasp slip). Resets to empty on "
    "every learner restart -- NOT preserved across crash-resume.")
flags.DEFINE_float(
    "target_success_rate", 0.95,
    "Learner: rolling success rate (over --best_checkpoint_window episodes) "
    "that triggers a one-time 'target reached' log line -- informational only, "
    "does NOT by itself stop training (see --stop_patience_episodes for that). "
    "Also gates the patience-based auto-stop below: patience only starts "
    "counting once this has been reached at least once, so a slow start "
    "doesn't get mistaken for 'no more improvement is possible'.")
flags.DEFINE_integer(
    "stop_patience_episodes", 30,
    "Learner: after --target_success_rate has been reached at least once, stop "
    "training if this many further episodes pass with no NEW best rolling "
    "success rate (standard early-stopping 'patience', decoupled from --target_"
    "success_rate itself so a temporary dip doesn't trigger it prematurely). "
    "Default equals --best_checkpoint_window (30) -- patience shorter than the "
    "window tends to fire on ordinary plateau noise near the ceiling before any "
    "real decline even starts (verified by simulation); the cost of stopping "
    "early is low regardless, since best_checkpoint/ is preserved unconditionally "
    "the moment it's set. Pass 0 to disable auto-stop entirely -- the best "
    "checkpoint is still tracked/saved either way; this only controls whether "
    "the RUN also ends automatically. When it fires, behaves exactly like the "
    "actor's own --actor_max_steps signal (one final save, then both processes "
    "stop) -- EXCEPT the actor itself is NOT told to stop, see learner()'s own "
    "docstring CAVEAT.")
flags.DEFINE_integer("critic_ensemble_size", 2, "Q-ensemble size (2 = clipped double-Q).")
flags.DEFINE_integer("critic_subsample_size", 0, "REDQ target subsample (0 = use all).")
flags.DEFINE_float(
    "target_entropy", None,
    "SAC auto-temperature entropy floor (None = library default -action_dim/2). "
    "More negative = lower floor = less forced exploration.")
flags.DEFINE_float(
    "temperature_init", None,
    "Initial SAC temperature/alpha (None = this script's own default 1e-2, NOT "
    "RLPD's published default of 1.0 -- see Ball et al. 2023 Table 1).")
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
# Saved-run outputs (CSV/meta.json). These are fresh, timestamped files every
# time actor()/learner() starts, so you get one CSV per run even when
# checkpoint_path is being reused/resumed -- but they're written INSIDE the
# run's --checkpoint_path directory (see _run_output_path), so a ckpt/replay-
# buffer snapshot and the logs that produced it always live in the same folder.
# _training_output_path (the flat outputs/ dir) is used only to pick the
# DEFAULT --checkpoint_path itself (main()), not for these per-run logs.
# ---------------------------------------------------------------------------
_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def _training_output_path(filename: str) -> Path:
    """Path inside this training/ folder's outputs/ subfolder (created on
    demand) -- same convention as src/ptr/tests/outputs/ (see
    _common.py::output_path). Used by main() to pick the default
    --checkpoint_path; per-run CSV/meta.json use _run_output_path instead."""
    _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return _OUTPUTS_DIR / filename


def _run_output_path(ckpt_path, filename: str) -> Path:
    """Path for a saved-run file (CSV, meta.json) INSIDE `ckpt_path` (created on
    demand), so it lands alongside the agent/buffer checkpoints it describes.
    Falls back to the flat outputs/ dir if `ckpt_path` is unset (e.g. a
    standalone script calling actor()/learner() without going through main())."""
    d = Path(ckpt_path) if ckpt_path else _OUTPUTS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / filename


# ---------------------------------------------------------------------------
# Per-episode "initial configuration" log (env.reset()'s resulting gripper-tip
# pose) -- see actor()/train_single_process(). Same [x_mm,y_mm,yaw_deg,
# jig_x_mm,jig_y_mm,jig_yaw_deg] column convention as tests/reset_robot.py's
# own --iterations spread-check CSV (src/ptr/tests/util.py::save_pose_csv),
# so a training run's recorded initial configs can be plotted with the exact
# SAME src/ptr/tests/util.py::plot_initial_configuration_spread used there --
# see src/ptr/tests/plot_training_initial_config.py.
#
# Filename convention is "onlinerl_initial_config_<mode>_..." (initial_config
# BEFORE the mode word), not "onlinerl_<mode>_initial_config_...": the latter,
# for mode="actor", collides with tests/plot_onlinerl_loop.py's own
# "onlinerl_actor_*.csv" glob (used to find the PER-STEP actor CSV) -- that
# script would then also try to parse this file as if it were one, and fail
# (this file has no "step" column). Confirmed empirically -- don't revert this
# ordering without re-checking that glob.
# ---------------------------------------------------------------------------
_INITIAL_CONFIG_CSV_HEADER = [
    "episode", "wall_time", "x_mm", "y_mm", "yaw_deg",
    "jig_x_mm", "jig_y_mm", "jig_yaw_deg"]


def _initial_config_row(env, episode: int) -> list:
    """One row for the per-episode initial-config log: env.current_ee_pose()
    (chassis frame, always available for a real env) plus, if the task's env
    defines it (PlaceEnv.current_ee_pose_eef_target_frame -- see that
    method's docstring; other tasks don't have this concept yet), the same
    pose in the demonstrated/"jig" (EEF-target) frame -- blank jig columns
    otherwise, or if that method itself returns None this episode (e.g. no
    valid mobile-base calibration yet)."""
    pose = np.asarray(env.current_ee_pose(), np.float64)
    jig_pose_fn = getattr(env, "current_ee_pose_eef_target_frame", None)
    jig = jig_pose_fn() if jig_pose_fn is not None else None
    row = [episode, f"{time.time():.3f}",
           f"{pose[0] * 1000:.3f}", f"{pose[1] * 1000:.3f}", f"{np.degrees(pose[5]):.3f}"]
    row += ([f"{jig[0] * 1000:.3f}", f"{jig[1] * 1000:.3f}", f"{np.degrees(jig[5]):.3f}"]
            if jig is not None else ["", "", ""])
    return row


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
    if hasattr(buffer, "snapshot"):                  # TokenReplayBuffer: copies under its own lock
        snap = buffer.snapshot()
    else:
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
    if snap.get("kind") == "token":
        if not hasattr(buffer, "load_snapshot"):
            raise ValueError(f"{path} is a TokenReplayBuffer snapshot but the buffer is a {type(buffer).__name__}")
        return buffer.load_snapshot(snap)
    if hasattr(buffer, "load_snapshot"):
        raise ValueError(f"{path} is a plain-buffer snapshot but the buffer is a TokenReplayBuffer")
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
def scale_encoder_learning_rates(agent, scales):
    """Give encoder submodules a smaller learning rate than the critic's. ``scales`` maps a
    submodule name under ``params["modules_actor"]["encoder"]`` to a multiplier.

    The encoder is shared and stored under modules_actor, but the actor loss reaches it only through
    stop_gradient, so it is trained by the CRITIC optimizer. That optimizer's updates are scaled
    here, AFTER Adam: Adam normalizes the gradient scale, so scaling the gradients would do
    nothing. The critic's own parameters keep the full rate. Side effect: SACAgent.update no
    longer logs ``critic_lr`` (its optimizer state is now a chain)."""
    encoder = agent.state.params["modules_actor"].get("encoder", {})
    scales = {name: sc for name, sc in scales.items() if name in encoder and sc != 1.0}
    if not scales:
        return agent

    def mask_for(name):
        def mask(params):
            return jax.tree_util.tree_map_with_path(
                lambda path, _: (len(path) > 2 and path[0].key == "modules_actor"
                                 and path[1].key == "encoder" and path[2].key == name), params)
        return mask

    txs = dict(agent.state.txs)
    txs["critic"] = optax.chain(
        txs["critic"], *[optax.masked(optax.scale(sc), mask_for(name)) for name, sc in scales.items()])
    state = JaxRLTrainState.create(
        apply_fn=agent.state.apply_fn, params=agent.state.params, txs=txs,
        target_params=agent.state.target_params, rng=agent.state.rng)
    return agent.replace(state=state)


def make_sac_state_agent(seed, sample_obs, sample_action, discount,
                         ensemble_size=2, subsample_size=0, encoder_cls=None,
                         target_entropy=None, temperature_init=1e-2,
                         policy_output_bias_init=None):
    """``policy_output_bias_init``: optional ``{action_index: bias}`` dict,
    read generically off the task class by main() (``getattr(task,
    "policy_output_bias_init", None)``) the same way encoder_cls is -- so
    this stays task-agnostic here too. Patches the FRESH actor's mean-output
    Dense layer at those indices right after SACAgent.create(): sets
    ``bias[index] = bias`` AND zeros ``kernel[:, index]`` -- both, not just
    the bias -- so the untrained policy's INITIAL mean action at that index
    is exactly ``bias`` (pre-tanh) for EVERY state, not a random per-seed
    offset. Zeroing only the bias is NOT enough: this actor's Dense layers use
    ``nn.initializers.xavier_uniform`` (std-scale, not tiny) on a 256-wide
    hidden layer, so the weight term ``kernel[:, index] @ h(s)`` has std ~1.4
    -- comparable to or larger than a typical bias value -- and can dominate
    or flip the sign of the mean for a given (fixed, untrained) random seed;
    confirmed empirically (sampling 2000 actions from a bias-only-patched,
    freshly-initialized actor gave a POSITIVE mean action at the biased
    index, opposite of the intended sign). Zeroing the kernel row removes
    that state-dependent random offset entirely, matching what the biasing
    strategy actually claims to do; from the very first gradient step both
    ``kernel[:, index]`` and ``bias[index]`` are ordinary trainable
    parameters again (nothing keeps them at these values) -- still a soft
    exploration prior, not a constraint. See PlaceActionConfig.z_bias_init
    for the one task/setting that sets this today (encouraging initial
    descent in "4D" mode without capping the policy's ability to retract).

    ``encoder_cls``: optional Flax module class overriding the default
    flatten-everything encoder below -- e.g. PlaceEnv.encoder_cls
    (envs/mmt_online_rl_place_env.py::PlaceStateEncoder), a structure-aware
    encoder that knows how to split a task's state back into sub-components
    (pose/twist/wrench/...) and compress the parts that need it, rather than
    feeding the whole flat vector into a plain MLP. main() reads this off the
    task class (``getattr(task, "encoder_cls", None)``) the same way it
    already reads ``hyperparams``/``demo_paths`` -- so a task that needs a
    custom encoder just declares one, no --task-specific branching here.
    ``None`` (Pick/Reach's simple, un-windowed states) keeps today's behavior.

    Any per-encoder "warm start from a pretrained checkpoint" behavior is
    entirely encoder_cls's own business, not this function's: if encoder_cls
    defines a ``warmstart_checkpoint`` attribute (truthy) and a
    ``warm_start(agent, checkpoint)`` static/classmethod, they're used
    automatically below -- see PlaceStateEncoder for the pattern (its own
    ``frozen``/``warmstart_checkpoint`` read src/ptr/config/place_config.py
    directly, so nothing task-specific needs to live here or in main())."""
    import flax.linen as nn
    from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
    from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
    from serl_launcher.networks.mlp import MLP

    class StateEncoder(nn.Module):
        """Pull "state" from the obs dict and collapse the obs_horizon dim.
        Default when a task doesn't supply its own ``encoder_cls``."""
        @nn.compact
        def __call__(self, observations, *args, **kwargs):
            s = observations["state"]
            if s.ndim == 2:      # (T, C) unbatched
                s = s.reshape(-1)
            elif s.ndim == 3:    # (B, T, C)
                s = s.reshape(s.shape[0], -1)
            return s

    enc = (encoder_cls or StateEncoder)()
    net_kwargs = dict(hidden_dims=[256, 256], activations=nn.tanh,
                      use_layer_norm=True, activate_final=True)
    critic_backbone = ensemblize(partial(MLP, **net_kwargs), ensemble_size)(name="critic_ensemble")
    critic_def = partial(Critic, encoder=enc, network=critic_backbone)(name="critic")
    policy_def = Policy(
        encoder=enc, network=MLP(**net_kwargs), action_dim=sample_action.shape[-1],
        tanh_squash_distribution=True, std_parameterization="exp",
        std_min=1e-5, std_max=5, name="actor")
    temperature_def = GeqLagrangeMultiplier(
        init_value=temperature_init, constraint_shape=(), constraint_type="geq", name="temperature")
    agent = SACAgent.create(
        jax.random.PRNGKey(seed), sample_obs, sample_action,
        actor_def=policy_def, critic_def=critic_def, temperature_def=temperature_def,
        discount=discount, backup_entropy=False,
        critic_ensemble_size=ensemble_size,
        critic_subsample_size=(subsample_size or None),
        target_entropy=target_entropy,
        image_keys=["state"],   # so SACAgent.update (sac.py:286) skips _unpack
    )

    warmstart_checkpoint = getattr(encoder_cls, "warmstart_checkpoint", None)
    if warmstart_checkpoint:
        agent = encoder_cls.warm_start(agent, warmstart_checkpoint)

    lr_scales = getattr(encoder_cls, "param_lr_scales", None)
    if lr_scales:
        agent = scale_encoder_learning_rates(agent, lr_scales)

    if policy_output_bias_init:
        actor_params = agent.state.params["modules_actor"]
        mean_kernel = actor_params["Dense_0"]["kernel"]
        mean_bias = actor_params["Dense_0"]["bias"]
        for index, bias in policy_output_bias_init.items():
            mean_kernel = mean_kernel.at[:, index].set(0.0)   # remove the random per-seed offset
            mean_bias = mean_bias.at[index].set(bias)         # ... so only this constant remains
        new_params = {
            **agent.state.params,
            "modules_actor": {**actor_params, "Dense_0":
                              {**actor_params["Dense_0"], "kernel": mean_kernel, "bias": mean_bias}},
        }
        agent = agent.replace(state=agent.state.replace(params=new_params))
    return agent


def make_env(task_cls, *, fake_env: bool, arm: str = "right",
             zzk_api_client_path=None, robot_hostname="localhost", robot_port=8888):
    """Build a task's self-contained env (e.g. ReachEnv, from main()'s dynamic
    import) -- see MmtOnlineRlEnv's class docstring ("task extension interface").
    Learner uses fake_env=True (connection params unused)."""
    return task_cls(
        arm=arm, fake_env=fake_env,
        zzk_api_client_path=zzk_api_client_path,
        robot_hostname=robot_hostname, robot_port=robot_port,
        enable_compliance=FLAGS.enable_compliance,
        render_reward=FLAGS.visualize_reward,
    )


# Optional task hook (task.batch_augment_fn, set in main()): applied to every batch the learner trains on, e.g. place_middle_cam's random pose offset. None = batches go through unchanged.
_BATCH_AUGMENT_FN = None


def sample_rlpd(replay, demo, batch_size):
    """RLPD batch: half online + half demo, concatenated (train_rlpd.py:288-334).
    Falls back to online-only if the demo buffer can't yet fill its half. The task's batch_augment_fn (if any) is applied last."""
    half = batch_size // 2
    if len(demo) >= half and len(replay) >= half:
        rb = next(replay.get_iterator(sample_args={"batch_size": half}))
        db = next(demo.get_iterator(sample_args={"batch_size": half}))
        batch = concat_batches(rb, db, axis=0)
    else:
        batch = next(replay.get_iterator(sample_args={"batch_size": batch_size}))
    return _BATCH_AUGMENT_FN(batch) if _BATCH_AUGMENT_FN is not None else batch


def _trainer_config():
    """Same default ports as serl_launcher.utils.launcher.make_trainer_config
    (5588/5589 -- see --port_number/--broadcast_port to override, e.g. to run a
    second --learner alongside one already bound to the defaults), built locally
    (not from that vendored helper) so we can add "actor-done" to request_types
    -- the actor's signal that it hit --actor_max_steps, so the learner (running
    on its own, much faster, unrelated step count) knows to stop too instead of
    training forever after the actor's already done collecting."""
    return TrainerConfig(
        port_number=FLAGS.port_number, broadcast_port=FLAGS.broadcast_port,
        request_types=["send-stats", "actor-done"],
    )


##############################################################################


STOP_FILE_NAME = "STOP"


def _stop_file_path(ckpt_path) -> Path | None:
    """The file whose presence asks the actor to stop after the current episode (``<run folder>/STOP``, on the machine the actor runs on)."""
    return Path(ckpt_path) / STOP_FILE_NAME if ckpt_path else None


def _consume_stop_file(stop_path: Path | None) -> bool:
    """True (and the file is removed, so the next start is not stopped at once) if the stop file exists."""
    if stop_path is None or not stop_path.exists():
        return False
    try:
        stop_path.unlink()
    except OSError:
        pass
    return True


def _is_resumed_run(ckpt_path) -> bool:
    """True if this run folder already holds an actor log from an earlier session, i.e. the actor is restarting an existing run (its trained policy comes from the learner's checkpoint)."""
    return bool(ckpt_path) and any(Path(ckpt_path).glob("onlinerl_actor_*.csv"))


def actor(agent, data_store, intvn_data_store, env, sampling_rng, run_config=None):
    """Actor loop: act with the current policy, ship transitions, receive weights.

    Per-step CSV log (env-side diagnostics: reward, safety-latch/ZZK-arbitration
    state, intervention routing) saved INSIDE FLAGS.checkpoint_path -- same columns
    as tests/4test_onlinerl_loop.py's run_loopback, MINUS replay/demo buffer size and
    update count (those live in the separate learner() process -- see its own CSV
    log for that half). Saved by default; --no_save to skip. Fresh, timestamped
    file every time the actor (re)starts.

    ALSO saves a separate per-EPISODE "initial configuration" CSV (gripper-tip
    pose right after each env.reset(), chassis + jig frame) -- see
    _initial_config_row's docstring and tests/plot_training_initial_config.py,
    which plots it after the fact with the exact same tests/util.py helpers
    tests/reset_robot.py's --iterations already uses standalone before
    training -- so the SAME random-initial-configuration sanity check can be
    re-run on the actual episodes a policy trained on, not just a pre-training
    sample.

    STOP: ``touch <run folder>/STOP`` (on the actor's machine) makes the actor finish the episode in progress, ship its data, tell the learner to stop (one final save) and exit; the file is
    removed. Start the same two commands again to resume. RESUME: if the run folder already has an actor log from an earlier session, the random-action warmup (--random_steps, a hyperparameter of
    the task) is skipped, unless --random_steps is given explicitly on the command line."""
    csv_file = writer = None
    init_config_csv_file = init_config_writer = None
    ckpt_dir = os.path.abspath(FLAGS.checkpoint_path) if FLAGS.checkpoint_path else None
    stop_path = _stop_file_path(ckpt_dir)
    if _consume_stop_file(stop_path):
        print_green(f"removed a leftover stop file {stop_path} (from an earlier session)")
    random_steps = FLAGS.random_steps
    if _is_resumed_run(ckpt_dir) and not FLAGS["random_steps"].present:
        random_steps = 0
        print_green(f"resuming the run in {ckpt_dir}: no random-action warmup (was {FLAGS.random_steps} steps)")
    if stop_path is not None:
        print_green(f"to stop cleanly after the current episode: touch {stop_path}")
    if not FLAGS.no_save:
        run_id = f"{FLAGS.task}_{datetime.now():%Y%m%d_%H%M%S}"
        ckpt_path = os.path.abspath(FLAGS.checkpoint_path) if FLAGS.checkpoint_path else None
        csv_path = _run_output_path(ckpt_path, f"onlinerl_actor_{run_id}.csv")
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
                "checkpoint_path": ckpt_path,
                **(run_config or {}),
            }, f, indent=2)
        print_green(f"actor step log -> {csv_path}")
        print_green(f"metadata -> {meta_path}")

        init_config_csv_path = _run_output_path(
            ckpt_path, f"onlinerl_initial_config_actor_{run_id}.csv")
        init_config_csv_file = open(init_config_csv_path, "w", newline="")
        init_config_writer = csv.writer(init_config_csv_file)
        init_config_writer.writerow(_INITIAL_CONFIG_CSV_HEADER)
        init_config_csv_file.flush()
        print_green(f"episode initial-config log -> {init_config_csv_path}")

    def log_initial_config(episode):
        if init_config_writer is None:
            return
        init_config_writer.writerow(_initial_config_row(env, episode))
        init_config_csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see bottom of file)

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
    log_initial_config(n_ep)
    intvn_window = deque(maxlen=100)   # trailing up-to-100-step window -> intervention rate
    stopped_by_file = False
    pbar = tqdm.tqdm(range(FLAGS.actor_max_steps), dynamic_ncols=True)
    for step in pbar:
        if step < random_steps:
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
            # "success" here means the SAME thing mmt_online_rl_eval.py's own eval
            # loop uses: episode ended via TERMINATION (the reward classifier's
            # sustained-success criterion), not truncation -- see learner()'s
            # rolling best-checkpoint tracking, which reads this field.
            client.request("send-stats", {"environment": info, "success": bool(terminated)})
            pbar.set_description(f"return: {running_return:.2f}")
            running_return = 0.0
            if _consume_stop_file(stop_path):
                stopped_by_file = True
                break
            obs, _ = env.reset()
            log_initial_config(n_ep)

    # Reached --actor_max_steps: tell the learner to stop too (see _trainer_config's
    # "actor-done" -- otherwise the learner just keeps training on a frozen dataset
    # long after the actor has stopped collecting).
    if stopped_by_file:
        print_green(f"stop file found after episode {n_ep}; notifying learner to stop (one final save). Start the same commands again to resume.")
    else:
        print_green(f"actor reached --actor_max_steps={FLAGS.actor_max_steps}; "
                    f"notifying learner to stop")
    client.request("actor-done", {})
    client.stop()   # stops the broadcast-listener thread (recv_network_callback spawns
                     # it non-daemon -- without this the process hangs forever, still
                     # silently applying weight broadcasts nobody uses, never exiting)
    if csv_file is not None:
        csv_file.close()
    if init_config_csv_file is not None:
        init_config_csv_file.close()


##############################################################################


def _resume_step(ckpt_path):
    """Learner/loop step to resume from: latest saved checkpoint's step + 1, else 0."""
    if ckpt_path and os.path.exists(ckpt_path) and checkpoints.latest_checkpoint(ckpt_path):
        return int(os.path.basename(checkpoints.latest_checkpoint(ckpt_path))[11:]) + 1
    return 0


def _new_buffer(env):
    """The plain RLPD buffer for a state-only observation; TokenReplayBuffer (each camera tick stored once) when the observation holds windows of token grids (``vision_*`` keys)."""
    keys = token_obs_keys(env.observation_space)
    if keys:
        return TokenReplayBuffer(env.observation_space, env.action_space, capacity=FLAGS.replay_buffer_capacity, token_keys=keys)
    return ReplayBufferDataStore(env.observation_space, env.action_space, capacity=FLAGS.replay_buffer_capacity)


def _make_online_buffers(env):
    """Construct the online/demo RLPD buffers and preload FLAGS.demo_path. No
    crash-resume restore -- see _build_online_buffers for that."""
    replay_buffer = _new_buffer(env)
    demo_buffer = _new_buffer(env)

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


def learner(agent, replay_buffer, demo_buffer, wandb_logger=None, run_config=None):
    """Learner loop: fill -> RLPD updates -> periodic weight broadcast.

    Crash-resume: every time the actor finishes an episode (env reset) it pings us
    via the "send-stats" request; we then snapshot both replay buffers AND the agent
    checkpoint to FLAGS.checkpoint_path. So an unexpected process/robot stop loses at
    most the one in-progress episode. Saves run on THIS (main) thread -- the callback
    only bumps an episode counter -- so there is no cross-thread race on `agent`/buffers.

    Separately, a per-learner-step CSV log (buffer growth, update metrics, latest
    episode return/length) is saved INSIDE FLAGS.checkpoint_path itself -- --no_save
    to skip. Unlike checkpoint_path (kept STABLE across restarts so crash-resume can
    find it), this log gets a fresh, timestamped filename every time the learner
    (re)starts, even when resuming training from a previous checkpoint.

    ALSO tracks a rolling (--best_checkpoint_window-episode) success rate and
    snapshots a NEW BEST to <checkpoint_path>/best_checkpoint/ whenever it
    improves -- see check_best_and_maybe_stop()'s docstring, and --best_
    checkpoint_window/--target_success_rate/--stop_patience_episodes' own
    docstrings for the full design (a window average, not a fragile
    consecutive-streak count; decoupled "always track the best" from an
    OPTIONAL, opt-in patience-based auto-stop). This tracking resets to empty
    on every learner restart -- NOT preserved across crash-resume, unlike the
    regular checkpoint rotation.

    CAVEAT: the patience-based auto-stop (if enabled) only stops the LEARNER --
    there is no learner-to-actor stop signal in this protocol (agentlace's
    TrainerServer/Client here only carries actor->learner requests and
    learner->actor weight broadcasts, no reverse "stop" message), so the actor
    process keeps running independently on the robot after the learner exits.
    A clear message is printed when this fires; stop the actor manually."""
    ckpt_path = os.path.abspath(FLAGS.checkpoint_path) if FLAGS.checkpoint_path else None
    rb_path, db_path = _buffer_paths(ckpt_path) if ckpt_path else (None, None)
    best_ckpt_path = os.path.join(ckpt_path, "best_checkpoint") if ckpt_path else None

    start_step = _resume_step(ckpt_path)
    step = start_step
    # Shared with the save path: newest agent + grad-step, the episode counter, and
    # the actor-done flag the request callback sets (dict writes are atomic under
    # the GIL -- safe to read from the main thread despite being set on the
    # server's callback thread).
    latest = {"agent": agent, "step": step, "episodes": 0, "actor_done": False}
    saved_episodes = 0
    last_episode = {"return": None, "length": None}   # from RecordEpisodeStatistics, via request_callback
    # Rolling per-episode success (bool), appended from request_callback's own
    # thread -- deque.append()/reading its current contents from the main thread
    # is safe under the GIL, same reasoning as `latest`'s cross-thread dict writes.
    success_window = deque(maxlen=FLAGS.best_checkpoint_window)
    best_success_rate = -1.0   # -1 so the window's first-ever full reading always counts as "new best"
    target_reached = False     # gates --stop_patience_episodes, see that flag's docstring
    episodes_since_best = 0

    csv_file = writer = None
    if not FLAGS.no_save:
        run_id = f"{FLAGS.task}_{datetime.now():%Y%m%d_%H%M%S}"
        csv_path = _run_output_path(ckpt_path, f"onlinerl_learner_{run_id}.csv")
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
                "resumed_from_step": start_step,
                **(run_config or {}),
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

    def save_best():
        """Snapshot ONLY the agent (no buffers -- this is for deployment/eval,
        not crash-resume) to its OWN flax checkpoint dir (keep=1 there), so it's
        immune to --checkpoint_keep's rotation of the regular periodic saves in
        ckpt_path itself. Point --checkpoint_path at <ckpt_path>/best_checkpoint
        in mmt_online_rl_eval.py/mmt_online_rl_residual_eval.py to restore it --
        no eval-side code changes needed, it's a normal flax checkpoint dir."""
        if not best_ckpt_path:
            return
        try:
            os.makedirs(best_ckpt_path, exist_ok=True)
            checkpoints.save_checkpoint(
                best_ckpt_path, latest["agent"].state, step=int(latest["step"]),
                keep=1, overwrite=True)
        except Exception as e:
            print_green(f"[warn] best-checkpoint save failed: {e}")

    def check_best_and_maybe_stop():
        """Called once per episode boundary, same cadence as save_all(). No-op
        until success_window has --best_checkpoint_window full episodes (a
        partial window is a noisier estimate than the design is meant to rely
        on). See --best_checkpoint_window/--target_success_rate/--stop_patience_
        episodes' own docstrings for the full rationale."""
        nonlocal best_success_rate, target_reached, episodes_since_best
        if len(success_window) < success_window.maxlen:
            return
        rate = sum(success_window) / len(success_window)
        if rate > best_success_rate:
            best_success_rate = rate
            episodes_since_best = 0
            save_best()
            print_green(f"[best] new best rolling success rate over last "
                        f"{success_window.maxlen} episodes: {rate:.2%} "
                        f"(step {latest['step']}) -> {best_ckpt_path}")
        else:
            episodes_since_best += 1
        if not target_reached and rate >= FLAGS.target_success_rate:
            target_reached = True
            print_green(f"[best] target success rate {FLAGS.target_success_rate:.0%} "
                        f"reached (rolling rate {rate:.2%}) -- patience-based "
                        f"auto-stop {'enabled' if FLAGS.stop_patience_episodes else 'disabled'} "
                        f"from here")
        if (target_reached and FLAGS.stop_patience_episodes > 0
                and episodes_since_best >= FLAGS.stop_patience_episodes):
            print_green(f"[best] no new best rolling success rate for "
                        f"{episodes_since_best} episodes since reaching target -- "
                        f"stopping learner (best={best_success_rate:.2%}). The "
                        f"actor is NOT automatically stopped -- see learner()'s "
                        f"docstring CAVEAT -- stop it manually now.")
            latest["actor_done"] = True   # reuse the same stop path --actor_max_steps uses

    def request_callback(req_type: str, payload: dict) -> dict:
        if req_type == "send-stats":
            latest["episodes"] += 1        # episode ended (env reset) -> due for a save
            episode = (payload.get("environment") or {}).get("episode")   # RecordEpisodeStatistics
            if episode:
                last_episode["return"], last_episode["length"] = episode.get("r"), episode.get("l")
            if payload.get("success") is not None:
                success_window.append(bool(payload["success"]))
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
            check_best_and_maybe_stop()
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
            check_best_and_maybe_stop()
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

    Does save the SAME per-episode "initial configuration" CSV actor() does --
    see _initial_config_row's docstring and tests/plot_training_initial_config.py.
    """
    crit_set = frozenset({"critic"})
    full_set = frozenset({"critic", "actor", "temperature"})
    sampling_rng = jax.random.PRNGKey(FLAGS.seed + 1)     # separate from agent-init rng
    irng = np.random.default_rng(FLAGS.seed + 7)          # simulated-intervention coin flips

    init_config_csv_file = init_config_writer = None
    if not FLAGS.no_save:
        run_id = f"{FLAGS.task}_{datetime.now():%Y%m%d_%H%M%S}"
        ckpt_path = os.path.abspath(FLAGS.checkpoint_path) if FLAGS.checkpoint_path else None
        init_config_csv_path = _run_output_path(
            ckpt_path, f"onlinerl_initial_config_single_process_{run_id}.csv")
        init_config_csv_file = open(init_config_csv_path, "w", newline="")
        init_config_writer = csv.writer(init_config_csv_file)
        init_config_writer.writerow(_INITIAL_CONFIG_CSV_HEADER)
        init_config_csv_file.flush()
        print_green(f"episode initial-config log -> {init_config_csv_path}")

    def log_initial_config(episode):
        if init_config_writer is None:
            return
        init_config_writer.writerow(_initial_config_row(env, episode))
        init_config_csv_file.flush()

    obs, _ = env.reset()
    n_ep = 0
    log_initial_config(n_ep)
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
            n_ep += 1
            log_initial_config(n_ep)

    if init_config_csv_file is not None:
        init_config_csv_file.close()


##############################################################################


def load_task_and_apply_hyperparams(task_name):
    """Load src/ptr/envs/mmt_online_rl_<task_name>_env.py's <Task>Env class
    (e.g. "reach" -> ReachEnv, "reach_pose" -> ReachPoseEnv -- each underscore-
    separated word gets its own capital, not just the first character, so a
    multi-word task name maps to a CamelCase class name -- see MmtOnlineRlEnv's
    class docstring, "task extension interface"), then apply its hyperparams
    onto FLAGS (task overrides built-in flag defaults; explicit CLI flags
    still win).

    Factored out of main() so mmt_online_rl_eval.py (or any other entry point
    that needs to restore a checkpoint trained here) calls this EXACT same
    logic instead of risking a second, silently-drifting copy -- this is
    precisely how 6evaluate_onlinerl.py's eval broke for `place`: it hardcoded
    make_sac_state_agent's kwargs instead of reading them off the task, so
    restoring a checkpoint trained with critic_ensemble_size=10 (place's own
    hyperparams, applied only here) into a freshly-built ensemble_size=2 agent
    is a param-shape mismatch, the exact same failure mode this session
    already diagnosed once for the replay buffer.

    Returns (module, task_cls)."""
    import importlib
    module = importlib.import_module(f"src.ptr.envs.mmt_online_rl_{task_name}_env")
    cls_name = "".join(word.capitalize() for word in task_name.split("_")) + "Env"
    if not hasattr(module, cls_name):
        raise AttributeError(f"envs/mmt_online_rl_{task_name}_env.py must define `{cls_name}`")
    task = getattr(module, cls_name)
    for k, v in getattr(task, "hyperparams", {}).items():
        if k in FLAGS and FLAGS[k].using_default_value:
            setattr(FLAGS, k, v)
    return module, task


# Sentinel for main()'s policy_output_bias_init_override param -- distinguishes
# "don't touch, use the task's own default" (this sentinel) from "override to
# None" (a real, meaningful value: force-disable it) -- see main()'s docstring.
_UNSET = object()


def main(_, env_wrapper_fn=None, policy_output_bias_init_override=_UNSET):
    """``env_wrapper_fn(env, task) -> env``, if given, is called right after
    ``make_env()`` (before RecordEpisodeStatistics) -- an extension point for
    an entry point that needs to wrap the raw task env before anything else
    touches it, e.g. training/mmt_online_rl_residual.py wrapping it in
    envs/mmt_online_rl_env.py::ResidualActionWrapper. ``None`` (the default)
    keeps today's plain behavior.

    ``policy_output_bias_init_override``, if given (anything other than the
    ``_UNSET`` sentinel, INCLUDING ``None``), replaces whatever
    ``getattr(task, "policy_output_bias_init", None)`` would have returned --
    e.g. mmt_online_rl_residual.py passes ``None`` explicitly to force-disable
    PlaceEnv's own bias-init trick, since its base/attractor policy already
    supplies a persistent, stronger version of that same pull every step (see
    that script's module docstring). Leaving this at ``_UNSET`` (the default)
    keeps today's plain per-task behavior."""
    modes = (FLAGS.actor, FLAGS.learner, FLAGS.single_process)
    assert sum(modes) == 1, "Set exactly one of --actor / --learner / --single_process."
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    module, task = load_task_and_apply_hyperparams(FLAGS.task)
    global _BATCH_AUGMENT_FN
    _BATCH_AUGMENT_FN = getattr(task, "batch_augment_fn", None) if (FLAGS.learner or FLAGS.single_process) else None   # the actor never trains
    if _BATCH_AUGMENT_FN is not None:
        print_green(f"learner batch augmentation on: {type(_BATCH_AUGMENT_FN).__name__} {getattr(_BATCH_AUGMENT_FN, 'cfg', '')}")

    # Auto-save location: src/ptr/training/outputs/<task>_ckpt if --checkpoint_path
    # isn't given. Kept STABLE (no auto-timestamp postfix) across runs -- unlike
    # the actor()/learner() CSV logs (each gets its own timestamped filename via
    # _run_output_path regardless of checkpoint_path), this path must stay the
    # SAME every time you rerun the same task/experiment, or learner()'s
    # crash-resume (save_all()) can never find/restore a previous checkpoint or
    # buffer without you having to track down and paste back an exact timestamp.
    # Pass an explicitly different --checkpoint_path to start a genuinely
    # separate experiment (e.g. a new hyperparameter variant) instead.
    if FLAGS.actor:
        if FLAGS.checkpoint_path:
            FLAGS.checkpoint_path = os.path.abspath(FLAGS.checkpoint_path)
    else:
        if not FLAGS.checkpoint_path:
            FLAGS.checkpoint_path = str(_training_output_path(f"{FLAGS.task}_ckpt"))
        FLAGS.checkpoint_path = os.path.abspath(FLAGS.checkpoint_path)
    print_green(f"checkpoint_path -> {FLAGS.checkpoint_path}")

    # learner (fake_env) never connects to a robot at all -- skip resolving robot
    # params entirely so it doesn't require --zzk_api_client_path/a robots.yaml entry.
    zzk_api_client_path, robot_hostname, robot_port, arm = None, "localhost", 8888, "right"
    if not FLAGS.learner:
        p = resolve_robot_params(FLAGS)
        arm = p["arm"]   # robots.yaml/CLI arm wins over the task default
        zzk_api_client_path = p["zzk_api_client_path"]
        robot_hostname, robot_port = p["robot_hostname"], p["robot_port"]
        print_green(f"robot='{p['robot']}'  {robot_hostname}:{robot_port}  arm={arm}")

    env = make_env(task, fake_env=FLAGS.learner, arm=arm,
                   zzk_api_client_path=zzk_api_client_path,
                   robot_hostname=robot_hostname, robot_port=robot_port)
    if env_wrapper_fn is not None:
        env = env_wrapper_fn(env, task)
    if not FLAGS.learner:
        env = RecordEpisodeStatistics(env)   # provides info["episode"] on done

    # Resolved (not raw-FLAGS) value: make_sac_state_agent's own 1e-2 fallback
    # applies when neither the task's hyperparams nor --temperature_init set
    # this, so logging FLAGS.temperature_init directly could misleadingly show
    # None even though 1e-2 is what the agent actually gets built with.
    temperature_init_used = 1e-2 if FLAGS.temperature_init is None else FLAGS.temperature_init
    encoder_cls = getattr(task, "encoder_cls", None)
    policy_output_bias_init = (
        getattr(task, "policy_output_bias_init", None)
        if policy_output_bias_init_override is _UNSET
        else policy_output_bias_init_override)
    agent = make_sac_state_agent(
        FLAGS.seed, env.observation_space.sample(), env.action_space.sample(),
        discount=FLAGS.discount, ensemble_size=FLAGS.critic_ensemble_size,
        subsample_size=FLAGS.critic_subsample_size,
        target_entropy=FLAGS.target_entropy,
        temperature_init=temperature_init_used,
        encoder_cls=encoder_cls,
        policy_output_bias_init=policy_output_bias_init)

    # Single source of truth for "what did this run actually use" -- printed
    # below AND written into actor()/learner()'s own meta.json (see run_config
    # param there), so it's captured in BOTH the live terminal/log output and
    # the per-run saved metadata, not just one or the other. Task-specific
    # fields (action_mode/encoder_*/obs_window_len) read generically via
    # getattr so this stays task-agnostic -- None for a task that doesn't
    # define them (e.g. pick has no action_mode/encoder_cls concept).
    run_config = {
        "residual": env_wrapper_fn is not None,
        "action_mode": getattr(task, "ACTION_MODE", None),
        "encoder_cls": getattr(encoder_cls, "__name__", None),
        "encoder_frozen": getattr(encoder_cls, "frozen", None),
        "encoder_lr_scales": getattr(encoder_cls, "param_lr_scales", None),
        "encoder_warmstart_checkpoint": getattr(encoder_cls, "warmstart_checkpoint", None),
        "obs_window_len": getattr(module, "OBS_WINDOW_LEN", None),
        "discount": FLAGS.discount,
        "batch_size": FLAGS.batch_size,
        "cta_ratio": FLAGS.cta_ratio,
        "training_starts": FLAGS.training_starts,
        "steps_per_update": FLAGS.steps_per_update,
        "random_steps": FLAGS.random_steps,
        "critic_ensemble_size": FLAGS.critic_ensemble_size,
        "critic_subsample_size": FLAGS.critic_subsample_size,
        "temperature_init": temperature_init_used,
        "target_entropy": FLAGS.target_entropy,
        "best_checkpoint_window": FLAGS.best_checkpoint_window,
        "target_success_rate": FLAGS.target_success_rate,
        "stop_patience_episodes": FLAGS.stop_patience_episodes,
    }
    print_green("run config:")
    for k, v in run_config.items():
        print_green(f"  {k} = {v}")

    if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path) \
            and checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)):
        agent = agent.replace(state=checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path), agent.state))
        print_green("restored agent from checkpoint")

    if FLAGS.learner:
        replay_buffer, demo_buffer = _build_online_buffers(env)
        wandb_logger = _build_wandb_logger("mmt_rlpd_state")
        print_green("starting learner loop")
        learner(agent, replay_buffer, demo_buffer, wandb_logger=wandb_logger,
               run_config=run_config)

    elif FLAGS.single_process:
        replay_buffer, demo_buffer = _make_online_buffers(env)   # no crash-resume yet
        wandb_logger = _build_wandb_logger("mmt_rlpd_state_single_process")
        print_green("starting single-process loop")
        train_single_process(agent, env, replay_buffer, demo_buffer, wandb_logger=wandb_logger)

    else:  # actor
        # token observations are ~2.3 MB per transition (two 5-tick windows): a long queue would fill the robot PC's RAM if the learner link lags
        # (episodes are shipped as one batch at their end, so the queue must hold a whole episode: 150-step horizon; 400 leaves margin, ~0.9 GB on the robot PC)
        queue_len = 400 if token_obs_keys(env.observation_space) else 50_000
        data_store = QueuedDataStore(queue_len)
        intvn_data_store = QueuedDataStore(queue_len)
        print_green("starting actor loop")
        actor(agent, data_store, intvn_data_store, env, sampling_rng, run_config=run_config)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(main)
