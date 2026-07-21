#!/usr/bin/env python3
"""
MMT_Zebase online-RL training entry point (hil-serl RLPD, state-only).

This is the project's analogue of hil-serl ``examples/train_rlpd.py``, wired to
our own ``MmtOnlineRlEnv`` + a state-only SAC agent + agentlace. Run it as either
the **learner** (GPU/CPU box, no robot) or the **actor** (robot PC):

    # learner (binds agentlace ports 5588/5589; builds env with fake_env=True):
    uv run python src/ptr/training/mmt_online_rl.py --learner \
        --demo_path demos.pkl --checkpoint_path ckpt/

    # actor (real robot; connects to the learner's IP):
    uv run python src/ptr/training/mmt_online_rl.py --actor --ip <learner_ip> \
        --zzk_api_client_path /path/to/zzk_api_client_dir --arm right

Single-box deployment (learner + actor on the SAME robot PC)
------------------------------------------------------------
Run them as TWO processes on --ip localhost (separate GILs, so the learner's
compute can't stall the 5 Hz control loop). This is the current setup: JAX is
CPU-only here (the GPU/driver doesn't match hil-serl's pinned jaxlib-CUDA yet),
which is fine for state-only — the CPU learner does ~30-70 updates/s, well above
the 5 Hz actor.

    # terminal A — learner (CPU)
    uv run python src/ptr/training/mmt_online_rl.py --learner --checkpoint_path ckpt/
    # terminal B — actor (CPU)
    uv run python src/ptr/training/mmt_online_rl.py --actor --ip localhost \
        --zzk_api_client_path /path --arm right

CPU core pinning with `taskset` (do this if the control loop jitters)
---------------------------------------------------------------------
Both processes' XLA CPU backends try to grab ALL cores, so the learner can starve
the actor's timing. Pin them to disjoint core sets so the control loop always has
dedicated CPUs (adjust the ranges to your core count, e.g. a 16-core box):

    taskset -c 0-1  uv run python src/ptr/training/mmt_online_rl.py --actor   --ip localhost ...  # actor: 2 cores (tiny inference)
    taskset -c 2-15 uv run python src/ptr/training/mmt_online_rl.py --learner --checkpoint_path ckpt/  # learner: the rest

Check core count with `nproc`. Skip pinning for a first run; only add it if you
observe 5 Hz control-loop jitter. When the GPU/jaxlib is fixed, move the learner
to GPU instead (then pinning is unnecessary).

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
import glob
import os
import pickle as pkl
import signal
import sys
import time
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
from agentlace.trainer import TrainerClient, TrainerServer
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.data.data_store import ReplayBufferDataStore
from serl_launcher.utils.launcher import make_trainer_config
from serl_launcher.utils.train_utils import concat_batches

from src.ptr.envs.mmt_online_rl_env import MmtOnlineRlEnv

FLAGS = flags.FLAGS
flags.DEFINE_boolean("learner", False, "Run as the learner (GPU box, no robot).")
flags.DEFINE_boolean("actor", False, "Run as the actor (robot PC).")
flags.DEFINE_string("ip", "localhost", "IP address of the learner (actor uses this).")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_multi_string("demo_path", None, "Pickled demo transitions for the demo buffer.")
flags.DEFINE_string("checkpoint_path", None, "Directory to save/restore agent checkpoints.")
flags.DEFINE_boolean("debug", False, "Disable wandb logging.")
# robot (actor only)
flags.DEFINE_string("zzk_api_client_path", None, "Dir with zzk_api_client.py + .so (actor).")
flags.DEFINE_string("robot_hostname", "localhost", "Robot host/IP (actor).")
flags.DEFINE_integer("robot_port", 8888, "ZZK API port (actor).")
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
flags.DEFINE_integer("steps_per_update", 50, "Learner steps between weight broadcasts.")
flags.DEFINE_integer("max_steps", 1_000_000, "Total learner/actor steps.")
flags.DEFINE_integer("log_period", 10, "Learner logging period.")
flags.DEFINE_integer("checkpoint_period", 0, "Learner checkpoint period (0 = off).")
flags.DEFINE_integer("critic_ensemble_size", 2, "Q-ensemble size (2 = clipped double-Q).")
flags.DEFINE_integer("critic_subsample_size", 0, "REDQ target subsample (0 = use all).")


def print_green(x):
    print("\033[92m {}\033[00m".format(x))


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


def make_env(env_config, fake_env: bool, reward_fn, state_fn, action_fn, intervene_fn=None):
    """Build MmtOnlineRlEnv from a task's env_config + assemble_state + denormalize_action.
    Optional intervene_fn (task's normalize_action) surfaces server-side teleop as
    info["intervene_action"]. Learner uses fake_env=True."""
    return MmtOnlineRlEnv(
        env_config, fake_env=fake_env, reward_fn=reward_fn,
        state_fn=state_fn, action_fn=action_fn, intervene_fn=intervene_fn,
        zzk_api_client_path=FLAGS.zzk_api_client_path,
        robot_hostname=FLAGS.robot_hostname, robot_port=FLAGS.robot_port,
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


##############################################################################


def actor(agent, data_store, intvn_data_store, env, sampling_rng):
    """Actor loop: act with the current policy, ship transitions, receive weights."""
    client = TrainerClient(
        "actor_env", FLAGS.ip, make_trainer_config(),
        data_stores={"actor_env": data_store, "actor_env_intvn": intvn_data_store},
        wait_for_server=True, timeout_ms=3000)

    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    obs, _ = env.reset()
    running_return = 0.0
    pbar = tqdm.tqdm(range(FLAGS.max_steps), dynamic_ncols=True)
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
        intervened = "intervene_action" in info
        if intervened:
            action = info.pop("intervene_action")

        # Safety hold: while the env's safety latch is engaged and the expert is NOT
        # actively teleoperating, the policy is stopped and the arm holds — that is not a
        # policy transition, so skip it. The expert's teleop steps (intervened) ARE stored.
        if intervened or not info.get("expert_control"):
            running_return += reward
            transition = dict(
                observations=obs, actions=np.asarray(action, np.float32),
                next_observations=next_obs, rewards=float(reward),
                masks=1.0 - float(terminated),   # bootstrap through truncation, not termination
                dones=bool(terminated))
            data_store.insert(transition)          # online replay
            if intervened:
                intvn_data_store.insert(transition)  # demo buffer: only on expert override

        obs = next_obs
        if terminated or truncated:
            stats = {"environment": info}
            client.request("send-stats", stats)
            pbar.set_description(f"return: {running_return:.2f}")
            running_return = 0.0
            client.update()                     # ship this episode's data
            obs, _ = env.reset()


##############################################################################


def learner(agent, replay_buffer, demo_buffer, wandb_logger=None):
    """Learner loop: fill -> RLPD updates -> periodic weight broadcast."""
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path)))[11:]) + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        and checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        else 0
    )
    step = start_step

    def stats_callback(req_type: str, payload: dict) -> dict:
        assert req_type == "send-stats", f"Invalid request type: {req_type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    # Wait until enough online data has arrived.
    pbar = tqdm.tqdm(total=FLAGS.training_starts, initial=len(replay_buffer),
                     desc="filling replay buffer")
    while len(replay_buffer) < FLAGS.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1)
    pbar.close()

    server.publish_network(agent.state.params)   # initial network to the actor
    print_green("sent initial network to actor")

    crit_set = frozenset({"critic"})
    full_set = frozenset({"critic", "actor", "temperature"})
    for step in tqdm.tqdm(range(start_step, FLAGS.max_steps), dynamic_ncols=True, desc="learner"):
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

        if (FLAGS.checkpoint_path and FLAGS.checkpoint_period
                and step > 0 and step % FLAGS.checkpoint_period == 0):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=20)


##############################################################################


def main(_):
    assert FLAGS.actor ^ FLAGS.learner, "Set exactly one of --actor / --learner."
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

    # Actor needs the task reward; learner (fake_env) never steps, so no reward.
    reward_fn = task.make_reward() if FLAGS.actor else None

    env = make_env(task.env_config, fake_env=FLAGS.learner, reward_fn=reward_fn,
                   state_fn=task.assemble_state, action_fn=task.denormalize_action,
                   intervene_fn=getattr(task, "normalize_action", None))
    if FLAGS.actor:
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
        replay_buffer = ReplayBufferDataStore(
            env.observation_space, env.action_space, capacity=FLAGS.replay_buffer_capacity)
        demo_buffer = ReplayBufferDataStore(
            env.observation_space, env.action_space, capacity=FLAGS.replay_buffer_capacity)

        for path in (FLAGS.demo_path or []):     # pre-load offline demos
            with open(path, "rb") as f:
                for transition in pkl.load(f):
                    demo_buffer.insert(transition)
        print_green(f"demo buffer: {len(demo_buffer)}  |  online buffer: {len(replay_buffer)}")

        wandb_logger = None
        if not FLAGS.debug:
            try:
                from serl_launcher.utils.launcher import make_wandb_logger
                wandb_logger = make_wandb_logger(
                    project="mmt-online-rl", description="mmt_rlpd_state", debug=False)
            except Exception as e:  # wandb optional
                print_green(f"wandb disabled ({e})")

        print_green("starting learner loop")
        learner(agent, replay_buffer, demo_buffer, wandb_logger=wandb_logger)

    else:  # actor
        data_store = QueuedDataStore(50_000)
        intvn_data_store = QueuedDataStore(50_000)
        print_green("starting actor loop")
        actor(agent, data_store, intvn_data_store, env, sampling_rng)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(main)
