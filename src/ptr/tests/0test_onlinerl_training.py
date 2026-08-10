#!/usr/bin/env python3
"""
Information-flow smoke test for the hil-serl online-RL pipeline (NO ROBOT).

Purpose
-------
Before doing real-world policy learning for object picking, verify that data
flows correctly through every hop of hil-serl's asynchronous actor-learner loop
*in isolation* — using synthetic observations/actions and a mock (fake) env, so
any failure is localized to the RL machinery or the obs/action contract, NOT the
robot bridge. This mirrors hil-serl's own ``fake_env=True`` trick (the learner in
``examples/train_rlpd.py`` never touches the robot).

These checkpoints deliberately depend on NEITHER the robot NOR the not-yet-written
``src/ptr/envs/mmt_online_rl_env.py``. They validate the hil-serl machinery and
freeze the obs/action contract the env must later satisfy (test-driven env dev).

State representation (this task, state-only)
--------------------------------------------
    state = [ EE pose | EE twist | force/torque 40-step trajectory ]  (+ gripper)
The F/T sensor runs at 200 Hz; the ZZK status already delivers it as a 40-step
trajectory reported alongside the 5 Hz states (confirmed), so it enters the flat
proprio vector as ``ft_steps * ft_dim`` values — no ring buffer needed in the env.
Twist is also carried in the ZZK status/state. The policy action is a normalized
**delta_pose**. Default synthetic layout (single arm):
    pose(6) + twist(6) + F/T(40 x 6 = 240)  ->  state dim D = 252, action_dim = 6.

In the real env, D / A and the per-field normalization come from the SAME
RoboticsProcessor normalizer used by the IL policy
(vla_foundry .../mmt/mmt_inference_policy.py): D = sum of get_field_dimension over
cfg.data.proprioception_fields, A = sum over cfg.data.action_fields. The optional
'spec' stage below derives those offline from a checkpoint (no robot) to validate
the env's space-derivation before the env exists.

Images / ResNet are kept as an OPTION for later: pass ``--n_image_keys N`` (>0) to
switch to the pixel agent + memory-efficient buffer + ``--encoder_type``. With the
default ``--n_image_keys 0`` the pretrained ResNet path is never touched.

    NOTE on modeling the F/T window: flattening the 40x6 window into one MLP input
    is the pragmatic choice for a plumbing test and matches hil-serl's flat "state"
    pathway. For the real policy, consider a temporal encoder (1-D conv / small GRU)
    over the (40, 6) window before concatenating with pose/twist — a network change
    orthogonal to the data flow verified here.

The 7 hops probed:
  1. obs            -> agent.sample_actions            (Stage 0)
  2. agent action   -> send_action dict (delta_pose)   (Stage 0)
  3. env.step       -> transition dict (5-tuple/masks)  (Stage 1)
  4. transition     -> replay buffer insert             (Stage 1)
 4b. intervention   -> intvn/demo buffer insert + RLPD 50/50 concat  (Stage 1,2,3)
  5. actor buffer   -> learner buffer over agentlace (BOTH stores)   (Stage 2)
  6. buffer sample  -> SAC.update (finite losses)       (Stage 1, 3)
  7. publish_network-> actor params actually change     (Stage 2, 3)

Stages (run a subset with --stage; default runs 0,1,2):
  0    obs/action contract       (agent build + sample_actions + action->delta_pose)
  1    transition + SAC.update   (fill online+demo buffers -> RLPD 50/50 -> update)
  2    agentlace loopback        (ships to BOTH online + intvn/demo stores; net sync)
  3    full fake-env drive loop  (mini actor+learner w/ simulated interventions)
  spec env-space derivation      (derive D/A from a RoboticsProcessor checkpoint;
                                  needs --processor_ckpt + vla_foundry; else skips)

Usage:
    uv run python src/ptr/tests/0test_onlinerl_training.py                 # stages 0,1,2 (state-only)
    uv run python src/ptr/tests/0test_onlinerl_training.py --stage all
    uv run python src/ptr/tests/0test_onlinerl_training.py --stage spec --processor_ckpt /path/to/ckpt_dir
    uv run python src/ptr/tests/0test_onlinerl_training.py --n_image_keys 2   # opt in to the pixel path
"""
import argparse
import os
import signal
import sys
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np


# Make ``src.ptr...`` importable when run as a script (parity with sibling tests).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _c(msg, color="92"):  # 92=green 91=red 93=yellow 96=cyan
    return f"\033[{color}m{msg}\033[00m"


def ok(msg):
    print(_c("  [PASS] " + msg, "92"))


def skip(msg):
    print(_c("  [SKIP] " + msg, "93"))


def info(msg):
    print(_c("  " + msg, "96"))


def state_dim(args):
    """D of the flat proprio vector = pose + twist + gripper + flattened F/T window."""
    return (args.pose_dim + args.twist_dim + args.gripper_dim
            + args.ft_steps * args.ft_dim)


def make_spaces(args):
    """Build the observation/action spaces hil-serl's agent + buffer expect.

    Observation is the post-ChunkingWrapper dict: every leaf has a leading
    obs_horizon dim of 1. State-only -> {"state": (1, D)}. With images
    (--n_image_keys>0) each camera adds a (1, H, W, 3) uint8 key.
    Action is Box(action_dim,) in [-1, 1] (SAC tanh-squashed = normalized
    delta_pose; see the normalizer-range caveat in the module docstring).
    """
    from gymnasium.spaces import Box, Dict as DictSpace

    spaces = {"state": Box(-np.inf, np.inf, shape=(1, state_dim(args)), dtype=np.float32)}
    if args.image_keys:
        H = W = args.image_size
        for k in args.image_keys:
            spaces[k] = Box(0, 255, shape=(1, H, W, 3), dtype=np.uint8)
    obs_space = DictSpace(spaces)
    action_space = Box(-1.0, 1.0, shape=(args.action_dim,), dtype=np.float32)
    return obs_space, action_space


# ---------------------------------------------------------------------------
# State-only SAC agent: SACAgent.create with a trivial state encoder.
# Mirrors SACAgent.create_pixels (sac.py:434) but drops the image encoder.
# ---------------------------------------------------------------------------
def _state_encoder_cls():
    import flax.linen as nn

    class StateEncoder(nn.Module):
        """Pull "state" from the obs dict and collapse the obs_horizon dim.

        Unbatched (T, C) -> (T*C,);  batched (B, T, C) -> (B, T*C). This is the
        state-only analogue of EncodingWrapper's proprio branch (encoding.py).
        """

        @nn.compact
        def __call__(self, observations, *args, **kwargs):
            state = observations["state"]
            if state.ndim == 2:      # (T, C) unbatched
                state = state.reshape(-1)
            elif state.ndim == 3:    # (B, T, C)
                state = state.reshape(state.shape[0], -1)
            return state

    return StateEncoder


def make_sac_state_agent(args, obs_space, action_space):
    """Plain SACAgent over a flat state vector (no encoders)."""
    import jax
    import flax.linen as nn
    from serl_launcher.agents.continuous.sac import SACAgent
    from serl_launcher.networks.actor_critic_nets import Critic, Policy, ensemblize
    from serl_launcher.networks.lagrange import GeqLagrangeMultiplier
    from serl_launcher.networks.mlp import MLP

    enc = _state_encoder_cls()()
    net_kwargs = dict(hidden_dims=[256, 256], activations=nn.tanh,
                      use_layer_norm=True, activate_final=True)

    n_critics = args.critic_ensemble_size
    critic_backbone = ensemblize(partial(MLP, **net_kwargs), n_critics)(name="critic_ensemble")
    critic_def = partial(Critic, encoder=enc, network=critic_backbone)(name="critic")
    policy_def = Policy(
        encoder=enc,
        network=MLP(**net_kwargs),
        action_dim=action_space.shape[-1],
        tanh_squash_distribution=True,
        std_parameterization="exp",
        std_min=1e-5,
        std_max=5,
        name="actor",
    )
    temperature_def = GeqLagrangeMultiplier(
        init_value=1e-2, constraint_shape=(), constraint_type="geq", name="temperature")

    return SACAgent.create(
        jax.random.PRNGKey(args.seed),
        obs_space.sample(),
        action_space.sample(),
        actor_def=policy_def,
        critic_def=critic_def,
        temperature_def=temperature_def,
        discount=args.discount,
        backup_entropy=False,
        critic_ensemble_size=n_critics,
        critic_subsample_size=(args.critic_subsample_size or None),
        image_keys=["state"],   # so SACAgent.update (sac.py:286) skips _unpack
    )


def build_agent(args, obs_space, action_space):
    """Pick the agent factory: state-only (default) or pixel (images opt-in)."""
    if args.image_keys:
        from serl_launcher.utils.launcher import make_sac_pixel_agent
        return make_sac_pixel_agent(
            seed=args.seed,
            sample_obs=obs_space.sample(),
            sample_action=action_space.sample(),
            image_keys=args.image_keys,
            encoder_type=args.encoder_type,
            discount=args.discount,
        )
    return make_sac_state_agent(args, obs_space, action_space)


def make_buffer(args, obs_space, action_space):
    """Plain buffer for state-only; memory-efficient buffer only for images."""
    if args.image_keys:
        from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
        return MemoryEfficientReplayBufferDataStore(
            obs_space, action_space, capacity=args.capacity,
            image_keys=args.image_keys, include_grasp_penalty=False)
    from serl_launcher.data.data_store import ReplayBufferDataStore
    return ReplayBufferDataStore(obs_space, action_space, capacity=args.capacity)


def iter_sample_args(args, batch_size=None):
    """Iterator sample args; images need packed obs+next, state-only does not."""
    sa = {"batch_size": batch_size or args.batch_size}
    if args.image_keys:
        sa["pack_obs_and_next_obs"] = True
    return sa


def rlpd_sample(replay, demo, args):
    """RLPD batch = half online + half demo, concatenated — exactly the learner's
    batch construction (train_rlpd.py:288-334 via concat_batches). Falls back to
    replay-only if the demo buffer is too small to draw bs//2 yet."""
    from serl_launcher.utils.train_utils import concat_batches
    half = args.batch_size // 2
    if len(demo) >= half and len(replay) >= half:
        rb = next(replay.get_iterator(sample_args=iter_sample_args(args, half)))
        db = next(demo.get_iterator(sample_args=iter_sample_args(args, half)))
        return concat_batches(rb, db, axis=0)
    return next(replay.get_iterator(sample_args=iter_sample_args(args)))


def synth_transition(obs_space, action_space, rng, done=False):
    """One synthetic transition dict matching the buffer/insert schema
    (examples/train_rlpd.py:188; no grasp_penalty -> plain SACAgent)."""
    return dict(
        observations=obs_space.sample(),
        actions=action_space.sample().astype(np.float32),
        next_observations=obs_space.sample(),
        rewards=float(rng.random()),
        masks=1.0 - float(done),
        dones=bool(done),
    )


def flatten_scalar_metrics(info, prefix=""):
    """Flatten a (possibly nested) SAC update_info dict to {name: float}, keeping
    only 0-dim numeric leaves. hil-serl nests metrics per network
    (e.g. {"critic": {"critic_loss": ...}, "actor": {...}, "temperature": {...}})."""
    out = {}
    for k, v in info.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten_scalar_metrics(v, key + "/"))
        else:
            arr = np.asarray(v)
            if arr.ndim == 0 and np.issubdtype(arr.dtype, np.number):
                out[key] = float(arr)
    return out


# ---------------------------------------------------------------------------
# Stage 0 — obs/action contract (hops 1, 2). No networking.
# ---------------------------------------------------------------------------
def stage0_contract(args):
    print(_c("\n=== Stage 0: obs/action contract (hops 1,2) ===", "93"))
    import jax
    obs_space, action_space = make_spaces(args)
    D = state_dim(args)
    info(f"state layout: pose({args.pose_dim}) + twist({args.twist_dim}) + "
         f"gripper({args.gripper_dim}) + "
         f"F/T({args.ft_steps}x{args.ft_dim}={args.ft_steps * args.ft_dim}) = D={D}")
    info(f"obs keys: {list(obs_space.spaces)}  state shape={obs_space['state'].shape}"
         + (f"  images={args.image_keys}" if args.image_keys else "  (state-only)"))

    agent = build_agent(args, obs_space, action_space)
    ok("built SAC agent (networks init from sample_obs — hop 1 shapes accepted)")

    # Hop 1: a single (unbatched, chunked) obs -> policy.
    obs = obs_space.sample()
    actions = agent.sample_actions(
        observations=jax.device_put(obs), seed=jax.random.PRNGKey(args.seed),
        argmax=False)
    actions = np.asarray(jax.device_get(actions))
    assert actions.shape == (args.action_dim,), \
        f"action shape {actions.shape} != ({args.action_dim},)"
    assert np.all(np.isfinite(actions)), "policy produced non-finite action"
    assert np.all(np.abs(actions) <= 1.0 + 1e-4), \
        f"action outside tanh range [-1,1]: {actions}"
    ok(f"sample_actions -> shape {actions.shape}, finite, in [-1,1]: "
       f"{np.round(actions, 3).tolist()}")

    # Hop 2: normalized action -> delta_pose the env must denormalize + send.
    # In the real env this is _denormalize_action: normalizer.denormalize_tensor
    # per action field, then MmtActionMapper.build_position_command. Here we only
    # assert the contract shape; nothing is sent (no robot).
    assert action_space.shape == (args.action_dim,)
    ok(f"action contract OK: normalized delta_pose ({args.action_dim}-vec in [-1,1]) "
       f"-> env denormalizes to metric delta_pose + gripper (no send here)")
    info("  CAVEAT: SAC output is tanh [-1,1]; align action_space with the "
         "normalizer's range (min-max[-1,1] OK; z-score needs care).")
    return True


# ---------------------------------------------------------------------------
# Stage 1 — transition -> replay buffer -> sample -> one SAC.update (hops 3,4,6)
# ---------------------------------------------------------------------------
def stage1_update(args):
    print(_c("\n=== Stage 1: transition + SAC.update (hops 3,4,6) ===", "93"))
    obs_space, action_space = make_spaces(args)
    agent = build_agent(args, obs_space, action_space)
    replay = make_buffer(args, obs_space, action_space)
    demo = make_buffer(args, obs_space, action_space)   # intervention/demo buffer
    ok(f"built 2x {type(replay).__name__} (online replay + intvn/demo)")

    rng = np.random.default_rng(args.seed)
    n = max(args.batch_size, args.fill)
    for i in range(n):
        done = (i % args.traj_len == args.traj_len - 1)
        replay.insert(synth_transition(obs_space, action_space, rng, done=done))
        demo.insert(synth_transition(obs_space, action_space, rng, done=done))
    assert len(replay) == n and len(demo) == n, \
        f"buffer lens: replay={len(replay)} demo={len(demo)} != {n}"
    ok(f"inserted {n} into online replay AND {n} into intvn/demo buffer "
       f"(hops 3,4 for BOTH stores)")

    # RLPD batch = half online + half demo, concatenated (the learner's real path).
    batch = rlpd_sample(replay, demo, args)
    b = int(np.asarray(batch["rewards"]).shape[0])
    assert b == args.batch_size, f"RLPD concat batch {b} != {args.batch_size}"
    ok(f"RLPD 50/50 concat batch: rewards {tuple(np.asarray(batch['rewards']).shape)}, "
       f"obs.state {tuple(batch['observations']['state'].shape)} "
       f"(bs//2 online + bs//2 demo, concat_batches)")

    agent, upd = agent.update(
        batch, networks_to_update=frozenset({"critic", "actor", "temperature"}))
    metrics = flatten_scalar_metrics(upd)
    assert metrics, f"update returned no scalar metrics; top-level keys={list(upd)}"
    bad = {k: v for k, v in metrics.items() if not np.isfinite(v)}
    assert not bad, f"non-finite update metrics: {bad}"   # the real 'losses finite' check

    def _pick(name):  # match a leaf metric regardless of its network prefix
        hits = [v for k, v in metrics.items() if k.split("/")[-1] == name]
        return hits[0] if hits else float("nan")

    ok(f"SAC.update ran; {len(metrics)} finite metrics; "
       f"critic_loss={_pick('critic_loss'):.4f} actor_loss={_pick('actor_loss'):.4f} "
       f"temperature={_pick('temperature'):.4f} (hop 6)")
    info(f"  update_info metrics: {sorted(metrics)}")
    return True


# ---------------------------------------------------------------------------
# Stage 2 — agentlace loopback: actor buffer -> learner buffer, net sync (hops 5,7)
# ---------------------------------------------------------------------------
def stage2_agentlace(args):
    print(_c("\n=== Stage 2: agentlace loopback (hops 5,7) ===", "93"))
    import jax
    import jax.numpy as jnp
    from serl_launcher.utils.launcher import make_trainer_config
    from agentlace.trainer import TrainerServer, TrainerClient
    from agentlace.data.data_store import QueuedDataStore

    obs_space, action_space = make_spaces(args)
    agent = build_agent(args, obs_space, action_space)
    rng = np.random.default_rng(args.seed)

    # --- Learner side: server + replay/demo buffers -----------------------
    replay = make_buffer(args, obs_space, action_space)
    demo = make_buffer(args, obs_space, action_space)

    stats_seen = {"n": 0}

    def stats_callback(req_type, payload):
        assert req_type == "send-stats", req_type
        stats_seen["n"] += 1
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay)
    server.register_data_store("actor_env_intvn", demo)
    server.start(threaded=True)
    ok("TrainerServer started (ports 5588/5589), 2 data stores registered")

    # --- Actor side: client + queued stores -------------------------------
    q_env, q_intvn = QueuedDataStore(args.capacity), QueuedDataStore(args.capacity)
    client = TrainerClient(
        "actor_env", "localhost", make_trainer_config(),
        data_stores={"actor_env": q_env, "actor_env_intvn": q_intvn},
        wait_for_server=True, timeout_ms=3000)
    ok("TrainerClient connected to localhost")

    recv = {"n": 0, "sig": None}

    def update_params(params):
        recv["n"] += 1
        recv["sig"] = float(jnp.sum(jax.tree_util.tree_leaves(params)[0]))

    client.recv_network_callback(update_params)
    time.sleep(0.5)  # let the SUB socket subscribe before first publish (slow-joiner)

    # Hop 5: actor inserts -> client.update() ships -> learner buffer grows.
    for _ in range(args.n_ship):
        q_env.insert(synth_transition(obs_space, action_space, rng))
    client.update()
    assert _poll_until(lambda: len(replay) >= args.n_ship, 10.0), \
        f"replay buffer only reached {len(replay)}/{args.n_ship}"
    ok(f"shipped {args.n_ship} transitions actor->learner over agentlace; "
       f"len(replay)={len(replay)} (hop 5, online store)")

    # Hop 5b: the SECOND store — interventions/demos. Ship into q_intvn and assert
    # the demo buffer grows. Verifies the store-name mapping ("actor_env_intvn")
    # matches between the client data_stores dict and server register_data_store.
    for _ in range(args.n_ship):
        q_intvn.insert(synth_transition(obs_space, action_space, rng))
    client.update()
    assert _poll_until(lambda: len(demo) >= args.n_ship, 10.0), \
        f"demo (intvn) buffer only reached {len(demo)}/{args.n_ship}"
    ok(f"shipped {args.n_ship} interventions actor->learner; "
       f"len(demo)={len(demo)} (hop 5, intvn/demo store)")

    # send-stats request path (used by the actor to log episode stats).
    client.request("send-stats", {"probe": {"hello": 1.0}})
    assert _poll_until(lambda: stats_seen["n"] >= 1, 5.0), \
        "send-stats request never reached the server"
    ok("send-stats request round-trip works")

    # Hop 7: learner publishes network -> actor callback fires; params change.
    server.publish_network(agent.state.params)
    assert _poll_until(lambda: recv["n"] >= 1, 5.0), \
        "actor never received the initial network"
    sig0 = recv["sig"]

    new_params = jax.tree_util.tree_map(lambda x: x + 1.0, agent.state.params)
    agent2 = agent.replace(state=agent.state.replace(params=new_params))
    n_before = recv["n"]
    server.publish_network(agent2.state.params)
    assert _poll_until(lambda: recv["n"] > n_before and recv["sig"] != sig0, 5.0), \
        "actor params did not change after learner republished"
    ok(f"publish_network -> actor updated params {recv['n']} time(s); "
       f"sig {sig0:.3f} -> {recv['sig']:.3f} (hop 7)")

    _shutdown(server, client)
    return True


def _poll_until(pred, timeout, dt=0.05):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(dt)
    return pred()


def _shutdown(*objs):
    """Best-effort teardown so agentlace frees ports 5588/5589 and the process can
    exit. TrainerServer.stop() only stops the req/rep thread; the PUB broadcast
    socket (5589) has NO stop() and its infinite-LINGER zmq context otherwise
    blocks teardown at exit (process hangs, port leaks). So: stop threads, then
    close every zmq socket with linger=0, then terminate every context."""
    import zmq
    sockets, contexts = [], []

    def collect(o, depth=0):
        if o is None or depth > 2:
            return
        if isinstance(o, zmq.Socket):
            sockets.append(o); return
        if isinstance(o, zmq.Context):
            contexts.append(o); return
        for v in list(getattr(o, "__dict__", {}).values()):
            collect(v, depth + 1)

    for o in objs:
        fn = getattr(o, "stop", None)   # stops req/rep + client listen threads
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
        collect(o)
    for s in sockets:                   # close sockets BEFORE terminating contexts
        try:
            s.close(linger=0)
        except Exception:
            pass
    for c in contexts:
        try:
            c.term()
        except Exception:
            pass
    time.sleep(0.2)                     # let the OS release the TCP ports


# ---------------------------------------------------------------------------
# Stage 3 — full fake-env drive loop (all hops end-to-end, one process, no robot)
# ---------------------------------------------------------------------------
def stage3_fullloop(args):
    print(_c("\n=== Stage 3: full fake-env drive loop (all hops) ===", "93"))
    import threading
    import jax
    from serl_launcher.utils.launcher import make_trainer_config
    from agentlace.trainer import TrainerServer, TrainerClient
    from agentlace.data.data_store import QueuedDataStore

    obs_space, action_space = make_spaces(args)
    env = _FakeEnv(obs_space, action_space, traj_len=args.traj_len, seed=args.seed)
    agent = build_agent(args, obs_space, action_space)
    training_starts = min(args.training_starts, args.fill)

    replay = make_buffer(args, obs_space, action_space)
    demo = make_buffer(args, obs_space, action_space)

    server = TrainerServer(make_trainer_config())
    server.register_data_store("actor_env", replay)
    server.register_data_store("actor_env_intvn", demo)
    server.start(threaded=True)

    q_env, q_intvn = QueuedDataStore(args.capacity), QueuedDataStore(args.capacity)
    client = TrainerClient(
        "actor_env", "localhost", make_trainer_config(),
        data_stores={"actor_env": q_env, "actor_env_intvn": q_intvn},
        wait_for_server=True, timeout_ms=3000)

    recv = {"n": 0}
    client.recv_network_callback(lambda p: recv.__setitem__("n", recv["n"] + 1))
    time.sleep(0.5)

    learner_state = {"updates": 0, "stop": False, "err": None}

    def learner_loop():
        try:
            while len(replay) < training_starts and not learner_state["stop"]:
                time.sleep(0.1)
            server.publish_network(agent.state.params)   # initial net
            local = agent
            # Per learner step, mirror train_rlpd.py:319-338: cta_ratio-1 critic-only
            # updates (value iteration) + 1 full update. Time each with
            # block_until_ready so the async JAX dispatch is actually finished.
            crit_t, full_t = [], []
            for step in range(args.learner_steps):
                if learner_state["stop"]:
                    break
                for _ in range(args.cta_ratio - 1):
                    batch = rlpd_sample(replay, demo, args)
                    t0 = time.perf_counter()
                    local, _ = local.update(batch, networks_to_update=frozenset({"critic"}))
                    local = jax.block_until_ready(local)
                    crit_t.append(time.perf_counter() - t0)
                batch = rlpd_sample(replay, demo, args)   # 50/50 online+demo like train_rlpd
                t0 = time.perf_counter()
                local, _ = local.update(
                    batch, networks_to_update=frozenset({"critic", "actor", "temperature"}))
                local = jax.block_until_ready(local)
                full_t.append(time.perf_counter() - t0)
                learner_state["updates"] += 1
                if step % args.steps_per_update == 0:
                    server.publish_network(local.state.params)
            learner_state["crit_t"] = crit_t
            learner_state["full_t"] = full_t
        except Exception as e:  # surface learner-thread failures to the assert
            learner_state["err"] = e

    lt = threading.Thread(target=learner_loop, daemon=True)
    lt.start()
    info(f"learner thread started; waits for {training_starts} transitions")

    # --- Actor loop (main thread): the real train_rlpd data path, minimized ---
    obs, _ = env.reset()
    total_r, n_done, n_intvn = 0.0, 0, 0
    key = jax.random.PRNGKey(args.seed)
    irng = np.random.default_rng(args.seed)  # intervention coin flips
    for step in range(args.actor_steps):
        if step < args.random_steps:
            action = action_space.sample()
        else:
            key, sk = jax.random.split(key)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=False)))

        # Simulate a human intervention: override the action, exactly as the real
        # actor does with info["intervene_action"] (train_rlpd.py:178-202). The
        # transition goes to the online buffer ALWAYS, and to the demo buffer
        # ONLY when intervened.
        intervened = irng.random() < args.intervene_prob
        if intervened:
            action = action_space.sample()   # stand-in for the teleop action

        next_obs, reward, done, truncated, _ = env.step(action)
        total_r += reward
        transition = dict(
            observations=obs, actions=action.astype(np.float32),
            next_observations=next_obs, rewards=float(reward),
            masks=1.0 - float(done), dones=bool(done))
        q_env.insert(transition)                 # online replay: ALWAYS
        if intervened:
            q_intvn.insert(transition)           # intvn/demo buffer: only on override
            n_intvn += 1
        obs = next_obs
        if done or truncated:
            n_done += 1
            client.update()      # ship this episode's data to the learner
            obs, _ = env.reset()
    client.update()
    # Grace period: let the learner actually CYCLE (multiple updates + repeated
    # network broadcasts) before we stop it — otherwise the fast actor loop ends
    # and stops the learner after a single update, under-testing the loop.
    target_updates = args.learner_steps   # run the full budget for a stable timing sample
    _poll_until(lambda: learner_state["updates"] >= target_updates
                or learner_state["err"] is not None, timeout=180.0)
    learner_state["stop"] = True
    lt.join(timeout=5.0)

    if learner_state["err"] is not None:
        raise AssertionError(f"learner thread failed: {learner_state['err']}")
    assert len(replay) >= training_starts, \
        f"buffer never reached training_starts ({len(replay)}/{training_starts})"
    ok(f"actor produced {len(replay)} transitions across {n_done} episodes; "
       f"mean reward/step={total_r / max(args.actor_steps, 1):.3f}")
    assert n_intvn > 0, "no interventions simulated; raise --intervene_prob"
    assert _poll_until(lambda: len(demo) >= 1, 5.0), \
        "intervention transitions never reached the demo buffer"
    ok(f"{n_intvn} interventions routed actor->demo buffer; "
       f"len(demo)={len(demo)} (intvn insert + ship)")
    assert learner_state["updates"] > 0, "learner performed 0 updates"
    ok(f"learner performed {learner_state['updates']} SAC updates (hop 6)")
    assert recv["n"] >= 1, "actor never received a published network"
    ok(f"actor received {recv['n']} network broadcast(s) (hop 7)")
    ok("END-TO-END flow verified: env -> policy -> buffer -> agentlace -> "
       "learner -> network -> actor")

    _report_update_timing(args, learner_state)
    _shutdown(server, client)
    return True


def _report_update_timing(args, learner_state):
    """Report per-update (value-iteration) wall time on this device, separating the
    one-time XLA compile (first call) from steady state."""
    import jax
    crit_t = learner_state.get("crit_t", [])
    full_t = learner_state.get("full_t", [])
    if not full_t:
        return
    dev = jax.devices()[0].platform.upper()

    def _ms(xs):  # steady-state stats in ms (drop first = compile). median is the
        steady = xs[1:] if len(xs) > 1 else xs   # robust central number; mean is
        a = np.asarray(steady) * 1e3             # skewed by thread-contention outliers.
        if not a.size:
            return dict(med=float("nan"), mean=float("nan"), p90=float("nan"), n=0)
        return dict(med=float(np.median(a)), mean=float(a.mean()),
                    p90=float(np.percentile(a, 90)), n=a.size)

    c, f = _ms(crit_t), _ms(full_t)
    compile_ms = full_t[0] * 1e3
    step_ms = (args.cta_ratio - 1) * (c["med"] if c["n"] else 0.0) + f["med"]  # use median
    sub = args.critic_subsample_size or args.critic_ensemble_size
    print(_c(f"\n  --- value-iteration timing on {dev} (batch_size={args.batch_size}, "
             f"cta_ratio={args.cta_ratio}, critic_ensemble={args.critic_ensemble_size}"
             f"/subsample={sub}) ---", "93"))
    info(f"first full update incl. XLA compile: {compile_ms:8.0f} ms  (one-time)")
    if c["n"]:
        info(f"critic-only update (value iter):  median {c['med']:6.2f} | mean {c['mean']:6.2f} "
             f"| p90 {c['p90']:6.2f} ms  (n={c['n']})")
    info(f"full update (critic+actor+temp):   median {f['med']:6.2f} | mean {f['mean']:6.2f} "
         f"| p90 {f['p90']:6.2f} ms  (n={f['n']})")
    info(f"per learner step ({args.cta_ratio-1}x critic + 1 full, median): "
         f"{step_ms:6.2f} ms  -> {1000.0 / step_ms:6.1f} steps/s")
    info(f"time per publish interval ({args.steps_per_update} steps): "
         f"{step_ms * args.steps_per_update / 1000.0:6.2f} s")
    info("  (median is the representative number; mean/p90 are inflated by CPU/GIL "
         "contention with the actor thread in this single-process test.)")


class _FakeEnv:
    """Minimal gymnasium-style env emitting the exact obs spec; scripted reward.

    Stands in for the (not-yet-written) MmtOnlineRlEnv adapter so the hil-serl
    plumbing can be exercised with zero hardware. Reward is a smooth function of
    the action norm so it is non-constant and finite.
    """

    def __init__(self, obs_space, action_space, traj_len=20, seed=0):
        self.observation_space = obs_space
        self.action_space = action_space
        self.traj_len = traj_len
        self._t = 0
        obs_space.seed(seed)
        action_space.seed(seed)

    def reset(self):
        self._t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self._t += 1
        obs = self.observation_space.sample()
        reward = float(np.clip(1.0 - np.linalg.norm(np.asarray(action)) / 3.0, -1.0, 1.0))
        done = self._t >= self.traj_len
        return obs, reward, done, False, {}


# ---------------------------------------------------------------------------
# Stage 'spec' — derive the env's D / A offline from a RoboticsProcessor ckpt.
# Validates the space-derivation logic the real env will use, with NO robot.
# Skips cleanly if vla_foundry or --processor_ckpt is unavailable.
# ---------------------------------------------------------------------------
def stage_spec(args):
    print(_c("\n=== Stage spec: env-space derivation from checkpoint ===", "93"))
    if not args.processor_ckpt:
        skip("no --processor_ckpt given; pass a RoboticsProcessor checkpoint dir "
             "to derive D/A from the IL normalizer. (Synthetic D used elsewhere.)")
        return True
    try:
        from vla_foundry.data.processor.robotics_processor import RoboticsProcessor
        from vla_foundry.params.train_experiment_params import (
            load_experiment_params_from_yaml,
        )
    except Exception as e:
        skip(f"vla_foundry not importable ({e}); cannot derive spec here.")
        return True

    ckpt = args.processor_ckpt
    proc = RoboticsProcessor.from_pretrained(ckpt)
    norm = proc.normalizer
    assert norm is not None and getattr(norm, "stats", None), \
        "normalizer/stats missing; cannot derive field dims"

    import os
    cfg = load_experiment_params_from_yaml(os.path.join(ckpt, "config.yaml"))
    proprio_fields = list(cfg.data.proprioception_fields)
    action_fields = list(cfg.data.action_fields)

    D = sum(norm.get_field_dimension(f) for f in proprio_fields)
    A = sum(norm.get_field_dimension(f) for f in action_fields)
    info(f"proprioception_fields = {proprio_fields}")
    info(f"action_fields         = {action_fields}")
    ok(f"derived observation state dim D = {D}")
    ok(f"derived action dim         A = {A}")
    info("  -> the env must expose observation_space['state'] = (obs_horizon, D) "
         "and action_space = (A,); assert these match at env construction.")
    return True


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="3",
                   help="Comma list of stages to run, or 'all'. Stages: 0,1,2,3,spec.")
    p.add_argument("--seed", type=int, default=42)
    # state layout: pose + twist + gripper + (ft_steps x ft_dim) flattened F/T window
    p.add_argument("--pose_dim", type=int, default=6, help="EE pose dim ([x,y,z,rx,ry,rz]).")
    p.add_argument("--twist_dim", type=int, default=6, help="EE twist dim (in ZZK status).")
    p.add_argument("--gripper_dim", type=int, default=0, help="Gripper scalar(s) in state.")
    p.add_argument("--ft_steps", type=int, default=40,
                   help="F/T trajectory length (ZZK delivers the 200Hz F/T as this window).")
    p.add_argument("--ft_dim", type=int, default=6, help="F/T channels per step ([fx..tz]).")
    p.add_argument("--action_dim", type=int, default=6,
                   help="Normalized delta_pose dim (6 = single-arm pose delta).")
    # images: OFF by default; opt in to exercise the pixel/ResNet path later.
    p.add_argument("--n_image_keys", type=int, default=0,
                   help="0 = state-only (default). >0 switches to the pixel agent.")
    p.add_argument("--image_size", type=int, default=128,
                   help="Square image side (image mode only; resnet expects 128).")
    p.add_argument("--encoder_type", default="resnet-pretrained",
                   help="Image encoder (image mode only). Untouched when state-only.")
    p.add_argument("--discount", type=float, default=0.97)
    # buffer / update
    p.add_argument("--capacity", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--fill", type=int, default=256, help="transitions to pre-fill.")
    p.add_argument("--traj_len", type=int, default=20)
    p.add_argument("--n_ship", type=int, default=64, help="Stage 2 ship count.")
    # stage 3
    p.add_argument("--actor_steps", type=int, default=200)
    p.add_argument("--learner_steps", type=int, default=100)
    p.add_argument("--random_steps", type=int, default=20)
    p.add_argument("--training_starts", type=int, default=64)
    p.add_argument("--steps_per_update", type=int, default=10)
    p.add_argument("--cta_ratio", type=int, default=2,
                   help="Critic updates per learner step (hil-serl default 2): "
                        "cta_ratio-1 critic-only updates + 1 full update.")
    p.add_argument("--critic_ensemble_size", type=int, default=2,
                   help="Number of Q-networks in the critic ensemble (hil-serl code "
                        "default 2 = clipped double-Q; RLPD paper uses 10).")
    p.add_argument("--critic_subsample_size", type=int, default=0,
                   help="Random critic subset used for the target (REDQ/RLPD uses 2); "
                        "0 = use all critics.")
    p.add_argument("--intervene_prob", type=float, default=0.3,
                   help="Stage 3: fraction of steps simulated as human interventions.")
    p.add_argument("--hil_defaults", action="store_true",
                   help="Use hil-serl's real learner settings for timing: "
                        "batch_size=256, cta_ratio=2, steps_per_update=50, and enough "
                        "collected data to fill a 256 RLPD batch.")
    # stage spec
    p.add_argument("--processor_ckpt", default=None,
                   help="RoboticsProcessor checkpoint dir for the 'spec' stage.")
    return p.parse_args()


STAGES = {
    "0": stage0_contract,
    "1": stage1_update,
    "2": stage2_agentlace,
    "3": stage3_fullloop,
    "spec": stage_spec,
}


def main():
    args = parse_args()
    if args.hil_defaults:
        # hil-serl's real learner settings, plus enough collected data to fill a
        # 256-sample RLPD batch (128 online + 128 demo) in Stage 3.
        args.batch_size = 256
        args.cta_ratio = 2
        args.steps_per_update = 50
        args.training_starts = 128
        args.actor_steps = max(args.actor_steps, 400)
        args.learner_steps = max(args.learner_steps, 60)
        args.intervene_prob = max(args.intervene_prob, 0.5)
    args.image_keys = [f"wrist_{i + 1}" for i in range(args.n_image_keys)]
    wanted = list(STAGES) if args.stage == "all" else \
        [s.strip() for s in args.stage.split(",") if s.strip()]

    mode = f"images={args.image_keys} enc={args.encoder_type}" if args.image_keys \
        else "state-only"
    print(_c(f"hil-serl information-flow smoke test | stages={wanted} | {mode} | "
             f"D={state_dim(args)} action_dim={args.action_dim}", "96"))

    results = {}
    for s in wanted:
        if s not in STAGES:
            print(_c(f"unknown stage {s!r}; valid: {list(STAGES)}", "91"))
            continue
        try:
            STAGES[s](args)
            results[s] = "PASS"
        except Exception as e:
            results[s] = f"FAIL: {e}"
            print(_c(f"  [FAIL] stage {s}: {e}", "91"))
            traceback.print_exc()

    print(_c("\n=== summary ===", "93"))
    for s in wanted:
        r = results.get(s, "SKIPPED")
        print(_c(f"  stage {s}: {r}", "92" if r == "PASS" else "91"))
    code = 0 if results and all(v == "PASS" for v in results.values()) else 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Force-exit: even after _shutdown, a stage that raised may leave an agentlace
    # zmq context alive whose infinite-LINGER teardown hangs the interpreter and
    # keeps ports 5588/5589 bound (blocking the next run). os._exit sidesteps that.
    os._exit(code)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
