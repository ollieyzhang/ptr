"""Tests of training/token_replay_buffer.py: the windows it rebuilds must equal the windows that were inserted (checked against a full-window reference), also across episode resets, time-limit
truncations (no ``dones``), sparse demo-style inserts and ring wrap-around. No GPU, no robot."""
from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.training.token_replay_buffer import TokenReplayBuffer  # noqa: E402

STACK, A_SHAPE, B_SHAPE = 5, (6, 3), (8, 3)
OBS_SPACE = gym.spaces.Dict({
    "state": gym.spaces.Box(-np.inf, np.inf, (1, 4), np.float32),
    "vision_A": gym.spaces.Box(-np.inf, np.inf, (STACK, *A_SHAPE), np.float16),
    "vision_B": gym.spaces.Box(-np.inf, np.inf, (STACK, *B_SHAPE), np.float16)})
ACT_SPACE = gym.spaces.Box(-1, 1, (2,), np.float32)


def tick(ep, t):
    """The two camera token grids of tick t of episode ep: unique random content."""
    r = np.random.default_rng(ep * 100003 + t)
    return r.normal(size=A_SHAPE).astype(np.float16), r.normal(size=B_SHAPE).astype(np.float16)


def window(ep, t):
    """Window of the last STACK ticks ending at t, the first tick repeated before the episode start (like the env)."""
    idx = [max(0, t - STACK + 1 + j) for j in range(STACK)]
    return np.stack([tick(ep, i)[0] for i in idx]), np.stack([tick(ep, i)[1] for i in idx])


class Reference:
    """What a plain buffer would store: the full windows, keyed by a unique transition id kept in the state."""
    def __init__(self):
        self.rows, self.uid = {}, 0

    def transition(self, ep, t, done=False):
        self.uid += 1
        oa, ob = window(ep, t)
        na, nb = window(ep, t + 1)
        self.rows[self.uid] = (oa, ob, na, nb)
        state = np.full((1, 4), self.uid, np.float32)
        return dict(observations={"state": state, "vision_A": oa, "vision_B": ob}, next_observations={"state": state + 0.5, "vision_A": na, "vision_B": nb},
                    actions=np.array([0.1, -0.2], np.float32), rewards=float(self.uid), masks=0.0 if done else 1.0, dones=done)

    def check(self, batch):
        uids = batch["observations"]["state"][:, 0, 0].astype(int)
        for i, u in enumerate(uids):
            oa, ob, na, nb = self.rows[u]
            assert np.array_equal(batch["observations"]["vision_A"][i], oa) and np.array_equal(batch["observations"]["vision_B"][i], ob), f"obs window of transition {u}"
            assert np.array_equal(batch["next_observations"]["vision_A"][i], na) and np.array_equal(batch["next_observations"]["vision_B"][i], nb), f"next window of transition {u}"
            assert batch["rewards"][i] == u


def test_windows_match_reference_across_resets_and_truncations():
    ref, buf = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=400)
    lengths = [12, 3, 20, 1, 15, 9]
    for ep, T in enumerate(lengths):
        for t in range(T):
            buf.insert(ref.transition(ep, t, done=(ep % 2 == 0 and t == T - 1)))       # odd episodes end by truncation: dones is NOT set
    n = sum(lengths)
    assert len(buf) == n
    ref.check(buf.sample(n, indx=np.arange(n)))
    assert buf.frames_stored() == sum(T + 1 for T in lengths)                            # every tick once (padding repeats and shared windows are not stored again)


def test_sparse_demo_style_inserts():
    """Only a few short segments of a long episode are inserted (the demo buffer only gets the expert steps): each window must still be exact."""
    ref, buf = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=100)
    segs = [range(10, 15), range(40, 41), range(50, 58)]
    for seg in segs:
        for t in seg:
            buf.insert(ref.transition(7, t))
    n = sum(len(s) for s in segs)
    ref.check(buf.sample(n, indx=np.arange(n)))
    assert buf.frames_stored() <= n * (STACK + 1)


def test_ring_wrap_only_returns_exact_windows():
    ref, buf = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=30, frame_overhead=1.15, seed=0)
    for ep in range(14):
        for t in range(10):
            buf.insert(ref.transition(ep, t))
    assert len(buf) == 30 and buf.n_valid() >= 24                                      # a few of the oldest rows may have lost frames
    for _ in range(20):
        ref.check(buf.sample(16))                                                      # sampling skips the transitions whose frames were overwritten


def test_transitions_with_overwritten_frames_are_never_sampled():
    """A frame store smaller than the transitions need (frame_overhead 0.5): the oldest transitions lose frames and must be skipped, never returned with wrong windows."""
    ref, buf = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=30, frame_overhead=0.5, seed=0)
    for ep in range(14):
        for t in range(10):
            buf.insert(ref.transition(ep, t))
    assert len(buf) == 30 and 0 < buf.n_valid() < 30
    for _ in range(20):
        ref.check(buf.sample(16))


def test_snapshot_roundtrip_and_continuation():
    ref, a = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=60, seed=1)
    for ep in range(3):
        for t in range(8):
            a.insert(ref.transition(ep, t))
    b = TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=60, seed=1)
    assert b.load_snapshot(a.snapshot()) == 24
    idx = np.arange(24)
    sa, sb = a.sample(24, indx=idx), b.sample(24, indx=idx)
    assert all(np.array_equal(sa["observations"][k], sb["observations"][k]) for k in OBS_SPACE.spaces)
    for t in range(8, 12):                                                             # the restored buffer continues the same episode
        b.insert(ref.transition(2, t))
    ref.check(b.sample(28, indx=np.arange(28)))
    assert b.frames_stored() == a.frames_stored() + 4


def test_shapes_dtypes_and_inconsistent_next_window_rejected():
    ref, buf = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=20)
    for t in range(6):
        buf.insert(ref.transition(0, t))
    b = buf.sample(4)
    assert b["observations"]["vision_A"].shape == (4, STACK, *A_SHAPE) and b["observations"]["vision_A"].dtype == np.float16
    assert b["next_observations"]["vision_B"].shape == (4, STACK, *B_SHAPE) and b["observations"]["state"].shape == (4, 1, 4)
    assert b["masks"].dtype == np.float32 and b["dones"].dtype == bool
    bad = ref.transition(0, 6)
    bad["next_observations"]["vision_A"] = bad["next_observations"]["vision_A"][::-1].copy()
    with pytest.raises(ValueError):
        buf.insert(bad)


def test_training_script_save_and_restore_use_the_token_snapshot(tmp_path):
    """mmt_online_rl.save_buffer / restore_buffer (the crash-resume snapshots) work with this buffer and refuse to mix buffer kinds."""
    from src.ptr.training import mmt_online_rl as rl
    from src.ptr.training.token_replay_buffer import token_obs_keys
    assert token_obs_keys(OBS_SPACE) == ("vision_A", "vision_B")
    assert token_obs_keys(gym.spaces.Dict({"state": OBS_SPACE.spaces["state"]})) == ()
    ref, a = Reference(), TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=50, seed=2)
    for ep in range(3):
        for t in range(7):
            a.insert(ref.transition(ep, t))
    path = str(tmp_path / "replay_buffer.pkl")
    rl.save_buffer(a, path)
    b = TokenReplayBuffer(OBS_SPACE, ACT_SPACE, capacity=50, seed=2)
    assert rl.restore_buffer(b, path) == 21
    ref.check(b.sample(21, indx=np.arange(21)))
    from serl_launcher.data.data_store import ReplayBufferDataStore
    plain = ReplayBufferDataStore(gym.spaces.Dict({"state": OBS_SPACE.spaces["state"]}), ACT_SPACE, capacity=10)
    with pytest.raises(ValueError):
        rl.restore_buffer(plain, path)
