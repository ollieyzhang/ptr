#!/usr/bin/env python3
"""Replay buffer that stores every camera tick (the ResNet token grids of one control step) ONCE, for observations that contain a short window of them.

Why: the place policy's vision input is a window of ``stack`` (5) ticks of token grids (2 cameras, N x 256 numbers each). The plain buffer (ReplayBufferDataStore) stores the whole window for
``observations`` and again for ``next_observations`` -- about 10 times the data. Here each transition stores 6 frame ids (the 5 obs ticks and the one new tick, next_obs = the same ids shifted by one)
and each tick lives once in a frame store, so a transition costs about one tick.

Differences from serl_launcher's MemoryEfficientReplayBuffer (which this replaces for the token keys):
  * No assumption that inserts follow each other in time. A new transition's window is matched to the previous transition's next window by CONTENT (array equality); frames that do not match are stored as
    new frames. So episode starts after a reset or a time-limit truncation (``dones`` is not set then), the sparse expert-intervention steps of the demo buffer and demo pickles loaded from disk all
    get exactly their own windows. Repeated ticks inside one window (the left padding at an episode start) are stored once.
  * No numpy negative-index wrap trick: frames are addressed by a growing frame id (slot = id % frame_capacity). A transition whose oldest frame was overwritten is skipped by ``sample``.

Sampling reuses a few output buffers (see ``_gather_buffer``): the arrays of a batch stay valid for the next 3 calls of ``sample`` only; copy them (jax.device_put does) if you need them longer.
Memory: ``frame_capacity = capacity * frame_overhead + stack + 2`` ticks. With frame_overhead 1.15, a transition ring of 25k and ~229 kB per tick (fp16, 196 + 252 tokens x 256) that is about 6.6 GB.

Interface: like ReplayBufferDataStore (insert / sample / get_iterator / len / _lock / _capacity / _size / _insert_index), plus ``snapshot()`` / ``load_snapshot()`` (used by mmt_online_rl.save_buffer / restore_buffer).
Transition dict: observations / next_observations = {"state": ..., token_key: (stack, *frame_shape), ...}, actions, rewards, masks, dones. Tests: tests/test_token_replay_buffer.py.
"""
from __future__ import annotations

import collections
from threading import Lock

import gymnasium as gym
import jax
import numpy as np
from agentlace.data.data_store import DataStoreBase
from flax.core import frozen_dict


TOKEN_KEY_PREFIX = "vision_"


def token_obs_keys(observation_space) -> tuple[str, ...]:
    """The observation keys that hold windows of camera token grids (named ``vision_*``, shape (stack, N, C)); () for a state-only observation."""
    return tuple(k for k, v in observation_space.spaces.items() if k.startswith(TOKEN_KEY_PREFIX) and len(v.shape) == 3)


class TokenReplayBuffer(DataStoreBase):
    def __init__(self, observation_space: gym.spaces.Dict, action_space: gym.Space, capacity: int, token_keys=("vision_A", "vision_B"),
                 frame_overhead: float = 1.15, seed: int | None = None):
        DataStoreBase.__init__(self, capacity)
        self._lock = Lock()
        self.token_keys = tuple(token_keys)
        spaces = observation_space.spaces
        stacks = {spaces[k].shape[0] for k in self.token_keys}
        if len(stacks) != 1:
            raise ValueError(f"token keys must share the stack length, got {stacks}")
        self.stack = stacks.pop()
        self._capacity, self._size, self._insert_index = capacity, 0, 0
        self._frame_capacity = int(np.ceil(capacity * frame_overhead)) + self.stack + 2
        self._frames = {k: np.empty((self._frame_capacity, *spaces[k].shape[1:]), spaces[k].dtype) for k in self.token_keys}
        self._next_frame_id = 0
        self._plain_keys = [k for k in spaces if k not in self.token_keys]
        self._obs = {k: np.empty((capacity, *spaces[k].shape), spaces[k].dtype) for k in self._plain_keys}
        self._next_obs = {k: np.empty((capacity, *spaces[k].shape), spaces[k].dtype) for k in self._plain_keys}
        self._ids = np.zeros((capacity, self.stack + 1), np.int64)         # obs tick ids, then the new tick's id
        self._actions = np.empty((capacity, *action_space.shape), action_space.dtype)
        self._rewards = np.empty((capacity,), np.float32)
        self._masks = np.empty((capacity,), np.float32)
        self._dones = np.empty((capacity,), bool)
        self._prev_next_ids: np.ndarray | None = None                      # ids of the previous transition's next window
        self.np_random = np.random.default_rng(seed)
        self._out_pool: dict = {}                                          # (token key, batch size) -> [rotating gather buffers]; see sample()
        self._out_turn: dict = {}

    # ------------------------------------------------------------------ frames
    def _valid_id(self, fid: int) -> bool:
        return self._next_frame_id - self._frame_capacity <= fid < self._next_frame_id

    def _frame_equal(self, fid: int, frame: dict) -> bool:
        slot = fid % self._frame_capacity
        return all(np.array_equal(self._frames[k][slot], frame[k]) for k in self.token_keys)

    def _add_frame(self, frame: dict) -> int:
        fid = self._next_frame_id
        slot = fid % self._frame_capacity
        for k in self.token_keys:
            self._frames[k][slot] = frame[k]
        self._next_frame_id += 1
        return fid

    # ------------------------------------------------------------------ DataStoreBase / ReplayBuffer interface
    def __len__(self) -> int:
        return self._size

    def latest_data_id(self):
        return self._insert_index

    def get_latest_data(self, from_id):
        raise NotImplementedError

    def insert(self, data: dict) -> None:
        with self._lock:
            obs, nxt = data["observations"], data["next_observations"]
            window = {k: np.asarray(obs[k]) for k in self.token_keys}
            new = {k: np.asarray(nxt[k]) for k in self.token_keys}
            for k in self.token_keys:
                if window[k].shape[0] != self.stack or new[k].shape != window[k].shape:
                    raise ValueError(f"{k}: expected stacks of {self.stack} ticks, got {window[k].shape} / {new[k].shape}")
                if not np.array_equal(new[k][:-1], window[k][1:]):
                    raise ValueError(f"{k}: next_observation window is not the observation window shifted by one tick")
            prev, ids = self._prev_next_ids, []
            for j in range(self.stack):
                tick = {k: window[k][j] for k in self.token_keys}
                if prev is not None and self._valid_id(prev[j]) and self._frame_equal(prev[j], tick):
                    ids.append(int(prev[j]))                                  # same tick as in the previous transition's next window
                elif ids and self._frame_equal(ids[-1], tick):
                    ids.append(ids[-1])                                       # repeated tick (left padding at an episode start)
                else:
                    ids.append(self._add_frame(tick))
            new_id = self._add_frame({k: new[k][-1] for k in self.token_keys})
            i = self._insert_index
            self._ids[i] = ids + [new_id]
            for k in self._plain_keys:
                self._obs[k][i], self._next_obs[k][i] = obs[k], nxt[k]
            self._actions[i], self._rewards[i], self._masks[i], self._dones[i] = data["actions"], data["rewards"], data["masks"], data["dones"]
            self._prev_next_ids = np.array(ids[1:] + [new_id], np.int64)
            self._insert_index = (i + 1) % self._capacity
            self._size = min(self._size + 1, self._capacity)

    def _valid_rows(self, rows: np.ndarray) -> np.ndarray:
        return self._ids[rows, 0] >= self._next_frame_id - self._frame_capacity       # ids grow along a window, so [0] is the oldest

    def n_valid(self) -> int:
        with self._lock:
            return int(self._valid_rows(np.arange(self._size)).sum())

    def frames_stored(self) -> int:
        return min(self._next_frame_id, self._frame_capacity)

    N_OUT_BUFFERS = 4      # >= get_iterator's queue (2) + the batch in use + 1

    def _gather_buffer(self, key: str, shape) -> np.ndarray:
        """A reused, already touched output array for the gather. Allocating a fresh ~90 MB array per call made np.take 30-60x slower on a machine whose RAM is mostly page cache (page faults that
        must first evict cache pages); reusing a few buffers avoids that. Consequence: the arrays of a returned batch stay valid only for the next N_OUT_BUFFERS - 1 calls of sample()."""
        pool = self._out_pool.setdefault((key, tuple(shape)), [])
        if len(pool) < self.N_OUT_BUFFERS:
            pool.append(np.zeros((*shape, *self._frames[key].shape[1:]), self._frames[key].dtype))
            return pool[-1]
        turn = self._out_turn.get((key, tuple(shape)), 0)
        self._out_turn[(key, tuple(shape))] = (turn + 1) % self.N_OUT_BUFFERS
        return pool[turn]

    def sample(self, batch_size: int, keys=None, indx=None, **_):
        with self._lock:
            if self._size == 0:
                raise RuntimeError("sample from an empty buffer")
            if indx is None:
                indx = self.np_random.integers(self._size, size=batch_size)
                for _ in range(100):
                    bad = ~self._valid_rows(indx)
                    if not bad.any():
                        break
                    indx[bad] = self.np_random.integers(self._size, size=int(bad.sum()))
                else:
                    raise RuntimeError("no valid transitions to sample (all frames overwritten?)")
            indx = np.asarray(indx)
            slots = self._ids[indx] % self._frame_capacity                                  # (B, stack + 1)
            obs = {k: self._obs[k][indx] for k in self._plain_keys}
            nxt = {k: self._next_obs[k][indx] for k in self._plain_keys}
            for k in self.token_keys:
                g = self._gather_buffer(k, slots.shape)
                np.take(self._frames[k], slots, axis=0, out=g, mode="clip")                            # (B, stack + 1, *frame): one gather for obs and next_obs
                obs[k], nxt[k] = g[:, :-1], g[:, 1:]
            return frozen_dict.freeze(dict(observations=obs, next_observations=nxt, actions=self._actions[indx], rewards=self._rewards[indx],
                                           masks=self._masks[indx], dones=self._dones[indx]))

    def get_iterator(self, queue_size: int = 2, sample_args: dict = {}, device=None):
        queue = collections.deque()

        def enqueue(n):
            for _ in range(n):
                queue.append(jax.device_put(self.sample(**sample_args), device=device))

        enqueue(queue_size)
        while queue:
            yield queue.popleft()
            enqueue(1)

    # ------------------------------------------------------------------ snapshots (crash-resume, see mmt_online_rl.save_buffer)
    def snapshot(self) -> dict:
        """Copies of the filled part (call under no lock: it takes it)."""
        with self._lock:
            n, nf = self._size, self.frames_stored()
            return dict(kind="token", size=n, insert_index=self._insert_index, capacity=self._capacity, frame_capacity=self._frame_capacity,
                        next_frame_id=self._next_frame_id, prev_next_ids=None if self._prev_next_ids is None else self._prev_next_ids.copy(),
                        ids=self._ids[:n].copy(), obs={k: v[:n].copy() for k, v in self._obs.items()}, next_obs={k: v[:n].copy() for k, v in self._next_obs.items()},
                        actions=self._actions[:n].copy(), rewards=self._rewards[:n].copy(), masks=self._masks[:n].copy(), dones=self._dones[:n].copy(),
                        frames={k: v[:nf].copy() for k, v in self._frames.items()})

    def load_snapshot(self, snap: dict) -> int:
        if snap.get("kind") != "token":
            raise ValueError("not a TokenReplayBuffer snapshot")
        if snap["size"] > self._capacity or snap["frame_capacity"] != self._frame_capacity:
            raise ValueError(f"snapshot (size {snap['size']}, frame capacity {snap['frame_capacity']}) does not fit this buffer "
                             f"(capacity {self._capacity}, frame capacity {self._frame_capacity})")
        with self._lock:
            n = snap["size"]
            self._ids[:n] = snap["ids"]
            for k in self._plain_keys:
                self._obs[k][:n], self._next_obs[k][:n] = snap["obs"][k], snap["next_obs"][k]
            self._actions[:n], self._rewards[:n], self._masks[:n], self._dones[:n] = snap["actions"], snap["rewards"], snap["masks"], snap["dones"]
            for k in self.token_keys:
                self._frames[k][:len(snap["frames"][k])] = snap["frames"][k]
            self._next_frame_id, self._size, self._insert_index = snap["next_frame_id"], n, snap["insert_index"] % self._capacity
            self._prev_next_ids = snap["prev_next_ids"]
        return n
