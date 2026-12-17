#!/usr/bin/env python3
"""Lightweight, non-blocking IPC for watching the reward WHILE online RL trains,
in a SEPARATE process (so a slow/crashed/absent viewer can never affect the 5 Hz
control loop's timing).

Design: MmtOnlineRlEnv is the single source of truth for the exact status/
reward/termination each step() actually used -- the viewer process must NEVER
recompute the reward itself. PlaceSuccessClassifier in particular is stateful
(StatefulGRU hidden state + EMA wrench baseline + grace-period timer); a second,
independently-polling instance would drift from what the training loop actually
saw and decided. So the training process PUBLISHES the frame it already
computed; the viewer only draws it.

Two things make publish() safe to call from the control loop:
  1. It NEVER blocks and NEVER raises -- only a queue op, dropping the previous
     pending frame if the viewer hasn't picked it up yet (always show the
     FRESHEST frame, never build up latency/backlog). A slow/absent/crashed
     viewer costs the training loop nothing beyond that one dict + queue put.
  2. The actual socket I/O (accept/send, which CAN block or fail) runs on a
     dedicated background thread, never on the caller's thread.

Transport: multiprocessing.connection (stdlib) over a local Unix domain socket
-- pickles arbitrary Python objects (numpy arrays included) with message
framing already handled, so there's no custom wire protocol to hand-write.

Payload shape (a plain dict, see MmtOnlineRlEnv._maybe_publish_render_frame):
    {"timestamp": int, "rgb": np.ndarray | None, "camera_key": str,
     "wrench6": np.ndarray | None, "wrench_frame": str,
     "reward": float, "terminated": bool, "arm": str}
force_max/torque_max (the force/torque BAR SCALE, not a measurement) are NOT
published -- the env has no opinion on display scaling, so the viewer supplies
its own (see reward_viewer_while_learning.py's --force_max/--torque_max).
"""
import logging
import queue
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

# Fixed default -- fine for the common case (one training run, one viewer).
# Running two training loops at once that both want live viz needs a distinct
# address per instance; pass one explicitly in that case.
DEFAULT_ADDRESS = "/tmp/ptr_reward_viz.sock"


class RewardVizPublisher:
    """Runs in the training process (see MmtOnlineRlEnv). Owns a background
    accept/send thread; :meth:`publish` from the main/control-loop thread is a
    non-blocking, always-succeeds queue put -- see module docstring."""

    def __init__(self, address: str = DEFAULT_ADDRESS):
        self._address = address
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._listener = self._bind(address)
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="RewardVizPublisher")
        self._thread.start()
        logging.info("RewardVizPublisher listening on %s", address)

    @staticmethod
    def _bind(address: str) -> Listener:
        """Listener(..., family='AF_UNIX'), tolerating a STALE socket file left
        behind by a previous unclean shutdown (Unix domain socket files persist
        on disk after a crash, unlike TCP ports). Only unlinks the path if a
        quick connect probe shows nobody is actually listening on it."""
        try:
            return Listener(address, family="AF_UNIX")
        except OSError:
            try:
                Client(address, family="AF_UNIX").close()
                raise   # a live listener IS there -- this is a real conflict, not staleness
            except OSError:
                Path(address).unlink(missing_ok=True)   # stale -- safe to remove
            return Listener(address, family="AF_UNIX")

    def publish(self, payload: dict) -> None:
        """Non-blocking: always keeps the MOST RECENT payload, dropping the
        previous one if the viewer hasn't consumed it yet. Never raises -- a viz
        problem must never take down the training loop."""
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            try:
                self._queue.get_nowait()   # drop the stale pending frame
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(payload)
            except queue.Full:
                pass   # lost a race with the sender thread draining it -- fine, next tick retries

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn = self._listener.accept()
            except OSError:
                return   # listener closed -- close() was called, thread exits
            logging.info("RewardVizPublisher: viewer connected.")
            try:
                while not self._stop.is_set():
                    try:
                        payload = self._queue.get(timeout=1.0)
                    except queue.Empty:
                        continue   # no new frame yet -- keep waiting on the SAME connection
                    conn.send(payload)
            except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
                logging.info("RewardVizPublisher: viewer disconnected.")
            finally:
                conn.close()

    def close(self) -> None:
        self._stop.set()
        try:
            self._listener.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class RewardVizSubscriber:
    """Runs in the standalone viewer process. Blocking by design -- the viewer
    has nothing else to do but wait for the next frame -- with automatic
    reconnect if the training process's publisher isn't up yet, or restarts
    while the viewer keeps running."""

    def __init__(self, address: str = DEFAULT_ADDRESS):
        self._address = address
        self._conn = None

    def _connect(self) -> None:
        self._conn = Client(self._address, family="AF_UNIX")

    def recv(self) -> dict:
        """Blocks for the next published payload. Reconnects (blocking until
        the publisher is available) on any connection error, so the viewer can
        be started before, during, or after the training process. A short sleep
        between failed connection attempts avoids busy-looping at 100% CPU while
        waiting for the training process's publisher to come up."""
        while True:
            if self._conn is None:
                try:
                    self._connect()
                except OSError:
                    time.sleep(0.2)
                    continue
            try:
                return self._conn.recv()
            except (EOFError, ConnectionResetError, OSError):
                self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
