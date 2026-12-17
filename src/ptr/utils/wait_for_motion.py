"""Wait for the arm to start moving, so a run that is started by hand in the mmt_zebase Task window needs no keyboard confirmation."""
from __future__ import annotations

import time

import numpy as np


def wait_for_motion(env, threshold: float = 0.003, remind_every: float = 30.0, message: str = "waiting for the task to start (press Run in the Task window)"):
    """Observe (``env.observe()``, one control tick per call, no command is sent) until the gripper tip is more than ``threshold`` m away from where it
    was when this function was called. Returns the observation of the first tick that shows the motion (the start of the episode). Prints ``message``
    every ``remind_every`` seconds while it waits; Ctrl+C aborts."""
    start = np.asarray(env.current_ee_pose(), np.float64)[:3]
    last_reminder = time.time()
    while True:
        obs = env.observe()
        moved = float(np.linalg.norm(np.asarray(env.current_ee_pose(), np.float64)[:3] - start))
        if moved > threshold:
            return obs
        if time.time() - last_reminder >= remind_every:
            print(f"  ... {message}")
            last_reminder = time.time()
