#!/usr/bin/env python3
"""
REWARD-LABELING phase entry point: collect robot data for (re)training the success
classifier, using the jump-start actor/learner setup but NOT training any policy.

Why. The reward classifier (rewards/place/place_success_classifier_state.py) sometimes
calls an unsuccessful insertion "success". To fix that it must be retrained with hard
negatives: states the POLICY (here: the guide) actually visits, labelled by a human.
This phase produces exactly that data, on the robot, with the mmt_zebase logger running:

    reward-labeling phase  ->  robot logs (+ keyboard_labeling "success" holds)
        -> rip / merge / preprocess / review / retrain the classifier
           (src/ptr/utils/assembly_reward_demo_preprocessing.sh,
            src/ptr/utils/assembly_reward_train_eval.sh)
        -> point config/place_<size>_config.py at the new checkpoint
        -> evaluate it on the robot; repeat this loop until the classifier is stable
        -> THEN start the real policy run (mmt_online_rl_jumpstart.py) from scratch.

What is the same as mmt_online_rl_jumpstart.py: the whole actor/learner machinery, the
JumpStartActionWrapper guide (envs/<task>_env.py::bang_bang_attractor_action), the
routing of guide steps and human teleop interventions to the online + demo buffers,
the per-episode buffer snapshots (replay_buffer.pkl / demo_buffer.pkl) and the CSV logs.

What is different (this file):
  * NO TRAINING. The learner is run with --training_starts above --actor_max_steps, so
    it only receives transitions, snapshots both buffers after every episode, and on the
    actor's "actor-done" saves once more and exits without a single gradient step.
    (This is the learner's existing "actor finished before training_starts" path.)
    Auto-stop on a success rate is disabled (--stop_patience_episodes forced to 0).
  * The guide takes over each step with a CONSTANT probability (--label_guide_prob), not
    a decaying one: nothing is learned in this phase, so there is no schedule to anneal,
    and the data should keep covering the guide's own (systematically off-centre)
    pressing states. The other steps use --random_steps (set it to --actor_max_steps for
    uniform-random actions) so the data also has variety. You can add your own teleop
    interventions at any time; they go to both buffers like in a normal run.
  * Episodes NEVER end on the classifier (the wrapper forces terminated=False), so a false
    positive does not cut the data off. Episodes run to the task's max_traj_length and
    are then reset as usual.
  * --label_reward current|none: "current" keeps the classifier's reward (so the live
    reward viewer shows when it fires, and the buffers hold its -- possibly wrong --
    rewards); "none" turns the classifier off (reward 0 in the buffers, nothing shown).
    "none" still builds the classifier at env construction, so the configured
    checkpoint_path must exist on the machine. NEITHER buffer is meant to be reused for
    policy training: the rewards in it come from a classifier you are about to replace
    (the real run starts from an empty buffer).

  * The actor PAUSES once, right after the first reset and before the policy loop moves
    the robot, with a reminder to start the mmt_zebase logger and tick keyboard_labeling,
    and waits for Enter (--nolabel_wait_for_logging prints the reminder without waiting).

Labelling the data (outside this script). Run the mmt_zebase logger for the whole phase,
tick the visualizer Logger window's "keyboard_labeling" option, and HOLD SPACE while the
part is truly seated -- during guide rollouts and during your teleop. Steps where the
classifier fires but you are not holding Space are the false positives.

Usage: see src/ptr/utils/reward_labeling_phase.sh (launches learner + actor); by hand:

    uv run python src/ptr/training/mmt_online_rl_reward_labeling.py --learner \\
        --task place_large --checkpoint_path src/ptr/training/outputs/place_large_labeling_<date>r1 \\
        --training_starts 5000000 --actor_max_steps 5000 --stop_patience_episodes 0
    uv run python src/ptr/training/mmt_online_rl_reward_labeling.py --actor --ip localhost \\
        --task place_large --robot tzkmc0003 --checkpoint_path <the same path> \\
        --actor_max_steps 5000 --random_steps 5000 --label_guide_prob 0.8
"""
import signal
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import gymnasium as gym
import numpy as np
from absl import app, flags

from src.ptr.training.action_wrappers import JumpStartActionWrapper
from src.ptr.training import mmt_online_rl as train

FLAGS = flags.FLAGS
flags.DEFINE_float(
    "label_guide_prob", 0.8,
    "Constant probability, per actor step, that the guide/base policy takes over "
    "(no decay: nothing is trained in this phase). 0 = never, 1 = always; the other "
    "steps use --random_steps (uniform-random) or the untrained network.")
flags.DEFINE_enum(
    "label_reward", "current", ["current", "none"],
    "'current': keep the classifier's reward (shown live, stored in the buffers) but "
    "never let it end an episode. 'none': switch the classifier off entirely (reward "
    "0). Either way the buffers are NOT for policy training.")

flags.DEFINE_boolean(
    "label_wait_for_logging", True,
    "Actor: after the FIRST reset (before the robot starts moving under the guide) print "
    "the 'start logging + keyboard_labeling' reminder and wait for Enter. Off = print only.")

# decay_steps so large that p0 * (1 - step / decay_steps) stays p0 for any real run.
_NEVER_DECAYS = 10 ** 12


class NoClassifierTerminationWrapper(gym.Wrapper):
    """Never lets the success classifier end an episode: ``terminated`` is forced to
    False, so a false positive (or a true success) does not cut the data off -- the
    episode runs to the task's truncation horizon. The classifier's own verdict is
    still reported as ``info["classifier_terminated"]`` on the step it fired."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated:
            info["classifier_terminated"] = True
        return obs, reward, False, truncated, info


def _remind_to_start_logging(wait: bool) -> None:
    """The reminder shown once, after the first reset. Blocks on Enter when ``wait`` and
    stdin is a terminal (a piped/non-interactive run just prints it)."""
    bar = "=" * 76
    print(f"\n{bar}\n"
          "  FIRST RESET DONE -- the robot starts MOVING (guide + random steps) as soon as\n"
          "  you continue.  Before you do, in the mmt_zebase visualizer:\n"
          "    1. Logger window: press START to begin the log (one log for this whole phase)\n"
          "    2. Logger window: tick \"keyboard_labeling\"  (HOLD SPACE = part is seated)\n"
          "  During the phase: hold SPACE only while the part is truly seated -- on guide\n"
          "  rollouts and on your own teleop. Keep the visualizer window focused.\n"
          f"  Keep the e-stop in reach.\n{bar}", flush=True)
    if wait and sys.stdin.isatty():
        try:
            input("  Logging started and keyboard_labeling ticked? Press Enter to begin "
                  "(Ctrl+C to abort): ")
        except EOFError:
            pass


class FirstResetReminderWrapper(gym.Wrapper):
    """Calls ``_remind_to_start_logging`` once, right after the FIRST ``reset()`` returns
    (i.e. after the reset motion, before the first policy/guide step moves the robot)."""

    def __init__(self, env, wait: bool):
        super().__init__(env)
        self._wait = wait
        self._reminded = False

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if not self._reminded:
            self._reminded = True
            _remind_to_start_logging(self._wait)
        return result


def _wrap_for_labeling(env, task):
    """mmt_online_rl.main()'s env_wrapper_fn hook (called with the RAW task env)."""
    base_policy_fn = getattr(task, "base_policy_fn", None)
    if base_policy_fn is None:
        raise SystemExit(
            f"{task.__name__} has no base_policy_fn -- the labeling phase uses the "
            f"jump-start guide and is only wired for the place tasks "
            f"(envs/mmt_online_rl_place_*_env.py::bang_bang_attractor_action).")
    if not 0.0 <= FLAGS.label_guide_prob <= 1.0:
        raise SystemExit(f"--label_guide_prob must be in [0, 1], got {FLAGS.label_guide_prob}")
    if FLAGS.label_reward == "none":
        env.reward_fn = None          # base env: reward 0.0, terminated False, nothing shown
    # Seeded so the guide's take-over pattern is reproducible under --seed (same
    # convention as mmt_online_rl_jumpstart.py).
    rng = np.random.default_rng(FLAGS.seed + 11)
    env = JumpStartActionWrapper(
        env, base_policy_fn, p0=FLAGS.label_guide_prob, decay_steps=_NEVER_DECAYS, rng=rng)
    env = NoClassifierTerminationWrapper(env)
    # Actor on a real robot only (the learner builds a fake env and never resets it).
    if FLAGS.actor and not getattr(env.unwrapped, "fake_env", False):
        env = FirstResetReminderWrapper(env, wait=FLAGS.label_wait_for_logging)
    return env


def _check_flags_and_run(argv):
    # Guard rails: a labeling run that silently starts training, or runs for a million
    # actor steps, is exactly the mistake this entry point exists to prevent.
    if FLAGS.actor and FLAGS["actor_max_steps"].using_default_value:
        raise SystemExit("Pass an explicit --actor_max_steps (e.g. 5000): the labeling "
                         "phase must stop on its own.")
    if FLAGS.learner:
        if FLAGS["training_starts"].using_default_value or FLAGS.training_starts <= FLAGS.actor_max_steps:
            raise SystemExit(
                "The labeling learner must NOT train: pass an explicit --training_starts "
                f"larger than --actor_max_steps ({FLAGS.actor_max_steps}), e.g. "
                f"--training_starts {max(FLAGS.actor_max_steps, 1) * 1000}.")
        FLAGS.stop_patience_episodes = 0   # never auto-stop on a (meaningless) success rate
    return train.main(
        argv, env_wrapper_fn=_wrap_for_labeling,
        # Same as the jump-start entry: the guide supplies the downward pull, so the
        # network's own initial-bias trick is redundant.
        policy_output_bias_init_override=None)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(_check_flags_and_run)
