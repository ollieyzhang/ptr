#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Reward-LABELING phase launcher (run on the ROBOT PC).
#
# Collects robot data for (re)training the success classifier, with the jump-start
# actor/learner setup but NO policy training -- see
# src/ptr/training/mmt_online_rl_reward_labeling.py for the full rationale. In short:
# the guide policy (+ your teleop) drives the robot for --steps actor steps, episodes
# never end on the classifier, the learner only stores the transitions (both buffers
# are saved after every episode) and exits when the actor is done.
#
# The data you actually want comes from the mmt_zebase LOG, not from the buffers:
#   1. Start the logger and tick "keyboard_labeling" in the visualizer's Logger window
#      (this script reminds you and waits), then HOLD SPACE whenever the part is truly
#      seated -- during guide rollouts and your own teleop.
#   2. After the phase: download the log, rip / merge / preprocess / review it with
#      src/ptr/utils/assembly_reward_demo_preprocessing.sh, retrain the classifier with
#      src/ptr/utils/assembly_reward_train_eval.sh ([2] train-final), point
#      config/place_<size>_config.py at the new checkpoint, evaluate it on the robot
#      (reward viewer / 1test_success_reward.py), and repeat this phase if the
#      classifier is still not stable. THEN start the real run from an empty buffer.
#   The buffers saved here hold the OLD classifier's rewards: do not train a policy on them.
#
# Usage:
#   src/ptr/utils/reward_labeling_phase.sh --robot tzkmc0003 [options]
# Options (env var of the same name in CAPS also works):
#   --robot NAME        robot profile in src/ptr/config/robots.yaml          (REQUIRED)
#   --task NAME         place_small | place_middle | place_large             (place_large)
#   --steps N           actor steps in the phase                             (5000)
#   --guide-prob P      constant probability the guide takes over a step     (0.8)
#   --reward MODE       current | none  (keep or switch off the classifier)  (current)
#   --run-name NAME     output folder name under src/ptr/training/outputs/
#                       (default <task>_labeling_<YYYYMMDD>r<N>, N auto-increments)
#   --seed N                                                                 (42)
#   --learner-ip IP     where the learner listens (actor connects here)      (localhost)
#   --no-logging-prompt don't pause for Enter at the in-run logging reminder (see below)
#   --yes               skip the pre-flight confirmation
#   --dry-run           print the run folder and both commands, do nothing
#
# 5000 steps at 5 Hz is ~17 min of control time, ~20 min with resets (100-step episodes).
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
OUT_ROOT="$PROJECT_ROOT/src/ptr/training/outputs"
ENTRY="src/ptr/training/mmt_online_rl_reward_labeling.py"

ROBOT="${ROBOT:-}"
TASK="${TASK:-place_large}"
STEPS="${STEPS:-5000}"
GUIDE_PROB="${GUIDE_PROB:-0.8}"
REWARD="${REWARD:-current}"
RUN_NAME="${RUN_NAME:-}"
SEED="${SEED:-42}"
LEARNER_IP="${LEARNER_IP:-localhost}"
ASSUME_YES=0
DRY_RUN=0
LOGGING_PROMPT=1

usage() { sed -n '/^# Usage:/,/^# 5000 steps/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --robot)      ROBOT="$2"; shift 2 ;;
    --task)       TASK="$2"; shift 2 ;;
    --steps)      STEPS="$2"; shift 2 ;;
    --guide-prob) GUIDE_PROB="$2"; shift 2 ;;
    --reward)     REWARD="$2"; shift 2 ;;
    --run-name)   RUN_NAME="$2"; shift 2 ;;
    --seed)       SEED="$2"; shift 2 ;;
    --learner-ip) LEARNER_IP="$2"; shift 2 ;;
    --no-logging-prompt) LOGGING_PROMPT=0; shift ;;
    --yes|-y)     ASSUME_YES=1; shift ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# --- validate ----------------------------------------------------------------
if [[ -z "$ROBOT" ]]; then
  echo "ERROR: --robot is required (robots.yaml's default_robot is the REAL robot tzkm0004;" >&2
  echo "       always name the robot you are on, e.g. --robot tzkmc0003)." >&2
  exit 2
fi
case "$TASK" in place_small|place_middle|place_large) ;; *)
  echo "ERROR: --task must be place_small, place_middle or place_large (got '$TASK')." >&2; exit 2 ;;
esac
case "$REWARD" in current|none) ;; *)
  echo "ERROR: --reward must be 'current' or 'none' (got '$REWARD')." >&2; exit 2 ;;
esac
[[ "$STEPS" =~ ^[0-9]+$ && "$STEPS" -gt 0 ]] || { echo "ERROR: --steps must be a positive integer." >&2; exit 2; }
[[ "$GUIDE_PROB" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || { echo "ERROR: --guide-prob must be in [0, 1]." >&2; exit 2; }

# --- run folder: place_large_labeling_<date>r<N> (starts with <task>_, N auto-increments) ---
if [[ -z "$RUN_NAME" ]]; then
  stamp="$(date +%Y%m%d)"; n=1
  while [[ -e "$OUT_ROOT/${TASK}_labeling_${stamp}r${n}" ]]; do n=$((n + 1)); done
  RUN_NAME="${TASK}_labeling_${stamp}r${n}"
fi
RUN_DIR="$OUT_ROOT/$RUN_NAME"
if [[ "$DRY_RUN" -eq 0 && -e "$RUN_DIR" ]]; then
  echo "ERROR: $RUN_DIR already exists -- pick another --run-name (a fresh folder per round)." >&2
  exit 2
fi

# The learner must never train: training_starts far above the actor's step budget.
TRAINING_STARTS=$((STEPS * 1000))

LEARNER_CMD=(uv run python "$ENTRY" --learner
  --task "$TASK" --checkpoint_path "$RUN_DIR" --seed "$SEED"
  --training_starts "$TRAINING_STARTS" --actor_max_steps "$STEPS"
  --stop_patience_episodes 0
  --label_guide_prob "$GUIDE_PROB" --label_reward "$REWARD")
ACTOR_CMD=(uv run python "$ENTRY" --actor --ip "$LEARNER_IP"
  --task "$TASK" --robot "$ROBOT" --checkpoint_path "$RUN_DIR" --seed "$SEED"
  --actor_max_steps "$STEPS" --random_steps "$STEPS"
  --label_guide_prob "$GUIDE_PROB" --label_reward "$REWARD")
[[ "$LOGGING_PROMPT" -eq 1 ]] || ACTOR_CMD+=(--nolabel_wait_for_logging)

echo "════════════════════════════════════════════════════════════════"
echo "  Reward-labeling phase"
echo "════════════════════════════════════════════════════════════════"
echo "  task / robot : $TASK / $ROBOT"
echo "  steps        : $STEPS actor steps   (guide prob $GUIDE_PROB, constant; reward: $REWARD)"
echo "  run folder   : $RUN_DIR"
echo "  learner      : ${LEARNER_CMD[*]}"
echo "  actor        : ${ACTOR_CMD[*]}"
if [[ "$DRY_RUN" -eq 1 ]]; then echo "  (dry run -- nothing started)"; exit 0; fi

# --- pre-flight checklist -------------------------------------------------------
cat <<'EOF'

  BEFORE continuing, on the robot:
    [ ] mmt_zebase is up with the build that has keyboard_labeling (visualizer Logger window)
    [ ] (you will be reminded again AFTER the first reset, before the robot moves under the
        guide, and the actor waits for Enter there: start the log + tick "keyboard_labeling"
        in the visualizer Logger window at that point at the latest)
    [ ] The part is engaged in the gripper; the arm area is clear; e-stop in reach
    [ ] You will be asked to TARE the F/T sensor (gripper unloaded) -- type 'yes' when done
  DURING the phase: HOLD SPACE only while the part is truly seated (guide rollouts and
  your own teleop interventions). Keep the visualizer window focused.
EOF
if [[ "$ASSUME_YES" -eq 0 ]]; then
  read -r -p "  Start now? [y/N]: " reply
  [[ "$reply" == "y" || "$reply" == "Y" ]] || { echo "  Aborted."; exit 0; }
fi

mkdir -p -- "$RUN_DIR"
cd "$PROJECT_ROOT"

# --- learner in the background, actor in the foreground (it needs your terminal) ---------
LEARNER_PID=""
cleanup() {
  if [[ -n "$LEARNER_PID" ]] && kill -0 "$LEARNER_PID" 2>/dev/null; then
    echo "  stopping the learner (pid $LEARNER_PID) ..."
    kill "$LEARNER_PID" 2>/dev/null || true
    wait "$LEARNER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

LEARNER_LOG="$RUN_DIR/learner_stdout.log"
echo "  starting the learner (log: $LEARNER_LOG) ..."
"${LEARNER_CMD[@]}" > "$LEARNER_LOG" 2>&1 &
LEARNER_PID=$!

# Wait until the learner is serving (JAX start-up can take a while), or died.
ready=0
for _ in $(seq 1 120); do
  if ! kill -0 "$LEARNER_PID" 2>/dev/null; then
    echo "ERROR: the learner exited early. Last lines of $LEARNER_LOG:" >&2
    tail -n 15 "$LEARNER_LOG" >&2
    LEARNER_PID=""; exit 1
  fi
  if grep -q "filling replay buffer\|starting learner loop" "$LEARNER_LOG" 2>/dev/null; then ready=1; break; fi
  sleep 2
done
[[ "$ready" -eq 1 ]] || { echo "ERROR: the learner did not become ready in 240 s ($LEARNER_LOG)." >&2; exit 1; }
echo "  learner ready. Starting the actor (TARE the F/T sensor when asked)."

actor_rc=0
"${ACTOR_CMD[@]}" || actor_rc=$?
echo "  actor finished (exit code $actor_rc)."

# --- the learner saves both buffers once more on 'actor-done' and exits; give it time ----
for _ in $(seq 1 60); do
  kill -0 "$LEARNER_PID" 2>/dev/null || { LEARNER_PID=""; break; }
  sleep 2
done
if [[ -n "$LEARNER_PID" ]]; then
  echo "  WARNING: the learner did not exit within 120 s after the actor finished; stopping it."
fi

echo
echo "════════════════════════════════════════════════════════════════"
echo "  Phase finished. Run folder: $RUN_DIR"
ls -lh "$RUN_DIR"/replay_buffer.pkl "$RUN_DIR"/demo_buffer.pkl 2>/dev/null | awk '{print "    " $5 "  " $9}' || true
echo "  Next: stop the logger, download the log, then rip / label / retrain the classifier"
echo "        (assembly_reward_demo_preprocessing.sh, assembly_reward_train_eval.sh)."
echo "  The buffers above hold the OLD classifier's rewards -- do not train a policy on them."
echo "════════════════════════════════════════════════════════════════"
exit "$actor_rc"
