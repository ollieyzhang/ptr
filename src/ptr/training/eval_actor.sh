#!/bin/bash
# Robot-PC launcher for evaluating a trained online-RL checkpoint: starts the
# two live debug viewers (pose/action + reward -- see
# tests/pose_action_viewer_while_learning.py and
# tests/reward_viewer_while_learning.py) in the background, THEN runs
# mmt_online_rl_eval.py (or mmt_online_rl_residual_eval.py -- see
# --eval_script) in the foreground. Unlike run_actor.sh, eval is a SINGLE
# self-contained process -- no learner, no --ip, no agentlace at all (see
# mmt_online_rl_eval.py's own module docstring) -- so this is the only thing
# you need to run, on the robot PC, to watch an eval rollout live.
#
# Pose/action publishing (visualize_pose_action) and reward publishing
# (--visualize_reward) are BOTH ON by default in PlaceSmallEnv/make_env -- the two
# viewers just need to be running to show them; no extra flags required.
#
# On exit (Ctrl+C, or the eval process finishing on its own after
# --episodes), both viewers are stopped together (see the trap below) --
# nothing is left running in the background after this script ends.
#
# Usage:
#   ./eval_actor.sh <checkpoint_path, relative to repo root> --task TASK --robot ROBOT [options] -- [extra --eval flags]
#
# Options:
#   --eval_script PATH     Which eval entry point to run (default:
#                           src/ptr/training/mmt_online_rl_eval.py -- pass
#                           src/ptr/training/mmt_online_rl_residual_eval.py
#                           instead for a checkpoint trained by
#                           mmt_online_rl_residual.py -- restoring a residual
#                           checkpoint with the WRONG one won't error, it'll
#                           just silently execute the wrong behavior, see
#                           mmt_online_rl_eval.py's own module docstring).
#   --no_viewers            Skip both live viewers (e.g. no display available).
#   --gains_tag TAG         mmt_zebase git tag the controller-gains check compares the checkout with
#                           (exported as PTR_ZEBASE_GAINS_TAG; default: unset = the task config's own tag).
#
# Examples:
#   # plain place_small checkpoint, real robot, default 10 deterministic episodes
#   ./eval_actor.sh src/ptr/training/outputs/place_small_v6 --task place_small --robot tzkm0004
#
#   # residual place_small checkpoint's best_checkpoint/, real robot, 20 episodes
#   ./eval_actor.sh src/ptr/training/outputs/place_small_residual_20260923v8.1/best_checkpoint \
#       --task place_small --robot tzkm0004 \
#       --eval_script src/ptr/training/mmt_online_rl_residual_eval.py -- --episodes 20
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <checkpoint_path relative to repo root> --task TASK --robot ROBOT [options] -- [extra --eval flags]" >&2
    exit 1
fi

CKPT_REL="$1"; shift

EVAL_SCRIPT="src/ptr/training/mmt_online_rl_eval.py"
TASK=""
ROBOT=""
DO_VIEWERS=true
GAINS_TAG=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --eval_script) EVAL_SCRIPT="$2"; shift 2 ;;
        --task) TASK="$2"; shift 2 ;;
        --robot) ROBOT="$2"; shift 2 ;;
        --no_viewers) DO_VIEWERS=false; shift ;;
        --gains_tag) GAINS_TAG="$2"; shift 2 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$TASK" ] || [ -z "$ROBOT" ]; then
    echo "Both --task and --robot are required." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
# CKPT_REL is meant to be repo-relative (matching run_actor.sh/run_learner.sh's
# own convention), but handle an absolute path too rather than silently
# double-concatenating into something wrong.
if [[ "$CKPT_REL" = /* ]]; then
    LOCAL_DIR="$CKPT_REL"
else
    LOCAL_DIR="$REPO_ROOT/$CKPT_REL"
fi

echo "[eval_actor] repo root       -> $REPO_ROOT"
echo "[eval_actor] checkpoint_path -> $LOCAL_DIR"
echo "[eval_actor] eval script     -> $EVAL_SCRIPT"
echo "[eval_actor] task=$TASK  robot=$ROBOT"

PIDS=()
CLEANED_UP=false
cleanup() {
    $CLEANED_UP && return
    CLEANED_UP=true
    echo ""
    echo "[eval_actor] stopping background viewers..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Pose/action viewer (background, own window) -- place-only today (see its
#    own docstring: hardcoded default address matches PlaceSmallEnv specifically).
# 2. Reward viewer (background, own window) -- needs --task to pick the right
#    success_prob_threshold for its probability bar's green/red split.
if $DO_VIEWERS; then
    POSE_VIEWER_TASK_ARGS=()
    case "$TASK" in   # the pose viewer draws the task's own safety box (its --task choices)
        place_small|place_middle_cam|place_large_cam) POSE_VIEWER_TASK_ARGS=(--task "$TASK") ;;
    esac
    uv run python src/ptr/tests/pose_action_viewer_while_learning.py "${POSE_VIEWER_TASK_ARGS[@]}" &
    PIDS+=($!)
    echo "[eval_actor] pose/action viewer started (pid $!)"

    uv run python src/ptr/tests/reward_viewer_while_learning.py --task "$TASK" &
    PIDS+=($!)
    echo "[eval_actor] reward viewer started (pid $!)"
fi

# 3. Eval process (FOREGROUND) -- this script blocks here; Ctrl+C (or the
#    eval process finishing on its own after --episodes) triggers the trap
#    above, stopping both viewers too.
if [ -n "$GAINS_TAG" ]; then
    export PTR_ZEBASE_GAINS_TAG="$GAINS_TAG"
    echo "[eval_actor] gains tag       -> $GAINS_TAG"
fi
echo "[eval_actor] starting eval..."
uv run python "$EVAL_SCRIPT" --task "$TASK" --robot "$ROBOT" \
    --checkpoint_path "$CKPT_REL" "${EXTRA_ARGS[@]}"
