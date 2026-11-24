#!/usr/bin/env bash
set -euo pipefail

# Use the car_assembly conda environment for the whole pipeline; deactivate on
# exit regardless of how the script ends (success, error, or an explicit quit).
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate car_assembly
trap 'conda deactivate' EXIT

# =============================================================================
# Interactive pipeline: download a fresh demo logset and render a video of the
# TRAINED MODEL's own predictions replayed over it, simulating the training
# loop's episode/reset state machine -- "what would training/eval actually
# show for this recording", not a labeling aid.
#
# Sibling of assembly_reward_demo_preprocessing.sh, sharing its stages 1-4
# (download -> rip -> merge) verbatim, but deliberately DIFFERENT after that:
#   * Stops at the RAW merged episode_NNN.npz -- does NOT run stage 5's
#     despike/segment-to-contact preprocessing. The trained checkpoint's
#     causal wrench high-pass runs online against raw, un-despiked wrench (see
#     InsertionGruPredictor's docstring), so the raw merged episode is the
#     faithful stand-in for what the model sees in production, not the
#     manually-segmented/despiked training clips.
#   * Does NOT generate a ground-truth-label video (generate_episode_videos.py)
#     or launch labeling (label_episodes.py) -- there is no ground truth here,
#     and that is not this pipeline's goal.
#   * Final stage instead runs generate_reward_replay_video.py: the trained
#     checkpoint's OWN sustained-success/reset logic (success_prob_threshold,
#     success_window, grace_period_seconds, episode_reset_wait_seconds --
#     all read from config/place_small_config.py, the SAME dataclass PlaceSmallEnv
#     itself is built from) replayed over the raw recording, rendered with
#     rewards/reward_render.py's render_frame -- the SAME overlay
#     tests/1test_success_reward.py --mode live and
#     tests/reward_viewer_while_learning.py draw live.
#
# The five stages (each one just drives an existing tool):
#   1. Show    logsets on the robot            -> show_log_list.sh
#   2. Download logsets to a local dir         -> download_logs_from_robot.sh
#   3. Rip     logsets into per-timestep npz   -> bazel //mmt/zebase/rippers:insertion_detection_behavior_npz_ripper
#   4. Merge   per-timestep npz -> episode npz -> mmt_zebase/.../merge_timesteps_to_episode.py
#   5. Render  reward-replay videos            -> rewards/place/generate_reward_replay_video.py
#
# Path flow (each dir is overridable via env or at the stage prompt) -- SAME
# RAW_DIR/RIP_DIR/RAW_EPISODES_DIR layout as assembly_reward_demo_preprocessing.sh,
# so re-running this for a DATE already processed by that script reuses its
# output instead of re-downloading/re-ripping (stages 1-4 can just be skipped
# at their gate):
#   robot:~/mmt_logs/logs/log_<DATE>*logset
#    -> RAW_DIR      = ~/nas-1/yan/<prefix>_logs/<DATE>       (logsets)
#        -> RIP_DIR      = ~/nas-1/yan/<prefix>_npzs/<DATE>   (ep*_t*.npz)
#            -> <DATA_DIR>/episodes/<DATE>/raw/            (episode_NNN.npz)   <- stage 4 out / stage 5 in
#                -> <DATA_DIR>/episodes/<DATE>/videos_reward_replay/          <- stage 5 out
#
# Environment overrides (all optional):
#   ROBOT_USER    robot SSH login                        (default "user")
#   ROBOT_HOST    robot hostname                         (default tzkm0004)
#   ZEBASE_ROOT   mmt_zebase workspace                   (auto-detected)
#   BAZEL         bazel launcher                         (auto-detected: bazelisk)
#   LOGS_ROOT     NAS root holding logsets per <DATE>     (default ~/nas-1/yan/<robot prefix>_logs)
#   NPZS_ROOT     NAS root holding ripped npz per <DATE>  (default ~/nas-1/yan/<robot prefix>_npzs)
#   RAW_DIR RIP_DIR VIDEO_DIR    override those derived directories
#   DATA_DIR      per-object data root                   (default: last used, else <repo>/data/place_small)
#   EPISODES_DIR  override the per-date episode ROOT (raw/ + videos_reward_replay/ live under it)
#   PYTHON        python launcher                        (default python3)
#   ARM_SIDE      arm that performs the insertion        (default right)
#   RIPPER_TARGET bazel ripper label                     (default insertion_detection_behavior_npz_ripper)
#   CHECKPOINT    checkpoint (.pt) to evaluate -- default: config/place_small_config.py's
#                 PlaceRewardConfig.checkpoint_path (the SAME checkpoint PlaceSmallEnv uses)
#   FPS           reward-replay video frame rate         (default 5, matches data rate)
#   RESET_WAIT_SECONDS  how long to suppress evaluation after a sustained success
#                       (the model is never queried during this window, matching
#                       real training's post-success back-off-then-recontact
#                       reset motion) -- default: config/place_small_config.py's
#                       PlaceResetConfig.episode_reset_wait_seconds (the SAME
#                       value PlaceSmallEnv._reset_robot() actually waits, per
#                       episode, on real hardware)
# =============================================================================

# ---------------------------------------------------------------------------
# Locations (this script lives in <repo>/src/ptr/utils)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"

# Place-task artifacts are isolated per object under data/place_<size>/
# (place_small, place_large, ...). Editable in the preamble; DATA_DIR env also works.
# Precedence: DATA_DIR env > the dir used last run (if it still exists) > place_small.
LAST_DATA_DIR_FILE="${XDG_STATE_HOME:-$HOME/.local/state}/ptr/last_place_data_dir"
DATA_DIR_NOTE=""
if [[ -z "${DATA_DIR:-}" && -f "$LAST_DATA_DIR_FILE" ]]; then
  last_data_dir="$(<"$LAST_DATA_DIR_FILE")"
  if [[ -d "$last_data_dir" ]]; then
    DATA_DIR="$last_data_dir"; DATA_DIR_NOTE="   (remembered from last run)"
  fi
fi
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/place_small}"
save_last_data_dir() {  # remember the chosen data dir for the next run
  mkdir -p -- "$(dirname -- "$LAST_DATA_DIR_FILE")" 2>/dev/null || return 0
  printf '%s\n' "$DATA_DIR" > "$LAST_DATA_DIR_FILE" 2>/dev/null || true
}

# The tools each stage drives.
SHOW_SCRIPT="$SCRIPT_DIR/show_log_list.sh"
DOWNLOAD_SCRIPT="$SCRIPT_DIR/download_logs_from_robot.sh"
REWARD_VIDEO_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/generate_reward_replay_video.py"

# ---------------------------------------------------------------------------
# mmt_zebase workspace (needed by the ripper at stage 3 and the merge tool at
# stage 4). Same auto-detection as download_logs_from_robot.sh /
# assembly_reward_demo_preprocessing.sh.
# ---------------------------------------------------------------------------
ZEBASE_ROOT="${ZEBASE_ROOT:-$HOME/dev/mmt/mmt_zebase}"
if [[ ! -d "$ZEBASE_ROOT" ]]; then
  for candidate in "$HOME/Documents/mmt_zebase" "$HOME/mmt_zebase"; do
    if [[ -d "$candidate" ]]; then ZEBASE_ROOT="$candidate"; break; fi
  done
fi
# Stage-3 ripper (bazel C++ target) and stage-4 merge tool both live in zebase.
RIPPER_TARGET="${RIPPER_TARGET:-insertion_detection_behavior_npz_ripper}"
RIPPER_LABEL="//mmt/zebase/rippers:${RIPPER_TARGET}"
MERGE_SCRIPT="$ZEBASE_ROOT/mmt/zebase/rippers/merge_timesteps_to_episode.py"

# Pick a bazel launcher (mmt_zebase pins a modern bazel via .bazeliskrc, so an
# old system `bazel` fails "run is only supported from within a workspace").
BAZEL="${BAZEL:-}"
if [[ -z "$BAZEL" ]]; then
  if command -v bazelisk >/dev/null 2>&1; then
    BAZEL="bazelisk"
  elif [[ -x "$HOME/bazelisk-linux-amd64" ]]; then
    BAZEL="$HOME/bazelisk-linux-amd64"
  else
    BAZEL="bazel"
  fi
fi

# ---------------------------------------------------------------------------
# Shared keys (defaults; edited interactively in the preamble / per stage)
# ---------------------------------------------------------------------------
ROBOT_USER="${ROBOT_USER:-user}"
ROBOT_HOST="${ROBOT_HOST:-tzkm0004}"
DATE="$(date +%F)"
COMMENT=""

ARM_SIDE="${ARM_SIDE:-right}"   # arm that performs the insertion (left|right)
FPS="${FPS:-5}"
CHECKPOINT="${CHECKPOINT:-}"
RESET_WAIT_SECONDS="${RESET_WAIT_SECONDS:-}"

# Sibling roots on the NAS: logsets live under <PREFIX>_logs/<DATE>, ripped npz under
# <PREFIX>_npzs/<DATE>, where PREFIX is the robot name without its trailing number
# (tzkm0004 -> tzkm, tzkmc0002 -> tzkmc). Each is a per-date subfolder. They follow
# ROBOT_HOST (recomputed in recompute_dirs) unless LOGS_ROOT / NPZS_ROOT are set.
LOGS_ROOT_OVERRIDE="${LOGS_ROOT:-}"
NPZS_ROOT_OVERRIDE="${NPZS_ROOT:-}"

# Remember env-provided directory overrides so recompute_dirs() won't clobber them.
RAW_DIR_OVERRIDE="${RAW_DIR:-}"
RIP_DIR_OVERRIDE="${RIP_DIR:-}"
EPISODES_DIR_OVERRIDE="${EPISODES_DIR:-}"
VIDEO_DIR_OVERRIDE="${VIDEO_DIR:-}"

recompute_dirs() {
  local robot_prefix="${ROBOT_HOST%%[0-9]*}"
  LOGS_ROOT="${LOGS_ROOT_OVERRIDE:-$HOME/nas-1/yan/${robot_prefix}_logs}"
  NPZS_ROOT="${NPZS_ROOT_OVERRIDE:-$HOME/nas-1/yan/${robot_prefix}_npzs}"
  RAW_DIR="${RAW_DIR_OVERRIDE:-$LOGS_ROOT/$DATE}"
  RIP_DIR="${RIP_DIR_OVERRIDE:-$NPZS_ROOT/$DATE}"
  # SAME layout as assembly_reward_demo_preprocessing.sh's raw/ -- reused, not
  # duplicated, if that script already processed this DATE.
  EPISODE_ROOT="${EPISODES_DIR_OVERRIDE:-$DATA_DIR/episodes/$DATE}"
  RAW_EPISODES_DIR="$EPISODE_ROOT/raw"
  VIDEO_DIR="${VIDEO_DIR_OVERRIDE:-$EPISODE_ROOT/videos_reward_replay}"
}
recompute_dirs

# ---------------------------------------------------------------------------
# Interaction helpers (same as assembly_reward_demo_preprocessing.sh)
# ---------------------------------------------------------------------------
banner() {  # $1 = title
  echo
  echo "════════════════════════════════════════════════════════════════"
  echo "  $1"
  echo "════════════════════════════════════════════════════════════════"
}

ask_var() {  # $1 = var name, $2 = label  (current value pre-filled; Tab completes paths)
  local cur="${!1}" reply
  if [[ -t 0 ]]; then
    # readline: edit the pre-filled value in place; Enter keeps it, clearing it blanks it.
    read -e -r -i "$cur" -p "    ${2}: " reply
    printf -v "$1" '%s' "$reply"
  else
    read -r -p "    ${2} [${cur}]: " reply
    # `if`, not "[[ -n ]] && printf": under set -e the latter aborts the script on blank input.
    if [[ -n "$reply" ]]; then printf -v "$1" '%s' "$reply"; fi
  fi
}

yesno() {  # $1 = prompt, $2 = default (Y/N) -> return 0 = yes
  local reply def="${2:-N}" hint
  [[ "$def" == "Y" ]] && hint="[Y/n]" || hint="[y/N]"
  read -r -p "  ${1} ${hint}: " reply
  reply="${reply:-$def}"
  case "$reply" in y|Y) return 0 ;; *) return 1 ;; esac
}

# Parameters editable at the current stage, as "VAR|label" entries. Set it right
# before gate / maybe_edit; pressing `e` there edits ONLY the entries you name, so
# nothing has to be re-typed just to keep a value.
EDIT_SPEC=()

edit_params() {  # edit chosen EDIT_SPEC entries; blank line = done
  local reply entry var label i idx val
  while true; do
    echo "    Parameters:"
    i=1
    for entry in "${EDIT_SPEC[@]}"; do
      var="${entry%%|*}"; label="${entry#*|}"
      printf "      [%d] %-40s %s\n" "$i" "$label" "${!var:-<blank>}"
      i=$((i + 1))
    done
    local prompt="    change: 'N value', 'N=value', 'VAR=value', or 'N' to be asked; Tab completes paths (blank = done): "
    if [[ -t 0 ]]; then read -e -r -p "$prompt" reply; else read -r -p "$prompt" reply; fi
    [[ -z "$reply" ]] && return 0
    var=""; val=""
    if [[ "$reply" =~ ^([0-9]+)$ ]]; then
      idx="${BASH_REMATCH[1]}"
      entry="${EDIT_SPEC[$((idx - 1))]:-}"
      if (( idx >= 1 )) && [[ -n "$entry" ]]; then ask_var "${entry%%|*}" "${entry#*|}"; continue; fi
    elif [[ "$reply" =~ ^([0-9]+)([[:space:]]*=[[:space:]]*|[[:space:]]+)(.*)$ ]]; then
      idx="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[3]}"
      entry="${EDIT_SPEC[$((idx - 1))]:-}"
      if (( idx >= 1 )) && [[ -n "$entry" ]]; then var="${entry%%|*}"; fi
    elif [[ "$reply" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      for entry in "${EDIT_SPEC[@]}"; do
        if [[ "${entry%%|*}" == "${BASH_REMATCH[1]}" ]]; then var="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"; fi
      done
    fi
    if [[ -z "$var" ]]; then
      echo "    (not understood, or not editable at this stage)"
      continue
    fi
    if [[ "$val" == "~"* ]]; then val="$HOME${val#\~}"; fi
    printf -v "$var" '%s' "$val"
  done
}

maybe_edit() {  # optional edit of EDIT_SPEC before moving on (no run/skip choice)
  local reply
  read -r -p "  -> [Enter]=continue  e=edit: " reply
  case "$reply" in e|E) edit_params ;; esac
}

# VARs holding INPUT dirs the next stage needs to exist; set right before gate and
# cleared by it. Running with one missing re-prompts (so `e` can fix it) instead of
# letting the stage's tool fail and end the whole pipeline.
GATE_NEEDS=()

inputs_missing() {  # 0 = at least one needed dir is missing (message printed)
  local var missing=1
  for var in "${GATE_NEEDS[@]}"; do
    if [[ ! -d "${!var}" ]]; then
      echo "  ERROR: ${var} not found: ${!var}" >&2
      missing=0
    fi
  done
  return "$missing"
}

gate() {  # $1 = default action (run|skip, default run) -> 0 = run, 1 = skip; exits on quit
  local def="${1:-run}" reply
  while true; do
    read -r -p "  -> [Enter]=${def}  r=run  e=edit  s=skip  q=quit: " reply
    reply="${reply:-$def}"
    case "$reply" in
      run|r|R)
        if inputs_missing; then
          echo "  Press e to fix the path (Tab completes), or s to skip this stage." >&2
          continue
        fi
        GATE_NEEDS=(); return 0 ;;
      skip|s|S) echo "  (skipped)"; GATE_NEEDS=(); return 1 ;;
      e|E)
        if (( ${#EDIT_SPEC[@]} )); then
          edit_params
        else
          echo "    (nothing to edit at this stage)"
        fi ;;
      q|Q)      echo "  Aborted."; exit 0 ;;
      *)        echo "  (unrecognized; enter r, e, s or q)" ;;
    esac
  done
}

require_file() {  # warn (don't hard-fail) if a driven tool is missing
  [[ -f "$1" ]] || echo "  WARNING: not found: $1" >&2
}

next_episode_num() {  # $1 = dir; echo (max epNNNN index in ep*_t*.npz) + 1, else 0
  local dir="$1" max=-1 n
  shopt -s nullglob
  for f in "$dir"/ep[0-9][0-9][0-9][0-9]_t*.npz; do
    n=$(basename "$f"); n="${n#ep}"; n="${n%%_*}"; n=$((10#$n))
    (( n > max )) && max=$n
  done
  shopt -u nullglob
  echo $((max + 1))
}

# ---------------------------------------------------------------------------
# Preamble: set the shared keys once, then derive all directories.
# ---------------------------------------------------------------------------
banner "Reward-replay video pipeline (raw demo -> trained-model prediction video)"
echo "  PROJECT_ROOT : $PROJECT_ROOT"
echo "  DATA_DIR     : $DATA_DIR${DATA_DIR_NOTE}"
echo "  ZEBASE_ROOT  : $ZEBASE_ROOT"
echo
echo "  ROBOT_HOST   : $ROBOT_HOST   (user: $ROBOT_USER)"
echo "  DATE         : $DATE"
echo "  COMMENT      : ${COMMENT:-<none>}"
EDIT_SPEC=( "DATA_DIR|data dir (data/place_small, place_large, ...)"
            "ROBOT_HOST|robot host"
            "DATE|date (YYYY-MM-DD)"
            "COMMENT|comment filter (blank = all)" )
maybe_edit
recompute_dirs
save_last_data_dir
echo
echo "  Derived directories:"
echo "    RAW_DIR          : $RAW_DIR       (logsets)"
echo "    RIP_DIR          : $RIP_DIR       (ep*_t*.npz)"
echo "    RAW_EPISODES_DIR : $RAW_EPISODES_DIR   (merged episode_NNN.npz -- RAW, unsegmented)"
echo "    VIDEO_DIR        : $VIDEO_DIR"

# ===========================================================================
# Stage 1 - Show logsets on the robot
# ===========================================================================
banner "Stage 1/5 · Show logsets on the robot"
require_file "$SHOW_SCRIPT"
echo "  Lists  : ${ROBOT_USER}@${ROBOT_HOST}:~/mmt_logs/logs/log_${DATE}*logset"
echo "  Filter : DATE=${DATE}  COMMENT=${COMMENT:-<none>}"
EDIT_SPEC=()
if gate; then
  bash "$SHOW_SCRIPT" "$ROBOT_HOST" "$DATE" "$COMMENT" || \
    echo "  (show_log_list.sh returned non-zero; continuing)"
fi

# ===========================================================================
# Stage 2 - Download the matched logsets locally
# ===========================================================================
banner "Stage 2/5 · Download logsets"
require_file "$DOWNLOAD_SCRIPT"
echo "  From : ${ROBOT_USER}@${ROBOT_HOST}  (DATE=${DATE}, COMMENT=${COMMENT:-<none>})"
echo "  Into : $RAW_DIR"
EDIT_SPEC=( "RAW_DIR|local logset dir" )
if gate; then
  ROBOT_USER="$ROBOT_USER" ZEBASE_ROOT="$ZEBASE_ROOT" \
    bash "$DOWNLOAD_SCRIPT" "$ROBOT_HOST" "$DATE" "$COMMENT" "$RAW_DIR"
fi

# ===========================================================================
# Stage 3 - Rip logsets into per-timestep npz (gripper-segmented episodes)
#   Same as assembly_reward_demo_preprocessing.sh's stage 3: the ripper takes
#   ONE data_log at a time, so we loop over each logset and thread
#   --starting_episode across logs to avoid ep* collisions.
# ===========================================================================
banner "Stage 3/5 · Rip logsets -> per-timestep npz"
echo "  Ripper       : $RIPPER_LABEL"
echo "  Bazel        : $BAZEL   (in $ZEBASE_ROOT)"
echo "  Arm side     : $ARM_SIDE"
echo "  Logsets from : $RAW_DIR/*.logset"
echo "  npz into     : $RIP_DIR   (ep*_t*.npz)"
EDIT_SPEC=( "ARM_SIDE|arm side that does the insertion (left|right)"
            "RAW_DIR|logset source dir"
            "RIP_DIR|per-timestep npz dest dir" )
GATE_NEEDS=( RAW_DIR )
if gate; then
  mkdir -p -- "$RIP_DIR"
  if compgen -G "$RIP_DIR/ep*_t*.npz" >/dev/null && \
     ! yesno "$RIP_DIR already has ep*_t*.npz; keep and append?" N; then
    rm -f -- "$RIP_DIR"/ep*_t*.npz
  fi
  shopt -s nullglob
  logsets=( "$RAW_DIR"/*.logset )
  shopt -u nullglob
  if (( ${#logsets[@]} == 0 )); then
    echo "  No *.logset found in $RAW_DIR — did stage 2 run?"
  else
    echo "  Ripping ${#logsets[@]} logset(s) from inside $ZEBASE_ROOT ..."
    for logset in "${logsets[@]}"; do
      data_log="${logset%.logset}"   # strip .logset -> log_*.mmt base
      ep=$(next_episode_num "$RIP_DIR")
      echo "  -> $(basename "$data_log")  (starting_episode=$ep)"
      ( cd "$ZEBASE_ROOT" && \
        "$BAZEL" run "$RIPPER_LABEL" -- \
          --output_dir "$RIP_DIR" \
          --arm_side "$ARM_SIDE" \
          --starting_episode "$ep" \
          "$data_log" )
    done
    if ! compgen -G "$RIP_DIR/ep*_t*.npz" >/dev/null; then
      echo "  ERROR: the ripper produced no timestep NPZ files." >&2
      echo "  Check the selected ARM_SIDE and confirm the gripper closes below" >&2
      echo "  the ripper's episode threshold during the demonstration." >&2
      exit 1
    fi
  fi
fi

# ===========================================================================
# Stage 4 - Merge per-timestep npz into one episode_NNN.npz per episode (RAW)
# ===========================================================================
banner "Stage 4/5 · Merge timesteps -> episode_NNN.npz (raw, unsegmented)"
require_file "$MERGE_SCRIPT"
echo "  From : $RIP_DIR   (ep*_t*.npz)"
echo "  Into : $RAW_EPISODES_DIR   (episode_NNN.npz)"
EDIT_SPEC=( "RIP_DIR|per-timestep npz source dir"
            "RAW_EPISODES_DIR|merged episode dir (raw/)" )
GATE_NEEDS=( RIP_DIR )
if gate; then
  if ! compgen -G "$RIP_DIR/ep*_t*.npz" >/dev/null; then
    echo "  ERROR: no ep*_t*.npz files found in $RIP_DIR; run stage 3 first." >&2
    exit 1
  fi
  mkdir -p -- "$RAW_EPISODES_DIR"
  "$PYTHON" "$MERGE_SCRIPT" "$RIP_DIR" --output "$RAW_EPISODES_DIR"
fi

# ===========================================================================
# Stage 5 - Render reward-replay videos (trained model's own predictions,
#   training's episode/reset state machine simulated over the raw recording)
# ===========================================================================
banner "Stage 5/5 · Render reward-replay videos"
require_file "$REWARD_VIDEO_SCRIPT"
# The reward config (checkpoint, thresholds, reset wait) follows the data dir:
# data/place_large -> config/place_large_config.py, etc. (place_small if unrecognized).
REPLAY_TASK="$(basename -- "$DATA_DIR")"
case "$REPLAY_TASK" in
  place_small|place_middle|place_large) ;;
  *) REPLAY_TASK="place_small" ;;
esac
echo "  Reward cfg   : config/${REPLAY_TASK}_config.py   (from DATA_DIR=$(basename -- "$DATA_DIR"))"
echo "  Episodes : $RAW_EPISODES_DIR/episode_*.npz   (RAW, not *_clean_contact.npz)"
echo "  Videos   : $VIDEO_DIR   (fps=$FPS)"

if [[ -z "$CHECKPOINT" ]]; then
  # Suggest config/<task>_config.py's PlaceRewardConfig.checkpoint_path -- the
  # SAME checkpoint that task's env itself is built from -- read from there (not
  # hardcoded here) so it can't drift. Deliberately NOT "newest model_final.pt
  # on disk" (assembly_reward_train_eval.sh's convention, apt right after that
  # script just trained a model): DATA_DIR/runs/ also holds unrelated
  # checkpoints (e.g. contact_state_tcn_* contact-encoder warm-starts) that
  # heuristic can't tell apart from the actual place-reward checkpoint.
  SUGGESTED="$(cd "$PROJECT_ROOT" && uv run python -c \
    "from src.ptr.config import ${REPLAY_TASK}_config as place_config; print(place_config.DEFAULT.checkpoint_path or '')" \
    2>/dev/null)"
  if [[ -n "$SUGGESTED" ]]; then
    echo "  Suggested checkpoint (${REPLAY_TASK}_config.py's PlaceRewardConfig.checkpoint_path):"
    echo "    $SUGGESTED"
    if yesno "Use this checkpoint?" Y; then
      CHECKPOINT="$SUGGESTED"
    fi
  fi
fi
if [[ -z "$CHECKPOINT" ]]; then
  echo "  No checkpoint selected -- generate_reward_replay_video.py will fall back"
  echo "  to config/${REPLAY_TASK}_config.py's PlaceRewardConfig.checkpoint_path default."
fi

if [[ -n "$RESET_WAIT_SECONDS" ]]; then
  echo "  Reset wait   : ${RESET_WAIT_SECONDS}s (override -- evaluation suppressed this long"
  echo "                 after a sustained success, mirroring the real reset motion)"
else
  echo "  Reset wait   : (default) config/${REPLAY_TASK}_config.py's"
  echo "                 PlaceResetConfig.episode_reset_wait_seconds"
fi
EDIT_SPEC=( "REPLAY_TASK|reward cfg object (place_small|place_middle|place_large)"
            "CHECKPOINT|checkpoint .pt (blank = <task>_config.py default)"
            "RAW_EPISODES_DIR|raw episode dir"
            "VIDEO_DIR|video output dir"
            "FPS|frames per second"
            "RESET_WAIT_SECONDS|reset-wait seconds (blank = config default)" )

GATE_NEEDS=( RAW_EPISODES_DIR )
if gate; then
  if ! compgen -G "$RAW_EPISODES_DIR/episode_*.npz" >/dev/null; then
    echo "  ERROR: no episode_*.npz found in $RAW_EPISODES_DIR; run stage 4 first." >&2
    exit 1
  fi
  mkdir -p -- "$VIDEO_DIR"
  cmd=( uv run python "$REWARD_VIDEO_SCRIPT"
        --input "$RAW_EPISODES_DIR"/episode_*.npz
        --output-dir "$VIDEO_DIR"
        --task "$REPLAY_TASK"
        --fps "$FPS" )
  # NOT "[[ -n "$VAR" ]] && cmd+=(...)" -- under set -e that idiom's own exit
  # status is the `[[ ]]`'s when VAR is blank (cmd+=() never runs), which
  # aborts the whole script (same landmine ask_var's old body had).
  if [[ -n "$CHECKPOINT" ]]; then
    cmd+=( --checkpoint "$CHECKPOINT" )
  fi
  if [[ -n "$RESET_WAIT_SECONDS" ]]; then
    cmd+=( --reset-wait-seconds "$RESET_WAIT_SECONDS" )
  fi
  ( cd "$PROJECT_ROOT" && "${cmd[@]}" )
  echo "  Videos written to: $VIDEO_DIR"
fi

banner "Pipeline complete"
echo "  Raw episodes    : $RAW_EPISODES_DIR"
echo "  Reward videos   : $VIDEO_DIR"
