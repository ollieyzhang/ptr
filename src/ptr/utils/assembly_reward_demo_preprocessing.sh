#!/usr/bin/env bash
set -euo pipefail

# Use the car_assembly conda environment for the whole pipeline; deactivate on
# exit regardless of how the script ends (success, error, or an explicit quit).
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate car_assembly
trap 'conda deactivate' EXIT

# =============================================================================
# Interactive demonstration checking / downloading / preprocessing pipeline for
# the assembly-reward success classifier.
#
# Runs LINEAR with a gate before every stage: each stage prints its resolved
# paths/parameters, then asks
#   [Enter]=run  e=edit  s=skip  q=quit
# so a normal run is "hit Enter seven times". `e` lists that stage's parameters and
# changes only the ones you name ('3 5.0' or 'FORCE_THR=5.0'); the rest keep their
# values, so nothing is re-typed just to confirm it. Any stage can also be skipped.
#
# The seven stages (each one just drives an existing tool):
#   1. Show    logsets on the robot            -> show_log_list.sh
#   2. Download logsets to a local dir         -> download_logs_from_robot.sh
#   3. Rip     logsets into per-timestep npz   -> bazel //mmt/zebase/rippers:insertion_detection_behavior_npz_ripper
#   4. Merge   per-timestep npz -> episode npz -> mmt_zebase/.../merge_timesteps_to_episode.py
#              (USE_WRIST_CAMERAS=1: rewards/place/sync_cameras.py instead -- merges AND
#               attaches the wrist cameras, timestamp-synchronized, and SPLITS an episode,
#               printing a red message, wherever a static camera (head / left wrist) moves)
#   5. Preprocess (despike + segment to contact, drop no-force/vel segments)
#                                              -> rewards/place/assembly_demo_npz_preprocess.py
#   6. (optional) Generate labeling videos     -> rewards/place/generate_episode_videos.py
#              (all cameras the clip has, side by side; a clip whose raw episode already has
#               holes_<episode>.npz instead goes to clip_episode_video.py --dataset-clips: the
#               cameras + ground-truth hole A / hole B / whole-task curves)
#   7. (optional) Label F/T success + holes together -> rewards/place/label_episode_and_holes.py
#              ONE combined window over the RAW episodes (full approach + end state): click-drag
#              a region on the force/velocity/position plots, then s/f marks it success/failure,
#              writing BOTH the clip's `success` (stage 5's *_clean_contact.npz) AND
#              holes_<episode>.npz next to the raw episode (every hole set identically -- the
#              two can never drift apart since there is only one label). Needs the clips from
#              stage 5 (--dataset-dir), so it works regardless of USE_WRIST_CAMERAS, though the
#              wrist-camera panels (when present) make the hole state easier to confirm visually.
#
# Path flow (each dir is overridable via env or at the stage prompt):
#   robot:~/mmt_logs/logs/log_<DATE>*logset
#    -> RAW_DIR      = ~/nas-1/yan/<prefix>_logs/<DATE>       (logsets)
#        -> RIP_DIR      = ~/nas-1/yan/<prefix>_npzs/<DATE>   (ep*_t*.npz)
#            -> <DATA_DIR>/episodes/<DATE>/raw/            (episode_NNN.npz)   <- stage 4 out / stage 5 in
#                -> <DATA_DIR>/episodes/<DATE>/dataset/    (*_clean_contact.npz)  <- stage 5 out
#                    -> <DATA_DIR>/episodes/<DATE>/videos/ (labeling mp4s)
#
# The stage-3 ripper writes a per-step `success` into every per-timestep npz, so a
# merged episode_NNN.npz already carries a (T, 1) `success` array. If the operator
# HELD SPACE with the Logger window's "keyboard_labeling" option ticked while logging
# (mmt_zebase branch yan-keyboard-labeling), success=1 on the steps held; otherwise it is
# all zero (unlabeled). Either way stage 7 edits it in place (and mirrors every edit into
# holes_<episode>.npz): with online labels it is a REVIEW (fix any region that is off),
# without them it is the full labeling.
#
# Environment overrides (all optional):
#   ROBOT_USER    robot SSH login                        (default "user")
#   ROBOT_HOST    robot hostname                         (default tzkm0004)
#   ZEBASE_ROOT   mmt_zebase workspace                   (auto-detected)
#   BAZEL         bazel launcher                         (auto-detected: bazelisk)
#   LOGS_ROOT     NAS root holding logsets per <DATE>     (default ~/nas-1/yan/<robot prefix>_logs)
#   NPZS_ROOT     NAS root holding ripped npz per <DATE>  (default ~/nas-1/yan/<robot prefix>_npzs)
#   LOG_SELECT    stage-2 logsets to download: "all" or e.g. "1,3-4" (default: ask after the list)
#   RAW_DIR RIP_DIR VIDEO_DIR    override those derived directories
#   DATA_DIR      per-object data root                   (default: last used, else <repo>/data/place_small)
#   EPISODES_DIR  override the per-date episode ROOT (raw/ + dataset/ live under it)
#   PYTHON        python launcher                        (default python3)
#   ARM_SIDE      arm that performs the insertion        (default right)
#   USE_WRIST_CAMERAS  1 = stage 4 attaches the wrist cameras + splits episodes on camera
#                     motion (sync_cameras.py); 0 = head camera only (default 0)
#   WRIST_CAMERAS image_ripper labels to attach          (default "left_arm right_arm")
#   STATIC_CAMERAS cameras that must not move, checked per frame   (default "head left_arm")
#   RIPPER_TARGET bazel ripper label                     (default insertion_detection_behavior_npz_ripper)
#   RIPPER_KEEP_TAIL  1 = pass --keep_tail to the ripper    (default 0: delete the zero-velocity tail of an
#                     episode that ends when the gripper opens; a log that ends gripper-closed is never trimmed)
#   FORCE_THR VEL_THR MIN_STILL   stage-5 preprocess params
#   LABEL_TASK    stage 7: task whose success-classifier crop boxes are drawn (default: the DATA_DIR folder
#                     name, e.g. place_middle_cam; a name with no src/ptr/config/<task>_config.py draws no boxes)
#   HOLES HOLE_NAMES HOLE_GLOB    stage-7 hole labeling: number of holes (default 2), their names
#                     (default "A B"), and which raw episodes to label (default episode_*.npz)
#   FPS           labeling-video frame rate              (default 5)
#   SEG_GLOB      which files stage 6 targets             (default *_clean_contact.npz)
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
PREPROCESS_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/assembly_demo_npz_preprocess.py"
SYNC_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/sync_cameras.py"
VIDEO_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/generate_episode_videos.py"
CLIP_VIDEO_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/clip_episode_video.py"
LABEL_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/label_episode_and_holes.py"

# ---------------------------------------------------------------------------
# mmt_zebase workspace (needed by the ripper at stage 3 and the merge tool at
# stage 4). Same auto-detection as download_logs_from_robot.sh.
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
RIPPER_EXTRA_ARGS=()
[[ "${RIPPER_KEEP_TAIL:-0}" == "1" ]] && RIPPER_EXTRA_ARGS+=(--keep_tail)
MERGE_SCRIPT="$ZEBASE_ROOT/mmt/zebase/rippers/merge_timesteps_to_episode.py"

# Pick a bazel launcher (mmt_zebase pins a modern bazel via .bazeliskrc, so an
# old system `bazel` fails "run is only supported from within a workspace").
# Same detection as download_logs_from_robot.sh.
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

LOG_SELECT="${LOG_SELECT:-}"    # stage 2: blank = ask which listed logsets to download
ARM_SIDE="${ARM_SIDE:-right}"   # arm that performs the insertion (left|right)
USE_WRIST_CAMERAS="${USE_WRIST_CAMERAS:-0}"          # 1 = stage 4 uses sync_cameras.py (wrist cams + split on motion)
WRIST_CAMERAS="${WRIST_CAMERAS:-left_arm right_arm}"  # image_ripper labels attached when USE_WRIST_CAMERAS=1
STATIC_CAMERAS="${STATIC_CAMERAS:-head left_arm}"     # cameras that must not move (checked per frame)
FORCE_THR="${FORCE_THR:-3.0}"
VEL_THR="${VEL_THR:-0.0005}"
MIN_STILL="${MIN_STILL:-25}"
FPS="${FPS:-5}"
SEG_GLOB="${SEG_GLOB:-*_clean_contact.npz}"
HOLES="${HOLES:-2}"                  # stage 7: number of holes on the object
HOLE_NAMES="${HOLE_NAMES:-A B}"      # stage 7: one name per hole
HOLE_GLOB="${HOLE_GLOB:-episode_*.npz}"   # stage 7: raw episodes to label (sidecars are holes_*.npz, never matched)
LABEL_TASK_OVERRIDE="${LABEL_TASK:-}"     # stage 7: task for the classifier crop boxes; blank = the DATA_DIR folder name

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
  export DATA_DIR   # the stage-5 python reads it too
  local robot_prefix="${ROBOT_HOST%%[0-9]*}"
  LOGS_ROOT="${LOGS_ROOT_OVERRIDE:-$HOME/nas-1/yan/${robot_prefix}_logs}"
  NPZS_ROOT="${NPZS_ROOT_OVERRIDE:-$HOME/nas-1/yan/${robot_prefix}_npzs}"
  RAW_DIR="${RAW_DIR_OVERRIDE:-$LOGS_ROOT/$DATE}"
  RIP_DIR="${RIP_DIR_OVERRIDE:-$NPZS_ROOT/$DATE}"
  # Each date splits into raw/ (merged episode_NNN.npz) and dataset/ (the
  # *_clean_contact.npz clips from stage 5).
  EPISODE_ROOT="${EPISODES_DIR_OVERRIDE:-$DATA_DIR/episodes/$DATE}"
  RAW_EPISODES_DIR="$EPISODE_ROOT/raw"
  DATASET_DIR="$EPISODE_ROOT/dataset"
  VIDEO_DIR="${VIDEO_DIR_OVERRIDE:-$EPISODE_ROOT/videos}"
  LABEL_TASK="${LABEL_TASK_OVERRIDE:-$(basename -- "$DATA_DIR")}"
}
recompute_dirs

# ---------------------------------------------------------------------------
# Interaction helpers
# ---------------------------------------------------------------------------
YELLOW=$'\033[33m'
RED=$'\033[1;31m'
RESET=$'\033[0m'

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
banner "Assembly-reward demonstration pipeline"
echo "  PROJECT_ROOT : $PROJECT_ROOT"
echo "  DATA_DIR     : $DATA_DIR${DATA_DIR_NOTE}"
echo "  ZEBASE_ROOT  : $ZEBASE_ROOT"
echo
echo "  ROBOT_HOST   : $ROBOT_HOST   (user: $ROBOT_USER)"
echo "  DATE         : $DATE"
echo "  COMMENT      : ${COMMENT:-<none>}"
echo "  WRIST CAMS   : $([[ "$USE_WRIST_CAMERAS" == "1" ]] && echo "ON  (attach: $WRIST_CAMERAS; static check: $STATIC_CAMERAS)" || echo "off (head camera only)")"
EDIT_SPEC=( "DATA_DIR|data dir (data/place_small, place_large, ...)"
            "ROBOT_HOST|robot host"
            "DATE|date (YYYY-MM-DD)"
            "COMMENT|comment filter (blank = all)"
            "USE_WRIST_CAMERAS|use wrist cameras (1 = sync + split on camera motion, 0 = head only)"
            "WRIST_CAMERAS|wrist cameras to attach (left_arm right_arm)"
            "STATIC_CAMERAS|static cameras only (head left_arm; NOT the teleoperated arm's camera)" )
maybe_edit
recompute_dirs
save_last_data_dir
echo
echo "  Derived directories:"
echo "    RAW_DIR          : $RAW_DIR       (logsets)"
echo "    RIP_DIR          : $RIP_DIR       (ep*_t*.npz)"
echo "    RAW_EPISODES_DIR : $RAW_EPISODES_DIR   (merged episode_NNN.npz)"
echo "    DATASET_DIR      : $DATASET_DIR   (*_clean_contact.npz)"
echo "    VIDEO_DIR        : $VIDEO_DIR"

# ===========================================================================
# Stage 1 - Show logsets on the robot
# ===========================================================================
banner "Stage 1/7 · Show logsets on the robot"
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
banner "Stage 2/7 · Download logsets"
require_file "$DOWNLOAD_SCRIPT"
echo "  From : ${ROBOT_USER}@${ROBOT_HOST}  (DATE=${DATE}, COMMENT=${COMMENT:-<none>})"
echo "  Into : $RAW_DIR"
echo "  Select: ${LOG_SELECT:-<ask after the numbered list>}   (all, or e.g. 1,3-4)"
EDIT_SPEC=( "RAW_DIR|local logset dir"
            "LOG_SELECT|logsets to download (blank = ask; all; or 1,3-4)" )
if gate; then
  ROBOT_USER="$ROBOT_USER" ZEBASE_ROOT="$ZEBASE_ROOT" LOG_SELECT="$LOG_SELECT" \
    bash "$DOWNLOAD_SCRIPT" "$ROBOT_HOST" "$DATE" "$COMMENT" "$RAW_DIR"
fi

# ===========================================================================
# Stage 3 - Rip logsets into per-timestep npz (gripper-segmented episodes)
#   The ripper is a bazel C++ target run from inside the mmt_zebase workspace.
#   It takes ONE data_log at a time and segments it into gripper close->open
#   episodes, so we loop over each logset and thread --starting_episode across
#   logs (the ripper can emit several episodes per log) to avoid ep* collisions.
# ===========================================================================
banner "Stage 3/7 · Rip logsets -> per-timestep npz"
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
  # Fresh episode numbering unless the user wants to append to existing output.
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
    bad_logsets=()
    for logset in "${logsets[@]}"; do
      data_log="${logset%.logset}"   # strip .logset -> log_*.mmt base
      ep=$(next_episode_num "$RIP_DIR")
      echo "  -> $(basename "$data_log")  (starting_episode=$ep)"
      # Rip into a scratch dir and keep the result only if the ripper succeeds: a bad log (truncated .data, incomplete
      # auxiliary_data) makes the ripper abort after writing a few steps, and those would become a bogus short episode.
      # RIP_SKIP_BAD=0 stops at the first failure instead of skipping the logset.
      tmp_rip="$RIP_DIR/.rip_tmp"; rm -rf -- "$tmp_rip"; mkdir -p -- "$tmp_rip"
      if ( cd "$ZEBASE_ROOT" && \
        "$BAZEL" run "$RIPPER_LABEL" -- \
          --output_dir "$tmp_rip" \
          --arm_side "$ARM_SIDE" \
          --starting_episode "$ep" \
          ${RIPPER_EXTRA_ARGS[@]+"${RIPPER_EXTRA_ARGS[@]}"} \
          "$data_log" ); then
        mv -- "$tmp_rip"/ep*_t*.npz "$RIP_DIR"/ 2>/dev/null || true
      else
        rm -rf -- "$tmp_rip"
        if [[ "${RIP_SKIP_BAD:-1}" == "1" ]]; then
          echo "  !! SKIPPED $(basename "$data_log"): the ripper failed on it (bad or incomplete log); nothing from it was kept." >&2
          bad_logsets+=( "$(basename "$data_log")" )
          continue
        fi
        exit 1
      fi
      rm -rf -- "$tmp_rip"
    done
    if (( ${#bad_logsets[@]} > 0 )); then
      echo "  ${#bad_logsets[@]} logset(s) skipped (ripper failed):" >&2
      printf '    %s\n' "${bad_logsets[@]}" >&2
    fi
    if ! compgen -G "$RIP_DIR/ep*_t*.npz" >/dev/null; then
      echo "  ERROR: the ripper produced no timestep NPZ files." >&2
      echo "  Check the selected ARM_SIDE and confirm the gripper closes below" >&2
      echo "  the ripper's episode threshold during the demonstration." >&2
      exit 1
    fi
  fi
fi

# ===========================================================================
# Stage 4 - Merge per-timestep npz into one episode_NNN.npz per episode
# ===========================================================================
banner "Stage 4/7 · Merge timesteps -> episode_NNN.npz"
require_file "$MERGE_SCRIPT"
echo "  From : $RIP_DIR   (ep*_t*.npz)"
echo "  Into : $RAW_EPISODES_DIR   (episode_NNN.npz)"
if [[ "$USE_WRIST_CAMERAS" == "1" ]]; then
  require_file "$SYNC_SCRIPT"
  echo "  Mode : WRIST CAMERAS ON  -> sync_cameras.py  (attach: $WRIST_CAMERAS)"
  echo "         static-camera check: $STATIC_CAMERAS; an episode is SPLIT where one moves"
else
  echo "  Mode : head camera only  -> merge_timesteps_to_episode.py   (set USE_WRIST_CAMERAS=1 to change)"
fi
EDIT_SPEC=( "RIP_DIR|per-timestep npz source dir"
            "RAW_EPISODES_DIR|merged episode dir (raw/)"
            "USE_WRIST_CAMERAS|use wrist cameras (1 = sync + split on camera motion, 0 = head only)"
            "WRIST_CAMERAS|wrist cameras to attach (left_arm right_arm)"
            "STATIC_CAMERAS|static cameras only (head left_arm; NOT the teleoperated arm's camera)" )
GATE_NEEDS=( RIP_DIR )
if gate; then
  if ! compgen -G "$RIP_DIR/ep*_t*.npz" >/dev/null; then
    echo "  ERROR: no ep*_t*.npz files found in $RIP_DIR; run stage 3 first." >&2
    exit 1
  fi
  mkdir -p -- "$RAW_EPISODES_DIR"
  if [[ "$USE_WRIST_CAMERAS" == "1" ]]; then
    # One log base per logset (the same base stage 3 ripped); image_ripper replays the
    # whole logset from it, and sync_cameras.py matches each episode to its logset.
    shopt -s nullglob
    logsets=( "$RAW_DIR"/*.logset )
    shopt -u nullglob
    if (( ${#logsets[@]} == 0 )); then
      echo "  ERROR: wrist cameras need the logsets in $RAW_DIR (none found); did stage 2 run?" >&2
      exit 1
    fi
    sync_logs=()
    for logset in "${logsets[@]}"; do sync_logs+=( "${logset%.logset}" ); done
    if compgen -G "$RAW_EPISODES_DIR/episode_*.npz" >/dev/null; then
      echo "  NOTE: $RAW_EPISODES_DIR already has episode_*.npz. A split changes the numbering," >&2
      echo "        so files from an earlier run may linger; remove them first if they are stale." >&2
    fi
    CAMERA_FRAMES_DIR="$EPISODE_ROOT/camera_frames"
    # shellcheck disable=SC2086  # WRIST_CAMERAS / STATIC_CAMERAS are space-separated lists
    ZEBASE_ROOT="$ZEBASE_ROOT" BAZEL="$BAZEL" "$PYTHON" "$SYNC_SCRIPT" \
      --log "${sync_logs[@]}" --rip-dir "$RIP_DIR" --output "$RAW_EPISODES_DIR" \
      --image-dir "$CAMERA_FRAMES_DIR" \
      --cameras $WRIST_CAMERAS --static $STATIC_CAMERAS
    if grep -q '"camera": ' "$RAW_EPISODES_DIR/camera_report.json" 2>/dev/null; then
      echo
      echo "${RED}  >>> CAMERA CHANGES were detected in this step; affected episodes were split.${RESET}"
      echo "${RED}      See $RAW_EPISODES_DIR/camera_report.json for the step and time of each change.${RESET}"
    fi
    echo "  Ripped wrist frames (large; safe to delete once merged): $CAMERA_FRAMES_DIR"
  else
    "$PYTHON" "$MERGE_SCRIPT" "$RIP_DIR" --output "$RAW_EPISODES_DIR"
  fi
fi

# ===========================================================================
# Stage 5 - Preprocess: despike + segment to contact, drop no-force/vel segments
# ===========================================================================
banner "Stage 5/7 · Preprocess (segment to contact)"
require_file "$PREPROCESS_SCRIPT"
echo "  Folder    : $DATE   (under $DATA_DIR/episodes/)"
echo "  Reads     : $RAW_EPISODES_DIR   (episode_NNN.npz)"
echo "  Writes    : $DATASET_DIR   (*_clean_contact.npz)"
echo "  force-thr : $FORCE_THR   vel-thr : $VEL_THR   min-still : $MIN_STILL"
EDIT_SPEC=( "RAW_EPISODES_DIR|episode dir to read (raw/)"
            "DATASET_DIR|clip dir to write (dataset/)"
            "FORCE_THR|contact |F| threshold (N)"
            "VEL_THR|still-frame |v| threshold (m/s, 0 disables)"
            "MIN_STILL|min still-run length (frames)" )
GATE_NEEDS=( RAW_EPISODES_DIR )
if gate; then
  # The preprocess script takes the folder name plus the exact read/write dirs
  # (so stage-5 edits above take effect); run it from PROJECT_ROOT.
  ( cd "$PROJECT_ROOT" && \
    "$PYTHON" "$PREPROCESS_SCRIPT" "$DATE" --preprocess \
      --raw-dir "$RAW_EPISODES_DIR" --dataset-dir "$DATASET_DIR" \
      --force-thr "$FORCE_THR" --vel-thr "$VEL_THR" --min-still "$MIN_STILL" )
  if ! compgen -G "$DATASET_DIR/$SEG_GLOB" >/dev/null; then
    echo "  ERROR: preprocessing produced no clips matching $SEG_GLOB." >&2
    echo "  Inspect stage-5 force/velocity thresholds before labeling." >&2
    exit 1
  fi
fi

# ===========================================================================
# Stage 6 - (optional) Generate labeling videos for the segmented episodes
# ===========================================================================
banner "Stage 6/7 · Generate labeling videos (optional)"
require_file "$VIDEO_SCRIPT"
require_file "$CLIP_VIDEO_SCRIPT"
echo "  Episodes : $DATASET_DIR/$SEG_GLOB"
echo "  Videos   : $VIDEO_DIR   (fps=$FPS)"
EDIT_SPEC=( "SEG_GLOB|episode glob"
            "DATASET_DIR|dataset dir"
            "VIDEO_DIR|video output dir"
            "FPS|frames per second" )
GATE_NEEDS=( DATASET_DIR )
if gate; then
  mkdir -p -- "$VIDEO_DIR"
  # Clips whose raw episode already has hole labels (holes_<episode>.npz, stage 7) get the
  # ground-truth video: the cameras + hole A / hole B / whole-task curves. The others get the
  # plain video: the cameras + force/velocity panel, border = the clip's success label.
  gt_clips=(); plain_clips=()
  shopt -s nullglob
  for clip in "$DATASET_DIR"/$SEG_GLOB; do
    episode="$(basename "$clip")"; episode="${episode%%_seg*}"
    if [[ -f "$RAW_EPISODES_DIR/holes_${episode}.npz" ]]; then gt_clips+=( "$clip" ); else plain_clips+=( "$clip" ); fi
  done
  shopt -u nullglob
  if (( ${#gt_clips[@]} )); then
    echo "  ${#gt_clips[@]} clip(s) with hole labels -> ground-truth videos (cameras + hole curves)"
    "$PYTHON" "$CLIP_VIDEO_SCRIPT" --dataset-clips "${gt_clips[@]}" \
      --raw-dir "$RAW_EPISODES_DIR" --output-dir "$VIDEO_DIR" --fps "$FPS"
  fi
  if (( ${#plain_clips[@]} )); then
    echo "  ${#plain_clips[@]} clip(s) without hole labels -> plain videos (cameras + force panel)"
    "$PYTHON" "$VIDEO_SCRIPT" "${plain_clips[@]}" --output-dir "$VIDEO_DIR" --fps "$FPS"
  fi
  echo "  Videos written to: $VIDEO_DIR"
fi

# ===========================================================================
# Stage 7 - (optional) Label F/T success + per-hole placement together
#   One combined window over the RAW episodes (full approach + end state, unlike
#   the contact clips): click-drag a region on the force/velocity/position plots,
#   then s/f marks it success/failure, writing BOTH the clip's `success` (stage
#   5's *_clean_contact.npz) AND holes_<episode>.npz next to the raw episode
#   (every hole set identically -- see label_episode_and_holes.py's docstring).
#   Needs the clips from stage 5 (--dataset-dir); works with or without wrist
#   cameras, though wrist-camera panels (when present) help confirm hole state.
# ===========================================================================
banner "Stage 7/7 · Label F/T success + holes together (optional)"
require_file "$LABEL_SCRIPT"
echo "${YELLOW}  >>> Before labeling, review the episode videos in: $VIDEO_DIR${RESET}"
echo "  Click-drag a region on the force/velocity/position plots, then s/f marks it"
echo "  success/failure -- every hole is set identically, in one pass."
echo "  Episodes : $RAW_EPISODES_DIR/$HOLE_GLOB   (raw, full length)"
echo "  Clips    : $DATASET_DIR/$SEG_GLOB   (success field written back here too)"
echo "  Holes    : $HOLES  (names: $HOLE_NAMES)"
echo "  Crop boxes of task : $LABEL_TASK   (from src/ptr/config/${LABEL_TASK}_config.py; none drawn if that file is missing)"
EDIT_SPEC=( "LABEL_TASK|task for the classifier crop boxes (place_middle_cam, place_large_cam, ...)"
            "HOLE_GLOB|raw episode glob"
            "RAW_EPISODES_DIR|raw episode dir"
            "DATASET_DIR|dataset dir (clips)"
            "HOLES|number of holes"
            "HOLE_NAMES|hole names (space-separated, one per hole)" )
GATE_NEEDS=( RAW_EPISODES_DIR DATASET_DIR )
if gate skip; then   # default is skip: review the videos before labeling
  # shellcheck disable=SC2086  # HOLE_GLOB must expand into multiple paths; HOLE_NAMES is a list
  "$PYTHON" "$LABEL_SCRIPT" "$RAW_EPISODES_DIR"/$HOLE_GLOB \
    --dataset-dir "$DATASET_DIR" --holes "$HOLES" --hole-names $HOLE_NAMES \
    --task "$LABEL_TASK"
  # which raw episodes still have no hole labels
  unlabeled=()
  shopt -s nullglob
  for ep in "$RAW_EPISODES_DIR"/$HOLE_GLOB; do
    [[ -f "$(dirname "$ep")/holes_$(basename "$ep")" ]] || unlabeled+=( "$(basename "$ep")" )
  done
  shopt -u nullglob
  if (( ${#unlabeled[@]} )); then
    echo "${YELLOW}  Not labeled yet (${#unlabeled[@]}): ${unlabeled[*]}${RESET}"
  else
    echo "  All raw episodes have F/T success + hole labels."
  fi
fi

banner "Pipeline complete"
echo "  Merged episodes : $RAW_EPISODES_DIR"
echo "  Labeled dataset : $DATASET_DIR"
echo "  Videos          : $VIDEO_DIR"
echo "  Hole labels     : $RAW_EPISODES_DIR/holes_*.npz   (stage 7)"
