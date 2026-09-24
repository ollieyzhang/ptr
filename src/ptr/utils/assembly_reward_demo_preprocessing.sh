#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Interactive demonstration checking / downloading / preprocessing pipeline for
# the assembly-reward success classifier.
#
# Runs LINEAR with a gate before every stage: each stage prints its resolved
# paths/parameters, lets you optionally edit them, then asks
#   [Enter]=run  s=skip  q=quit
# so a normal run is "hit Enter seven times", but any stage can be tweaked or
# skipped without re-doing the others.
#
# The seven stages (each one just drives an existing tool):
#   1. Show    logsets on the robot            -> show_log_list.sh
#   2. Download logsets to a local dir         -> download_logs_from_robot.sh
#   3. Rip     logsets into per-timestep npz   -> bazel //mmt/zebase/rippers:insertion_detection_behavior_npz_ripper
#   4. Merge   per-timestep npz -> episode npz -> mmt_zebase/.../merge_timesteps_to_episode.py
#   5. Preprocess (despike + segment to contact, drop no-force/vel segments)
#                                              -> rewards/place/assembly_demo_npz_preprocess.py
#   6. (optional) Generate labeling videos     -> rewards/place/generate_episode_videos.py
#   7. (optional) Label the segmented episodes -> rewards/place/label_episodes.py
#
# Path flow (each dir is overridable via env or at the stage prompt):
#   robot:~/mmt_logs/logs/log_<DATE>*logset
#    -> RAW_DIR      = ~/nas-1/yan/tzkm_logs/<DATE>        (logsets)
#        -> RIP_DIR      = ~/nas-1/yan/tzkm_npzs/<DATE>    (ep*_t*.npz)
#            -> <DATA_DIR>/episodes/<DATE>/raw/            (episode_NNN.npz)   <- stage 4 out / stage 5 in
#                -> <DATA_DIR>/episodes/<DATE>/dataset/    (*_clean_contact.npz)  <- stage 5 out
#                    -> <DATA_DIR>/episodes/<DATE>/videos/ (labeling mp4s)
#
# The stage-3 ripper writes a `success = 0` placeholder into every per-timestep
# npz, so a merged episode_NNN.npz already carries a (T, 1) `success` array (all
# zero = unlabeled). Stage 7 overwrites it; no other seeding is needed.
#
# Environment overrides (all optional):
#   ROBOT_USER    robot SSH login                        (default "user")
#   ZEBASE_ROOT   mmt_zebase workspace                   (auto-detected)
#   BAZEL         bazel launcher                         (auto-detected: bazelisk)
#   LOGS_ROOT     NAS root holding tzkm_logs/<DATE>      (default ~/nas-1/yan/tzkm_logs)
#   NPZS_ROOT     NAS root holding tzkm_npzs/<DATE>      (default ~/nas-1/yan/tzkm_npzs)
#   RAW_DIR RIP_DIR VIDEO_DIR    override those derived directories
#   EPISODES_DIR  override the per-date episode ROOT (raw/ + dataset/ live under it)
#   PYTHON        python launcher                        (default python3)
#   ARM_SIDE      arm that performs the insertion        (default right)
#   RIPPER_TARGET bazel ripper label                     (default insertion_detection_behavior_npz_ripper)
#   FORCE_THR VEL_THR MIN_STILL   stage-5 preprocess params
#   FPS           labeling-video frame rate              (default 5)
#   SEG_GLOB      which files stages 6/7 target          (default *_clean_contact.npz)
# =============================================================================

# ---------------------------------------------------------------------------
# Locations (this script lives in <repo>/src/ptr/utils)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"

# Place-task artifacts are isolated from other tasks under data/place/.
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/place}"

# The tools each stage drives.
SHOW_SCRIPT="$SCRIPT_DIR/show_log_list.sh"
DOWNLOAD_SCRIPT="$SCRIPT_DIR/download_logs_from_robot.sh"
PREPROCESS_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/assembly_demo_npz_preprocess.py"
VIDEO_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/generate_episode_videos.py"
LABEL_SCRIPT="$PROJECT_ROOT/src/ptr/rewards/place/label_episodes.py"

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
ROBOT_HOST="tzkm0004"
DATE="$(date +%F)"
COMMENT=""

ARM_SIDE="${ARM_SIDE:-right}"   # arm that performs the insertion (left|right)
FORCE_THR="${FORCE_THR:-3.0}"
VEL_THR="${VEL_THR:-0.0005}"
MIN_STILL="${MIN_STILL:-25}"
FPS="${FPS:-5}"
SEG_GLOB="${SEG_GLOB:-*_clean_contact.npz}"

# Sibling roots on the NAS: logsets live under tzkm_logs/<DATE>, ripped npz under
# tzkm_npzs/<DATE>. Each is a per-date subfolder.
LOGS_ROOT="${LOGS_ROOT:-$HOME/nas-1/yan/tzkm_logs}"
NPZS_ROOT="${NPZS_ROOT:-$HOME/nas-1/yan/tzkm_npzs}"

# Remember env-provided directory overrides so recompute_dirs() won't clobber them.
RAW_DIR_OVERRIDE="${RAW_DIR:-}"
RIP_DIR_OVERRIDE="${RIP_DIR:-}"
EPISODES_DIR_OVERRIDE="${EPISODES_DIR:-}"
VIDEO_DIR_OVERRIDE="${VIDEO_DIR:-}"

recompute_dirs() {
  RAW_DIR="${RAW_DIR_OVERRIDE:-$LOGS_ROOT/$DATE}"
  RIP_DIR="${RIP_DIR_OVERRIDE:-$NPZS_ROOT/$DATE}"
  # Each date splits into raw/ (merged episode_NNN.npz) and dataset/ (the
  # *_clean_contact.npz clips from stage 5).
  EPISODE_ROOT="${EPISODES_DIR_OVERRIDE:-$DATA_DIR/episodes/$DATE}"
  RAW_EPISODES_DIR="$EPISODE_ROOT/raw"
  DATASET_DIR="$EPISODE_ROOT/dataset"
  VIDEO_DIR="${VIDEO_DIR_OVERRIDE:-$EPISODE_ROOT/videos}"
}
recompute_dirs

# ---------------------------------------------------------------------------
# Interaction helpers
# ---------------------------------------------------------------------------
YELLOW=$'\033[33m'
RESET=$'\033[0m'

banner() {  # $1 = title
  echo
  echo "════════════════════════════════════════════════════════════════"
  echo "  $1"
  echo "════════════════════════════════════════════════════════════════"
}

ask_var() {  # $1 = var name, $2 = label  (Enter keeps current value)
  local cur="${!1}" reply
  read -r -p "    ${2} [${cur}]: " reply
  [[ -n "$reply" ]] && printf -v "$1" '%s' "$reply"
}

yesno() {  # $1 = prompt, $2 = default (Y/N) -> return 0 = yes
  local reply def="${2:-N}" hint
  [[ "$def" == "Y" ]] && hint="[Y/n]" || hint="[y/N]"
  read -r -p "  ${1} ${hint}: " reply
  reply="${reply:-$def}"
  case "$reply" in y|Y) return 0 ;; *) return 1 ;; esac
}

gate() {  # return 0 = run, 1 = skip, exit on quit
  local reply
  read -r -p "  -> [Enter]=run  s=skip  q=quit: " reply
  case "$reply" in
    ""|r|R) return 0 ;;
    s|S)    echo "  (skipped)"; return 1 ;;
    q|Q)    echo "  Aborted."; exit 0 ;;
    *)      echo "  (unrecognized; running)"; return 0 ;;
  esac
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
echo "  DATA_DIR     : $DATA_DIR"
echo "  ZEBASE_ROOT  : $ZEBASE_ROOT"
echo
echo "  ROBOT_HOST   : $ROBOT_HOST   (user: $ROBOT_USER)"
echo "  DATE         : $DATE"
echo "  COMMENT      : ${COMMENT:-<none>}"
if yesno "Edit robot / date / comment?" N; then
  ask_var ROBOT_HOST "robot host"
  ask_var DATE       "date (YYYY-MM-DD)"
  ask_var COMMENT    "comment filter (blank = all)"
  recompute_dirs
fi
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
if yesno "Edit download destination?" N; then
  ask_var RAW_DIR "local logset dir"
fi
if gate; then
  ROBOT_USER="$ROBOT_USER" ZEBASE_ROOT="$ZEBASE_ROOT" \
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
# Always confirm the arm side (Enter keeps the default, or type left/right).
ask_var ARM_SIDE "arm side that performs the insertion (left|right)"
if yesno "Edit rip source / dest dirs?" N; then
  ask_var RAW_DIR "logset source dir"
  ask_var RIP_DIR "per-timestep npz dest dir"
fi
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
# Stage 4 - Merge per-timestep npz into one episode_NNN.npz per episode
# ===========================================================================
banner "Stage 4/7 · Merge timesteps -> episode_NNN.npz"
require_file "$MERGE_SCRIPT"
echo "  From : $RIP_DIR   (ep*_t*.npz)"
echo "  Into : $RAW_EPISODES_DIR   (episode_NNN.npz)"
if yesno "Edit merge source / dest?" N; then
  ask_var RIP_DIR          "per-timestep npz source dir"
  ask_var RAW_EPISODES_DIR "merged episode dir (raw/)"
fi
if gate; then
  if ! compgen -G "$RIP_DIR/ep*_t*.npz" >/dev/null; then
    echo "  ERROR: no ep*_t*.npz files found in $RIP_DIR; run stage 3 first." >&2
    exit 1
  fi
  mkdir -p -- "$RAW_EPISODES_DIR"
  "$PYTHON" "$MERGE_SCRIPT" "$RIP_DIR" --output "$RAW_EPISODES_DIR"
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
if yesno "Edit preprocess parameters?" N; then
  ask_var FORCE_THR "contact |F| threshold (N)"
  ask_var VEL_THR   "still-frame |v| threshold (m/s, 0 disables)"
  ask_var MIN_STILL "min still-run length (frames)"
fi
if gate; then
  # The preprocess script takes the *folder name* under data/place/episodes/ and
  # resolves paths via path_config; run it from PROJECT_ROOT.
  ( cd "$PROJECT_ROOT" && \
    "$PYTHON" "$PREPROCESS_SCRIPT" "$DATE" --preprocess \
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
echo "  Episodes : $DATASET_DIR/$SEG_GLOB"
echo "  Videos   : $VIDEO_DIR   (fps=$FPS)"
if yesno "Generate labeling videos?" Y; then
  if yesno "Edit video source glob / output / fps?" N; then
    ask_var SEG_GLOB    "episode glob"
    ask_var DATASET_DIR "dataset dir"
    ask_var VIDEO_DIR   "video output dir"
    ask_var FPS         "frames per second"
  fi
  mkdir -p -- "$VIDEO_DIR"
  # shellcheck disable=SC2086  # SEG_GLOB must expand into multiple paths
  "$PYTHON" "$VIDEO_SCRIPT" "$DATASET_DIR"/$SEG_GLOB \
    --output-dir "$VIDEO_DIR" --fps "$FPS"
  echo "  Videos written to: $VIDEO_DIR"
fi

# ===========================================================================
# Stage 7 - (optional) Interactively label the segmented episodes
# ===========================================================================
banner "Stage 7/7 · Label episodes (optional)"
require_file "$LABEL_SCRIPT"
echo "${YELLOW}  >>> Before labeling, review the episode videos in: $VIDEO_DIR${RESET}"
echo "  Labels are written back into each *_clean_contact.npz (success field)."
echo "  Episodes : $DATASET_DIR/$SEG_GLOB   (x-axis = frame)"
if yesno "Launch the labeling tool now?" N; then
  if yesno "Edit episode glob / dataset dir?" N; then
    ask_var SEG_GLOB    "episode glob"
    ask_var DATASET_DIR "dataset dir"
  fi
  # shellcheck disable=SC2086  # SEG_GLOB must expand into multiple paths
  "$PYTHON" "$LABEL_SCRIPT" "$DATASET_DIR"/$SEG_GLOB --x-axis frame
fi

banner "Pipeline complete"
echo "  Merged episodes : $RAW_EPISODES_DIR"
echo "  Labeled dataset : $DATASET_DIR"
echo "  Videos          : $VIDEO_DIR"
