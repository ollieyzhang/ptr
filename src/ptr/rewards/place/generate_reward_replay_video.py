#!/usr/bin/env python3
"""
Render an MP4 of a trained checkpoint replayed over a RAW (unsegmented) demo
episode, simulating the SAME episode/reset state machine PlaceSmallEnv uses during
online-RL training/evaluation -- so this is "what we'd actually see if this
recording had been driven through the training loop", not a labeling aid.

Distinct from generate_inference_video.py (which this file does not import or
modify): that tool debounces on CLI-provided --threshold/--debounce_frames and
never resets, so it can't reproduce two behaviors this replay needs:
  * PlaceSuccessClassifier.is_success() (place_success_classifier_state.py:
    118-146): sustained success requires `success_window` CONSECUTIVE ticks
    with P(success) >= `success_prob_threshold` (config/<task>_config.py's
    PlaceRewardConfig -- the SAME dataclass PlaceSmallEnv builds its reward from,
    read here too rather than re-exposed as new CLI flags).
  * A `grace_period_seconds` window after every reset() during which the
    model's OUTPUT is masked to 0.0 (place_success_classifier_state.py:
    193-198) -- the checkpoint's training data is dominated by post-reset
    settling frames, so an unmasked replay reads as spuriously green right
    after a reset.

On a sustained-success tick, real PlaceSmallEnv terminates the episode and
_reset_robot() runs a TWO-PHASE motion -- back off (gradually losing contact)
then descend again to make fresh contact -- for
PlaceResetConfig.episode_reset_wait_seconds (config/place_small_config.py, ~9s)
BEFORE the next episode's first step() (and so its first reward()/
is_success() call) ever happens; the model is never queried at all during
that motion in real training. This script mirrors that: at a sustained-
success tick, it stops calling the predictor entirely (no update() calls) for
the next episode_reset_wait_seconds of REAL recorded time -- crucial, because
the raw recording's own gripper-still-closed motion after a successful
placement is typically this SAME two-phase back-off-then-recontact shape, and
without suppressing evaluation there the model reads the recontact at the
bottom as a brand new sustained success, splitting one physical reset into two
phantom episodes. Only once that window elapses does it reset the predictor's
hidden state / probability window / grace timer and start treating ticks as a
genuinely new episode -- mirroring PlaceSmallEnv.reset() calling reward_fn.reset()
only after _reset_robot() has actually finished, not at the moment of
termination.

None of this pauses or skips the VIDEO itself: the raw recording has no real
gap (it's one continuous demo, not a training rollout with dead time between
episodes), so frame count/timeline always exactly match the input -- only a
grey-tinted "RESETTING" overlay with a live countdown marks the suppressed
window on top of the REAL, still-advancing footage. A single long teleop demo
(e.g. multiple genuinely distinct insert/retract cycles while the gripper
stays closed) can still render as several synthetic episodes -- just not from
the immediate post-success back-off/recontact motion alone anymore.

Frame drawing reuses rewards/reward_render.py::render_frame verbatim -- the
SAME renderer tests/reward_viewer_while_learning.py uses for live viewing -- so this offline
video looks pixel-identical to what you'd see watching training/eval live,
plus the episode-tag/reset-countdown overlay this script adds on top.

Input: the RAW merged episode_NNN.npz from
mmt_zebase/mmt/zebase/rippers/merge_timesteps_to_episode.py (stage 4 of
assembly_reward_demo_preprocessing.sh) -- NOT the stage-5 *_clean_contact.npz.
Deliberately: the trained model's causal wrench high-pass runs online against
raw, un-despiked wrench (see InsertionGruPredictor's own docstring), so the
raw merged episode is the more faithful stand-in for what the model actually
sees in production, not the manually-segmented/despiked training clips.

Usage:
    python src/ptr/rewards/place/generate_reward_replay_video.py \\
        --input data/place_small/episodes/2026-09-08/raw/episode_000.npz \\
        --output-dir data/place_small/episodes/2026-09-08/videos_reward_replay/
    # multiple episodes, or a whole raw/ directory:
    python src/ptr/rewards/place/generate_reward_replay_video.py \\
        --input data/place_small/episodes/2026-09-08/raw/ \\
        --output-dir data/place_small/episodes/2026-09-08/videos_reward_replay/ \\
        --task place_small \\
        --checkpoint data/place_small/runs/stateful_gru_wrench_enc_20260910_112245/model_final.pt
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections import deque
from glob import glob
from pathlib import Path
from typing import List, Optional

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Make ``src.ptr...`` importable when run as a script (mirrors every other
# rewards/place/*.py file's bootstrap).
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config import place_small_config
from src.ptr.rewards.place.insertion_gru import InsertionGruPredictor
from src.ptr.rewards.reward_render import render_frame
from src.ptr.rewards.video_utils import open_video_writer


@dataclasses.dataclass
class TickResult:
    """One replayed timestep: which raw npz frame it came from, which
    synthetic episode it belongs to, and the sustained-success bookkeeping
    (mirrors PlaceSuccessClassifier's is_success()/success_probability())."""
    frame_idx: int
    episode_id: int
    probability: float  # grace-period-masked P(success) this tick (0.0 while resetting)
    decided: bool        # sustained-success -- starts the post-success reset window
    resetting: bool = False       # True while evaluation is suppressed (post-success
                                   # back-off/recontact motion) -- see module docstring
    reset_remaining_s: float = 0.0  # only meaningful when resetting=True


def _load_episode(path: Path, twist_source: str = "logged"):
    """twist_source "pose_diff": the twist is the finite difference of chassis_T_tcp (classifier_common.pose_diff_twist), the input the pose_diff-trained
    classifiers (e.g. the pooled F/T one) see in production; "logged" (default): the ripper's logged twist.
    rgb (T,H,W,3), twist (T,6), wrench (T,N,6), timestamps (T,) int64 ns --
    the fields the ripper already computed in the gripper-tip/TCP frame
    (arm_action_without_compliance_tcp, wrench_at_TCP), same as
    generate_inference_video.py's own minimal loader."""
    data = np.load(path, allow_pickle=True)
    rgb = data["rgb"]
    twist = np.nan_to_num(data["arm_action_without_compliance_tcp"].astype(np.float32))
    wrench = np.nan_to_num(data["wrench_at_TCP"].astype(np.float32))
    timestamps = data["timestamp"].astype(np.int64)
    if timestamps.ndim == 2:
        timestamps = timestamps.squeeze(axis=1)
    if twist_source == "pose_diff":
        from src.ptr.rewards.place.classifier_common import pose_diff_twist
        twist = np.nan_to_num(pose_diff_twist(data["chassis_T_tcp"].astype(np.float64), timestamps).astype(np.float32))
    return rgb, twist, wrench, timestamps


def replay_with_episode_resets(
    predictor: InsertionGruPredictor,
    twist: np.ndarray,
    wrench: np.ndarray,
    timestamps: np.ndarray,
    reward_cfg: "place_config.PlaceRewardConfig",
    reset_wait_seconds: float,
    single_episode: bool = False,
) -> List[TickResult]:
    """Replay one continuous raw recording through the trained checkpoint,
    splitting it into synthetic training-style episodes: sustained success
    (`reward_cfg.success_window` consecutive ticks >= success_prob_threshold,
    mirrors is_success() at place_success_classifier_state.py:118-146) starts
    a ``reset_wait_seconds``-long SUPPRESSED window -- no predictor.update()
    calls at all, mirroring the fact that real PlaceSmallEnv never calls
    reward()/is_success() while _reset_robot()'s two-phase back-off-then-
    recontact motion is running. Only once that much REAL recorded time has
    elapsed does it reset the predictor's hidden state + probability window +
    grace-period timer (mirrors reset() at place_success_classifier_state.py:
    118-133) and start treating ticks as a genuinely new episode -- exactly
    what MmtOnlineRlEnv.reset() -> reward_fn.reset() does, only after the
    physical reset motion has actually finished.

    Without this suppression window, the raw recording's own post-success
    motion (gripper still closed, arm backs off then re-descends to make
    contact again) reads to the model as ANOTHER sustained success at the
    recontact point, splitting one physical reset into two phantom episodes.

    Bypasses PlaceSuccessClassifier's raw-ZZK-obs adapters
    (gripper_tip_twist/gripper_tip_wrench_buffer): this ripped npz already
    stores their OUTPUT, so feeding it back through those frame-transform
    helpers would double-transform. Calls InsertionGruPredictor.update()
    directly on the npz fields instead (same as generate_inference_video.py's
    run_offline_inference()).
    """
    # single_episode (a PTR baseline insertion: one raw recording = ONE episode that ends at the first sustained success): no reset window, no
    # suppression, no new synthetic episode. The success call is LATCHED: once the first sustained success is detected, every later tick shows
    # success (the real episode would have ended there); the probability keeps its real value.
    T = twist.shape[0]
    latched = False
    threshold = reward_cfg.success_prob_threshold
    window = reward_cfg.success_window
    grace_s = reward_cfg.grace_period_seconds
    reset_wait_ns = int(reset_wait_seconds * 1e9)

    predictor.reset()
    prob_history: deque[float] = deque(maxlen=window)
    episode_id = 0
    episode_start_ts = int(timestamps[0])
    results: List[TickResult] = []
    reset_until_ts: int | None = None  # None => not currently suppressed

    for t in range(T):
        ts = int(timestamps[t])

        if reset_until_ts is not None and ts < reset_until_ts:
            # Suppressed: mirrors real training never querying the model
            # during _reset_robot()'s physical motion. Don't call update().
            remaining = (reset_until_ts - ts) * 1e-9
            results.append(TickResult(frame_idx=t, episode_id=episode_id,
                                      probability=0.0, decided=False,
                                      resetting=True, reset_remaining_s=remaining))
            continue

        if reset_until_ts is not None:
            # Suppression window just elapsed -- THIS tick is where the new
            # episode actually starts, mirroring PlaceSmallEnv.reset() calling
            # reward_fn.reset() only once _reset_robot() has finished.
            episode_id += 1
            predictor.reset()
            prob_history.clear()
            episode_start_ts = ts
            reset_until_ts = None
            logger.info(f"  episode {episode_id}: reset window elapsed at frame {t} "
                       f"({t + 1}/{T}) -- resuming evaluation")

        raw_prob = float(predictor.update(twist=twist[t], wrench=wrench[t]))
        elapsed_s = (ts - episode_start_ts) * 1e-9
        prob = 0.0 if elapsed_s < grace_s else raw_prob

        prob_history.append(prob)
        decided = (len(prob_history) == window
                   and all(p >= threshold for p in prob_history))
        if single_episode:
            if decided and not latched:
                logger.info(f"  sustained success at frame {t} ({t + 1}/{T}) -- single-episode mode: shown as success from here to the end")
            latched = latched or decided
            decided = latched
        results.append(TickResult(frame_idx=t, episode_id=episode_id,
                                  probability=prob, decided=decided))

        if decided and not single_episode:
            logger.info(f"  episode {episode_id}: sustained success at frame {t} "
                       f"({t + 1}/{T}) -- suppressing evaluation for "
                       f"{reset_wait_seconds:.1f}s (real reset motion), playback continues")
            reset_until_ts = ts + reset_wait_ns

    return results


def _draw_episode_tag(canvas: np.ndarray, episode_id: int, t_seconds: float) -> None:
    """Small unobtrusive label so multiple synthetic episodes in one video can
    be told apart -- render_frame()'s own border is too thin (side_border=6px)
    for text, so this draws inside the pasted RGB image's bottom-left corner."""
    import cv2
    text = f"ep {episode_id:02d}  t={t_seconds:6.2f}s"
    cv2.putText(canvas, text, (12, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
               0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (12, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
               0.45, (255, 255, 255), 1, cv2.LINE_AA)


def _apply_resetting_overlay(canvas: np.ndarray, remaining_seconds: float,
                             next_episode_id: int) -> np.ndarray:
    """Grey-tint + live countdown overlaid on top of the REAL (still
    advancing) frame for every tick inside the suppressed post-success reset
    window -- these ticks' P/border would otherwise show stale/meaningless
    values (evaluation is skipped entirely here, see replay_with_episode_resets),
    so this makes unmistakably clear that nothing here is a real reading.
    Never freezes, duplicates, or skips a frame -- the true recorded motion
    (the physical back-off-then-recontact reset) keeps playing underneath."""
    import cv2
    out = canvas.copy()
    grey = np.full_like(out, 60)
    out = cv2.addWeighted(out, 0.5, grey, 0.5, 0)
    h, w = out.shape[:2]
    text = f"RESETTING ({max(0.0, remaining_seconds):4.1f}s)  ->  episode {next_episode_id:02d}"
    scale = max(0.55, w / 900)
    (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    org = (max(8, (w - tw) // 2), h - 24)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_frame_16x9(rgb: np.ndarray, prob: float, decided: bool, wrench6, force_max: float, torque_max: float,
                      threshold: float, t_seconds: float, size=(1280, 720), card_w: int = 400) -> np.ndarray:
    """A ``size`` (16:9) frame for slides: the (cropped) camera image on the left with a thin red/green border, and on the right a card with the
    SAME label / probability bar / force and torque bars as render_frame() (it is rendered by render_frame() on a blank image, then scaled to the
    card). Aspect of the crop should be about (size[0] - card_w) : size[1]; the image is resized to fill its area."""
    import cv2
    from src.ptr.rewards.reward_render import GREEN_BGR, RED_BGR
    W, H = size
    border = GREEN_BGR if decided else RED_BGR
    sb = 6
    img_w = W - card_w
    left = np.full((H, img_w, 3), border, dtype=np.uint8)
    left[sb:H - sb, sb:img_w - sb] = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR), (img_w - 2 * sb, H - 2 * sb), interpolation=cv2.INTER_AREA)
    cv2.putText(left, f"t = {t_seconds:5.1f} s", (24, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(left, f"t = {t_seconds:5.1f} s", (24, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    # card (own drawing, large text for slides): label, probability + bar with the threshold tick, force and torque
    card = np.full((H, card_w, 3), (36, 36, 36), dtype=np.uint8)
    card[:, :6] = border
    def put(text, y, scale, colour, thick=2):
        cv2.putText(card, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(card, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    put("SUCCESS" if decided else "no success", 90, 1.5 if decided else 1.2, GREEN_BGR if decided else (200, 200, 200), 3)
    put("terminate" if decided else "keep inserting", 140, 0.9, (255, 255, 255), 2)
    put("Success probability", 240, 0.8, (200, 200, 200), 2)
    put(f"P = {prob:.2f}", 300, 1.3, GREEN_BGR if prob >= threshold else RED_BGR, 3)
    x0, x1, y0, y1 = 28, card_w - 28, 330, 366
    cv2.rectangle(card, (x0, y0), (x1, y1), (70, 70, 70), -1)
    cv2.rectangle(card, (x0, y0), (x0 + int((x1 - x0) * float(np.clip(prob, 0, 1))), y1), GREEN_BGR if prob >= threshold else RED_BGR, -1)
    tx = x0 + int((x1 - x0) * threshold)
    cv2.line(card, (tx, y0 - 8), (tx, y1 + 8), (255, 255, 255), 3)
    put(f"threshold {threshold:.2f}", 410, 0.7, (200, 200, 200), 2)
    if wrench6 is not None:
        f = float(np.linalg.norm(np.asarray(wrench6, np.float64)[:3])); tq = float(np.linalg.norm(np.asarray(wrench6, np.float64)[3:6]))
        put("Force / torque", 500, 0.8, (200, 200, 200), 2)
        for k, (name, val, mx, unit) in enumerate((("F", f, force_max, "N"), ("T", tq, torque_max, "Nm"))):
            yy = 535 + k * 85
            put(f"|{name}| = {val:5.1f} {unit}", yy + 30, 0.9, (255, 255, 255), 2)
            cv2.rectangle(card, (x0, yy + 42), (x1, yy + 62), (70, 70, 70), -1)
            cv2.rectangle(card, (x0, yy + 42), (x0 + int((x1 - x0) * float(np.clip(val / max(mx, 1e-9), 0, 1))), yy + 62), (230, 230, 230), -1)
    return np.hstack([left, card])


def generate_reward_replay_video(
    episode_path: Path,
    results: List[TickResult],
    rgb: np.ndarray,
    wrench: np.ndarray,
    timestamps: np.ndarray,
    reward_cfg: "place_config.PlaceRewardConfig",
    output_path: Path,
    fps: float = 5.0,
    codec: str = "mp4v",
    layout: str = "default",
) -> Optional[Path]:
    """Write the MP4: one render_frame() call per replayed tick (identical
    look to the live viewers), continuous over the WHOLE raw recording --
    output frame count always equals ``len(results)``, even across a
    sustained-success (episode) boundary. There is nothing to pause for: the
    raw recording has no real reset gap, so the video just keeps playing;
    ticks marked ``resetting`` in ``results`` get a grey-tint + countdown
    overlay (_apply_resetting_overlay) on top of their REAL frame instead."""
    import cv2

    T = len(results)
    if T == 0:
        logger.warning(f"No timesteps to render for {episode_path.name}")
        return None

    timestamps_s = (timestamps[:T].astype(np.float64) - timestamps[0]) / 1e9

    def make_frame(t: int) -> np.ndarray:
        res = results[t]
        wrench6 = wrench[t][-1] if wrench.shape[1] > 0 else None
        if layout == "16x9":
            return render_frame_16x9(np.asarray(rgb[t]), res.probability, res.decided, wrench6, reward_cfg.force_max, reward_cfg.torque_max,
                                     reward_cfg.success_prob_threshold, float(timestamps_s[t]))
        canvas = render_frame(
            np.asarray(rgb[t]), res.probability, res.decided, wrench6,
            "gripper_tip", reward_cfg.force_max, reward_cfg.torque_max,
            threshold=reward_cfg.success_prob_threshold,
        )
        _draw_episode_tag(canvas, res.episode_id, timestamps_s[t])
        return canvas

    sample = make_frame(0)
    h, w = sample.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = open_video_writer(output_path, fps, (w, h), fallback_codec=codec)
    if not writer.isOpened():
        logger.error(f"Failed to open video writer for {output_path}")
        return None

    logger.info(f"  Rendering {T} frame(s) (continuous, no pauses) @ {fps} fps "
               f"-> {output_path}")
    n_episodes_seen = 0
    for t in range(T):
        canvas = sample if t == 0 else make_frame(t)
        res = results[t]
        if res.resetting:
            canvas = _apply_resetting_overlay(canvas, res.reset_remaining_s, res.episode_id + 1)
        writer.write(canvas)
        if res.decided:
            n_episodes_seen += 1

    writer.release()
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"  Saved: {output_path} ({size_mb:.1f} MB, "
               f"{n_episodes_seen} sustained-success episode boundary(ies))")
    return output_path


def _expand_inputs(tokens: List[str]) -> List[Path]:
    episodes, seen = [], set()
    for token in tokens:
        p_ = Path(token)
        if p_.is_dir():
            found = sorted(p_.glob("*.npz"))
        else:
            matches = sorted(Path(m) for m in glob(token))
            found = matches if matches else [p_]
        for e in found:
            if e.suffix == ".npz" and e not in seen:
                seen.add(e)
                episodes.append(e)
    return episodes


# --task picks which config the replay reads its reward settings (checkpoint, thresholds, reset wait) from.
PLACE_CONFIGS = {
    "place_small": place_small_config,
}


def _parse_args():
    p = argparse.ArgumentParser(
        description="Replay a trained checkpoint over a RAW demo episode with "
                    "training's own success/reset state machine, rendered via "
                    "the same live overlay used during training/eval.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task", default="place_small", choices=sorted(PLACE_CONFIGS),
                   help="Which object's config to read the reward settings from "
                        "(checkpoint, success_prob_threshold, success_window, "
                        "grace period, reset wait): config/<task>_config.py. "
                        "Default: place_small.")
    p.add_argument("--checkpoint", "-c", default=None,
                   help="Path to model_final.pt. Defaults to --task's "
                        "DEFAULT.checkpoint_path (the same checkpoint that "
                        "task's env itself uses).")
    p.add_argument("--input", "-i", required=True, nargs="+",
                   help="One or more RAW merged episode_NNN.npz files, glob "
                        "patterns, or a directory (every *.npz inside is "
                        "processed). NOT the stage-5 *_clean_contact.npz.")
    p.add_argument("--output-dir", "-o", required=True, type=Path,
                   help="Output directory; each input is auto-named "
                        "<episode_stem>_reward_replay.mp4 inside it.")
    p.add_argument("--twist-source", default="logged", choices=["logged", "pose_diff"],
                   help="logged: the ripper's twist (default). pose_diff: finite difference of chassis_T_tcp, as the pooled F/T classifier is trained.")
    p.add_argument("--single-episode", action="store_true",
                   help="Treat each input file as ONE episode (a PTR baseline insertion): no simulated post-success reset, no RESETTING overlay, no second synthetic episode; "
                        "the success call latches at the first sustained success and stays on to the end of the video.")
    p.add_argument("--stop-after-success-seconds", type=float, default=None,
                   help="End the video this many seconds after the first sustained success (the baseline would terminate there); default: play the whole recording.")
    p.add_argument("--max-steps", type=int, default=0,
                   help="Cut the video after this many steps (the baseline's fixed trajectory length); 0 = the whole recording.")
    p.add_argument("--crop", type=int, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                   help="Crop the camera image to this pixel box (full-resolution x0 y0 x1 y1) before drawing, e.g. to focus on the object and the jig.")
    p.add_argument("--layout", default="default", choices=["default", "16x9"],
                   help="16x9: a 1280x720 frame for slides (cropped image on the left, label/probability/force bars in a card on the right); use with --crop of aspect about 880:720.")
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--codec", default="mp4v")
    p.add_argument("--reset-wait-seconds", type=float, default=None,
                   help="How long to suppress evaluation after a sustained "
                        "success (the model is never queried during this "
                        "window, matching real training's _reset_robot() "
                        "back-off-then-recontact motion). Defaults to "
                        "--task's RESET_DEFAULT.episode_reset_wait_seconds "
                        "(the SAME value that task's env waits, per "
                        "episode, on real hardware).")
    return p.parse_args()


def main():
    args = _parse_args()

    place_config = PLACE_CONFIGS[args.task]
    reward_cfg = place_config.DEFAULT
    checkpoint_path = args.checkpoint or reward_cfg.checkpoint_path
    reset_wait_seconds = (
        args.reset_wait_seconds
        if args.reset_wait_seconds is not None
        else place_config.RESET_DEFAULT.episode_reset_wait_seconds
    )

    episodes = _expand_inputs(args.input)
    if not episodes:
        sys.exit(f"No .npz inputs found for: {args.input}")

    logger.info(f"Checkpoint          : {checkpoint_path}")
    logger.info(f"success_prob_threshold={reward_cfg.success_prob_threshold}  "
               f"success_window={reward_cfg.success_window}  "
               f"grace_period_seconds={reward_cfg.grace_period_seconds}")
    logger.info(f"reset_wait_seconds={reset_wait_seconds} (evaluation suppressed this long "
               f"after a sustained success)")
    logger.info(f"Episodes ({len(episodes)}) -> {args.output_dir}")

    predictor = InsertionGruPredictor(Path(checkpoint_path), device=reward_cfg.device)

    n_ok = 0
    for i, episode_path in enumerate(episodes, 1):
        logger.info(f"[{i}/{len(episodes)}] {episode_path.name}")
        try:
            rgb, twist, wrench, timestamps = _load_episode(episode_path, args.twist_source)
            results = replay_with_episode_resets(
                predictor, twist, wrench, timestamps, reward_cfg, reset_wait_seconds, args.single_episode)
            if args.crop:
                x0, y0, x1, y1 = args.crop
                rgb = rgb[:, y0:y1, x0:x1]
            keep = len(results)
            if args.max_steps:
                keep = min(keep, args.max_steps)
            if args.stop_after_success_seconds is not None:
                first = next((r.frame_idx for r in results if r.decided), None)
                if first is not None:
                    keep = min(keep, first + 1 + int(round(args.stop_after_success_seconds * args.fps)))
            if keep < len(results):
                results, rgb, wrench, timestamps = results[:keep], rgb[:keep], wrench[:keep], timestamps[:keep]
            output_path = args.output_dir / f"{episode_path.stem}_reward_replay.mp4"
            written = generate_reward_replay_video(
                episode_path, results, rgb, wrench, timestamps, reward_cfg,
                output_path, fps=args.fps, codec=args.codec, layout=args.layout,
            )
            if written:
                n_ok += 1
        except Exception as e:
            logger.error(f"  failed on {episode_path.name}: {e}")

    logger.info(f"Done: {n_ok}/{len(episodes)} video(s) written to {args.output_dir}")


if __name__ == "__main__":
    main()
