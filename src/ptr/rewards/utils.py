import sys
from pathlib import Path

# Make ``src.ptr...`` importable when this file is run/loaded outside the trainer
# (mirrors the _REPO_ROOT bootstrap in envs/*_env.py and rewards/*/*.py).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.path_config import PROJECT_ROOT, DATA_DIR, absjoin

import numpy as np


# --- Frame transforms ---------------------------------------------------------
def wrench_tool_to_chassis(wrench: np.ndarray, chassis_T_tool: np.ndarray) -> np.ndarray:
    """Rotate a wrench from the TOOL (gripper_tip) frame into the CHASSIS frame.

    Reproduces ZZK's ``wrench_at_gripper_tip_in_chassis`` from the tool-frame
    wrench: same application point (gripper tip), just re-expressed in the chassis
    orientation, so the force and torque vectors are each rotated by the tool pose's
    rotation (no moment-arm term, since the point is unchanged). Use this when the
    only F/T source is tool-frame (e.g. the last sample of the wrench buffer); if
    ``wrench_at_gripper_tip_in_chassis`` is already in the status, use that directly.

    Args:
        wrench: (6,) or (N, 6) ``[fx, fy, fz, tx, ty, tz]`` in the tool frame.
        chassis_T_tool: (6,) pose ``[x, y, z, rx, ry, rz]`` of the gripper tip in the
            chassis frame (e.g. ``obs["cartesian"]["chassis_T_<arm>_gripper_tip"]``).
            Rotation is euler ``"xyz"`` — the ZZK status convention (see
            insertion_detection/preprocess/pose_features.py). Only ``[rx, ry, rz]`` is used.

    Returns:
        Wrench in the chassis frame, same shape as ``wrench``.

    Note: "chassis" is gravity-aligned only when the base is level. For a tilted
    base, rotate to local/global (via ``local_T_chassis`` / ``global_T_local``) instead.
    """
    from scipy.spatial.transform import Rotation

    w = np.asarray(wrench, dtype=np.float32)
    single = w.ndim == 1
    w = w.reshape(1, 6) if single else w
    rot = Rotation.from_euler("xyz", np.asarray(chassis_T_tool, np.float32)[3:6]).as_matrix()
    out = np.empty_like(w)
    out[:, :3] = w[:, :3] @ rot.T   # rotate force  (v_chassis = R @ v_tool)
    out[:, 3:] = w[:, 3:] @ rot.T   # rotate torque
    return out[0] if single else out


def wrench_sensor_to_gripper_tip(wrench: np.ndarray,
                                 gripper_tip_T_sensor: np.ndarray) -> np.ndarray:
    """Transform a wrench from the F/T SENSOR frame into the GRIPPER TIP (TCP)
    frame, given the sensor's pose expressed in the gripper-tip frame.

    Unlike ``wrench_tool_to_chassis`` (same physical point, orientation-only),
    the sensor and gripper tip are DIFFERENT points (the sensor sits between
    the gripper and the last arm link), so this includes the moment-arm cross
    term for torque -- matches
    ``insertion_detection_behavior_npz_ripper.cc::SaveWrenchBuffer``'s
    ``wrench_at_tcp`` exactly: ``F_tip = R @ F_sensor``,
    ``T_tip = R @ T_sensor + t x F_tip``, where ``(R, t) = gripper_tip_T_sensor``.

    Since the sensor mount is rigid (fixed relative pose, independent of arm
    pose), the SAME ``gripper_tip_T_sensor`` from a single status tick applies
    to every sample in that tick's higher-rate wrench buffer -- so this is
    exactly how to turn ``{arm}_arm_wrench_buffer`` (sensor frame, 200 Hz) into
    a genuine gripper-tip-frame window, matching the training data's
    ``wrench_at_TCP`` (see docs/reward_classifier_state_based.md).

    Args:
        wrench: (6,) or (N, 6) ``[fx, fy, fz, tx, ty, tz]`` in the sensor frame
            (e.g. a single ``"wrench"`` sample or the full
            ``"{arm}_arm_wrench_buffer"``).
        gripper_tip_T_sensor: (6,) ``[x, y, z, rx, ry, rz]`` pose of the F/T
            sensor frame expressed in the gripper-tip frame (see ZzkApiClient's
            ``gripper_tip_T_{arm}_arm_force_sensor``) -- fixed/rigid, so the
            same value applies across an entire wrench-buffer window.

    Returns:
        Wrench in the gripper-tip frame, same shape as ``wrench``.
    """
    from scipy.spatial.transform import Rotation

    w = np.asarray(wrench, dtype=np.float32)
    single = w.ndim == 1
    w = w.reshape(1, 6) if single else w

    pose = np.asarray(gripper_tip_T_sensor, np.float32)
    rot = Rotation.from_euler("xyz", pose[3:6]).as_matrix()
    t = pose[:3]

    out = np.empty_like(w)
    out[:, :3] = w[:, :3] @ rot.T                            # F_tip = R @ F_sensor
    out[:, 3:] = w[:, 3:] @ rot.T + np.cross(t, out[:, :3])  # T_tip = R@T_sensor + t x F_tip
    return out[0] if single else out


def finite_diff_twist(past_pose6: np.ndarray, current_pose6: np.ndarray,
                      dt: float) -> np.ndarray:
    """Proper SO(3) finite-difference twist between two poses of the SAME
    frame, expressed in the PAST pose's own frame axes (e.g. gripper-tip/TCP
    frame, if both poses are ``chassis_T_<arm>_gripper_tip`` samples).

    Matches ``insertion_detection_behavior_npz_ripper.cc``'s
    ``ComputeFiniteDifference`` exactly (angle-axis of the relative rotation),
    NOT a naive per-component diff of ``[x, y, z, roll, pitch, yaw]`` -- that
    approximation is only valid for small per-step rotations and is what
    ``MmtOnlineRlEnv._finite_diff_twist`` used before this helper existed (see
    its own TODO).

    Args:
        past_pose6: (6,) ``[x, y, z, roll, pitch, yaw]`` pose at ``t - dt``.
        current_pose6: (6,) ``[x, y, z, roll, pitch, yaw]`` pose at ``t``, same
            frame as ``past_pose6``.
        dt: time between the two samples (s). ``insertion_detection`` used a
            2-output-step lookback (0.4 s at 5 Hz), not a single-step diff --
            match that spacing if twist magnitudes need to line up with a
            model trained on that data.

    Returns:
        (6,) twist ``[vx, vy, vz, wx, wy, wz]`` in the PAST pose's own frame
        axes. Rotate by the past pose's rotation matrix to re-express in the
        parent (e.g. chassis) frame instead, if ever needed.
    """
    from scipy.spatial.transform import Rotation

    past_pose6 = np.asarray(past_pose6, np.float64)
    current_pose6 = np.asarray(current_pose6, np.float64)

    r_past = Rotation.from_euler("xyz", past_pose6[3:6])
    r_curr = Rotation.from_euler("xyz", current_pose6[3:6])

    r_rel = r_past.inv() * r_curr                                    # past_T_current rotation
    t_rel = r_past.inv().apply(current_pose6[:3] - past_pose6[:3])   # past_T_current translation
    rotvec = r_rel.as_rotvec()                                       # axis * angle

    twist = np.empty(6, np.float32)
    twist[:3] = t_rel / dt
    twist[3:] = rotvec / dt
    return twist


# --- Suffix convention: clean_wrench.py -> _clean, trim_episode.py -> _contact -
CLEAN_TAG = "_clean"
CONTACT_TAG = "_contact"

# --- Episode-listing helpers (single source of truth for the suffix logic) -----
def list_raw() -> list[Path]:
    """Unprocessed demos: no _clean / _contact tag in the name."""
    return sorted(
        p for p in DATA_DIR.glob("*.npz")
        if CLEAN_TAG not in p.stem and CONTACT_TAG not in p.stem
    )


def list_cleaned() -> list[Path]:
    """Cleaned but not yet trimmed (episode_*_clean.npz)."""
    return sorted(DATA_DIR.glob("*_clean.npz"))


def list_contact() -> list[Path]:
    """Final trimmed episodes to label + train on (episode_*_contact.npz)."""
    return sorted(DATA_DIR.glob("*_contact.npz"))


def unprocessed_for_clean() -> list[Path]:
    """Raw episodes that do not yet have a ``*_clean.npz`` output."""
    return [p for p in list_raw()
            if not (DATA_DIR / f"{p.stem}{CLEAN_TAG}.npz").exists()]


def unprocessed_for_trim() -> list[Path]:
    """Cleaned episodes that do not yet have a ``*_contact.npz`` output."""
    return [p for p in list_cleaned()
            if not (DATA_DIR / f"{p.stem}{CONTACT_TAG}.npz").exists()]

def inspect_raw_episode(paths:list[Path]) -> None:
    for p in paths:
        d = np.load(p, allow_pickle=True)          # lazy; arrays load on access
        T = d["timestamp"].shape[0]
        s = d["success"].astype(bool).reshape(-1)
        w = d["wrench_at_TCP"].shape                # (T, 40, 6) expected
        has_rgb = "rgb" in d.files
        print(f"{p.name:34s} T={T:5d}  wrench={str(w):16s}  "
            f"success={int(s.sum()):5d}/{len(s)}  rgb={'yes' if has_rgb else 'no'}  "
            f"{p.stat().st_size/1e6:7.1f} MB")
        
def inspect_labeled_episode(paths:list[Path]) -> None:
    n_ok = 0
    for p in paths:
        d = np.load(p, allow_pickle=True)          # lazy; arrays load on access
        s = d["success"].astype(bool).reshape(-1)
        both = bool(s.any() and (~s).any())
        n_ok += both
        print(f"{p.name:40s} success={int(s.sum()):4d}/{len(s)}  "
            f"{'OK' if both else 'NOT LABELED / single-class'}")
    print(f"\n{n_ok}/{len(paths)} labeled")


# --- Step 2: despike the wrench (isolated F/T glitches) -----------------------
# Ported from libs/insertion_detection/scripts/clean_wrench.py (detect_outliers +
# interpolate_outliers + the clean_wrench wrapper, verbatim) so preprocessing no
# longer depends on that submodule. The rest of that file (process_episode, the
# visualize/CLI helpers) isn't needed here -- clip_demo only ever calls
# clean_wrench() on the raw (T, 40, 6) wrench array below.
def _detect_wrench_outliers(signal: np.ndarray, threshold_std: float = 5.0,
                            abs_threshold: float | None = None, window: int = 5) -> np.ndarray:
    """Flag isolated single-sample spikes in a 1-D signal via a local rolling-MAD
    jump test, refined to reject legitimate step changes (see module docstring).
    Returns a boolean mask, True = outlier."""
    L = len(signal)
    if L < 3:
        return np.zeros(L, dtype=bool)

    diff = np.diff(signal)
    half_w = window // 2
    padded_diff = np.pad(np.abs(diff), (half_w, half_w), mode="edge")
    rolling_mad = np.array([
        np.median(padded_diff[i:i + window]) for i in range(len(diff))
    ])
    rolling_mad = np.clip(rolling_mad, 1e-6, None)

    spike_mask = (np.abs(diff) > abs_threshold if abs_threshold is not None
                  else np.abs(diff) > threshold_std * rolling_mad)

    outlier_mask = np.zeros(L, dtype=bool)
    for i in range(len(spike_mask)):
        if spike_mask[i]:
            outlier_mask[i + 1] = True   # index i+1 is where the spike lands

    # Refine: a jump-up-then-down pair should flag only the middle (isolated) sample.
    refined = np.zeros(L, dtype=bool)
    for i in range(1, L - 1):
        if outlier_mask[i]:
            pre, post, curr = signal[i - 1], signal[min(i + 1, L - 1)], signal[i]
            neighbor_range = abs(post - pre)
            deviation = abs(curr - pre) + abs(curr - post)
            if deviation > 2 * neighbor_range + rolling_mad[min(i, len(rolling_mad) - 1)] * threshold_std:
                refined[i] = True
    if outlier_mask[-1] and L >= 2 and abs(signal[-1] - signal[-2]) > threshold_std * rolling_mad[-1]:
        refined[-1] = True
    return refined


def _interpolate_wrench_outliers(signal: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace flagged samples with linear interpolation from clean neighbors."""
    cleaned = signal.copy()
    outlier_indices = np.where(mask)[0]
    if len(outlier_indices) == 0:
        return cleaned
    clean_indices = np.where(~mask)[0]
    if len(clean_indices) < 2:
        return cleaned
    cleaned[outlier_indices] = np.interp(outlier_indices, clean_indices, signal[clean_indices])
    return cleaned


def clean_wrench(wrench: np.ndarray, threshold_std: float = 5.0,
                  abs_threshold: float | None = None, window: int = 5
                  ) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """Despike a (T, N, 6) or (T, 6) wrench array: reshape to a continuous
    per-channel timeline, flag+interpolate isolated spikes on each of the 6
    F/T channels independently. Returns (cleaned, total_outliers, per_channel_masks)."""
    original_shape = wrench.shape
    if wrench.ndim == 3:
        T, N, C = wrench.shape
        wrench_flat = wrench.reshape(T * N, C)
    elif wrench.ndim == 2:
        _, C = wrench.shape
        wrench_flat = wrench.copy()
    else:
        raise ValueError(f"Unexpected wrench shape: {wrench.shape}")

    cleaned_flat = np.empty_like(wrench_flat)
    total_outliers = 0
    per_channel_masks = []
    for c in range(C):
        signal = wrench_flat[:, c].astype(np.float64)
        mask = _detect_wrench_outliers(signal, threshold_std=threshold_std,
                                       abs_threshold=abs_threshold, window=window)
        total_outliers += mask.sum()
        per_channel_masks.append(mask)
        cleaned_flat[:, c] = _interpolate_wrench_outliers(signal, mask)

    return cleaned_flat.reshape(original_shape), int(total_outliers), per_channel_masks


# --- Step 3: trim/segment to contact phase -------------------------------------
# Adapted from notebooks/train_success_classifier.ipynb (cell `clip_demo`):
#   Step 3 = trim to the contact/insertion phase (segment a long merged demo into
#            per-attempt clips) -> `<orig>_seg{k}_clean_contact.npz`
def _tcp_speed_mps(arr: dict, T: int):
    """Per-frame TCP linear speed in m/s, or ``None`` if velocity is absent.

    Uses the compliance-free measured action (same source as the video overlay,
    which stores velocity in m/s).
    """
    for key in ("arm_action_without_compliance_tcp", "arm_action_without_compliance"):
        v = arr.get(key)
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == T:
            return np.linalg.norm(v[:, :3].astype(np.float32), axis=1)
    return None


def _trim_still(s, e, active, keep, pad, min_still):
    """Shrink a segment ``[s, e]`` inward past sustained still (no-motion) ends.

    Removes a trailing (and/or leading) run of frames where ``active`` is False,
    but only if that still run is at least ``min_still`` frames long, and never
    trims into a frame flagged in ``keep`` (labeled-success guard). ``pad`` still
    frames are retained next to the last/first moving frame for context.
    """
    seg_active = np.where(active[s:e + 1])[0]
    if seg_active.size == 0:
        return s, e                          # no motion anywhere -> leave as-is
    first_act, last_act = s + seg_active[0], s + seg_active[-1]

    ns, ne = s, e
    if (e - last_act) >= min_still:          # sustained still tail
        ne = min(e, last_act + pad)
    if (first_act - s) >= min_still:         # sustained still lead-in
        ns = max(s, first_act - pad)

    # Hard safety: never drop a labeled-success frame.
    seg_keep = np.where(keep[s:e + 1])[0]
    if seg_keep.size:
        ns = min(ns, s + seg_keep[0])
        ne = max(ne, s + seg_keep[-1])
    return ns, ne


def clip_demo(orig, out_dir, force_thr=3.0, gap=10, min_len=10, pad=15,
              despike=True, compress=False, vel_thr=None, min_still=25) -> list[Path]:
    """Clip a long merged demo into short per-attempt episodes that INCLUDE rgb.

    Despikes the wrench (Step 2) then keeps only the contact regions, writing each
    clip to ``<out_dir>/<orig>_seg{k}_clean_contact.npz`` with every array (incl.
    rgb) sliced to that region. Loads the full rgb ONCE (memory-heavy), so run this
    a single time per demo.

    Args:
        orig: path to a raw ``episode_XXX.npz``.
        out_dir: directory to write the ``*_seg{k}_clean_contact.npz`` clips into.
        force_thr: |F| threshold (N) that defines contact.
        gap: bridge contact runs separated by fewer than this many steps.
        min_len: drop contact runs shorter than this many steps.
        pad: steps of padding added on each side of a kept run before merging.
        despike: run ``clean_wrench`` on the wrench before segmenting.
        compress: use ``np.savez_compressed`` (smaller, slower) instead of ``np.savez``.
        vel_thr: if set (m/s), also trim sustained *still* frames (|v| < vel_thr)
            from each segment's leading/trailing ends — e.g. the long "robot holds
            still while pressing" tail that force-only clipping keeps. ``None``
            (default) disables velocity trimming (original behavior). Labeled-success
            frames are never trimmed.
        min_still: minimum length (frames) of a still run before it is trimmed, so
            brief pauses inside a motion are kept (only used when ``vel_thr`` set).

    Returns:
        list of written clip paths.
    """
    orig = Path(orig)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(orig, allow_pickle=True)
    has_rgb = "rgb" in z.files
    print(f"loading arrays{' incl. full rgb (large)' if has_rgb else ''} ...")
    arr = {k: z[k] for k in z.files}          # NOTE: this reads rgb fully

    w = arr["wrench_at_TCP"].astype(np.float32)
    if despike:
        w, n_out, _ = clean_wrench(w); print(f"  despiked {n_out} sample(s)")
    arr["wrench_at_TCP"] = w
    T = w.shape[0]
    fmag = np.linalg.norm(w[:, :, :3].mean(axis=1), axis=1)

    # contact regions: |F|>thr, bridge gaps < `gap`, keep runs >= min_len, pad+merge
    mask = fmag > force_thr; regions = []; i = 0
    while i < T:
        if mask[i]:
            j = i
            while j + 1 < T and (mask[j + 1] or (fmag[j + 1:j + 1 + gap] > force_thr).any()):
                j += 1
            if j - i + 1 >= min_len: regions.append((i, j))
            i = j + 1
        else:
            i += 1
    merged = []
    for s, e in regions:
        iv = [max(0, s - pad), min(T - 1, e + pad)]
        if merged and iv[0] <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], iv[1])
        else:
            merged.append(iv)

    # Optional velocity trim: drop sustained still (no-motion) ends per segment.
    # `vel_thr` of None or 0 disables it (original force-only behavior).
    if vel_thr:
        speed = _tcp_speed_mps(arr, T)
        if speed is None:
            print("  vel_thr set but no velocity field found -> skipping velocity trim")
        else:
            active = speed > vel_thr
            succ = arr.get("success")
            keep = (succ.astype(bool).reshape(-1) if isinstance(succ, np.ndarray)
                    else np.zeros(T, dtype=bool))
            trimmed = []
            for s, e in merged:
                ns, ne = _trim_still(s, e, active, keep, pad, min_still)
                if (ns, ne) != (s, e):
                    print(f"  vel-trim: [{s}-{e}] -> [{ns}-{ne}] "
                          f"(dropped {(ns - s) + (e - ne)} still frame(s))")
                trimmed.append([ns, ne])
            merged = trimmed

    save = np.savez_compressed if compress else np.savez
    outs = []
    for k, (s, e) in enumerate(merged):
        sub = {kk: (v[s:e + 1] if isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == T else v)
               for kk, v in arr.items()}                 # rgb sliced along with everything
        out = out_dir / f"{orig.stem}_seg{k:02d}_clean_contact.npz"
        save(out, **sub); outs.append(out)
        rgb_n = sub["rgb"].shape[0] if "rgb" in sub else 0
        print(f"  seg{k:02d}: steps {s}-{e} ({e-s+1}, rgb={rgb_n}) -> {out.name} "
              f"({out.stat().st_size/1e6:.1f} MB)")
    return outs


def preprocess_episodes(paths: list[Path], out_dir, skip_existing: bool = True,
                        **clip_kwargs) -> list[Path]:
    """Run ``clip_demo`` (Step 2 + 3) over each raw episode, return all clips.

    Idempotent when ``skip_existing`` is set: an episode whose first clip
    (``*_seg00_clean_contact.npz``) already exists in ``out_dir`` is skipped, so
    re-running only processes newly added demos.
    """
    out_dir = Path(out_dir)
    all_outs: list[Path] = []
    for p in paths:
        p = Path(p)
        existing = sorted(out_dir.glob(f"{p.stem}_seg*{CLEAN_TAG}{CONTACT_TAG}.npz"))
        if skip_existing and existing:
            print(f"{p.name}: {len(existing)} clip(s) exist -> skip")
            all_outs.extend(existing)
            continue
        print(p.name)
        all_outs.extend(clip_demo(p, out_dir, **clip_kwargs))
    return all_outs
   