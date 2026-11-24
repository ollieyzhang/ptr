"""FtHoleGruPredictor (rewards/place/ft_hole_gru.py): the step-by-step live output equals the full-sequence offline scoring of the same F/T-only per-hole model on a recorded clip, and
PlaceFusionSuccessClassifier builds from the run folder (hole names, no camera input, sustained-min success rule). No robot."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RUN = Path("data/pooled_large_middle_ft/runs/ft_hole/stateful_gru_wrench_enc_20261110_114104")
CLIPS = sorted(Path("data/place_middle_cam/episodes/training_all_conditions/dataset").glob("*_clean_contact.npz"))
needs_data = pytest.mark.skipif(not (RUN / "model_final.pt").exists() or not CLIPS, reason="model / clips not in data/")


@needs_data
def test_step_by_step_equals_offline_scoring():
    from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode
    from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor
    from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA
    pred = FtHoleGruPredictor(RUN)
    ep = load_twist_wrench_episode(CLIPS[3], wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False,
                                   demonstrated_chassis_t_eef_target=None)
    z = pred.scaler.transform(ep["features"]).astype(np.float32)
    with torch.no_grad():
        offline = torch.sigmoid(pred.model(torch.from_numpy(z).unsqueeze(0)).squeeze(0)).numpy()
    raw = np.load(CLIPS[3], allow_pickle=True)
    assert offline.shape[1] == 2 and pred.hole_names == ["A", "B"]
    # the live path: RAW twist and wrench of every tick through update() (it applies the causal high-pass, scaler and one GRU step itself)
    raw_ep = load_twist_wrench_episode(CLIPS[3], wrench_transform=lambda w: w, twist_source=TWIST_SOURCE, use_pose=False, demonstrated_chassis_t_eef_target=None)
    f = raw_ep["features"]
    assert f.shape == ep["features"].shape and f.shape[1] == 6 + 240
    pred.reset()
    live = np.stack([pred.update(f[i, :6], f[i, 6:].reshape(40, 6)) for i in range(len(f))])
    assert np.allclose(live, offline, atol=1e-4), float(np.abs(live - offline).max())


@needs_data
def test_fusion_classifier_builds_from_the_ft_run_and_applies_the_rule():
    from src.ptr.rewards.place.place_fusion_success_classifier import PlaceFusionSuccessClassifier
    r = PlaceFusionSuccessClassifier(run_dir=RUN, arm="right", success_window=3, grace_period_seconds=0.0)
    assert r.hole_names == ["A", "B"] and r.vision_dim == 0 and r._predictor.use_pose is False
    r._predictor.update = lambda twist, wrench, pose, vision: np.array([0.9, 0.9], np.float32)
    r.gripper_tip_twist = lambda obs, dt: np.zeros(6, np.float32)
    r._wrench_window = lambda obs: np.zeros((40, 6), np.float32)
    outs = [r.is_success({"timestamp": t * 200_000_000}) for t in range(1, 5)]
    assert outs == [False, False, True, True]                           # min >= 0.85 for 3 consecutive steps
    r._predictor.update = lambda twist, wrench, pose, vision: np.array([0.95, 0.2], np.float32)
    assert r.is_success({"timestamp": 5 * 200_000_000}) is False and abs(r.reward({"timestamp": 5 * 200_000_000}) - 0.575) < 1e-6
