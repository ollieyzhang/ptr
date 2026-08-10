"""Train success/reward classifiers from labeled data.

STATUS: API contract only. Selects the model by RewardConfig.type — e.g. a wrist-camera
BinaryClassifier (hil-serl lineage) or the F/T StatefulGRU (libs/insertion_detection).
Rule-based rewards (ft_payload) need no training. See docs/mmt_zebase_online_rl.md §7.
"""
from __future__ import annotations

from ptr.configs.base import Config


def train_classifier(
    config: Config,
    data_dir: str,
    out_dir: str,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-4,
    seed: int = 0,
) -> str:
    """Train the task's reward classifier; returns the checkpoint path."""
    if config.reward.type == "ft_payload":
        raise ValueError(
            f"Task {config.name!r} uses a rule-based 'ft_payload' reward — nothing to train. "
            "Set reward.type to 'ft_gru', 'image_classifier', or 'multimodal' to train a model."
        )
    raise NotImplementedError(
        "ptr.rewards.training.train_classifier is not implemented yet — wrap the classifier "
        "architecture (ptr.rewards.image_classifier / force_classifier) and train here.\n"
        f"[called] task={config.name!r} type={config.reward.type!r} data_dir={data_dir!r} "
        f"out_dir={out_dir!r} epochs={epochs}"
    )
