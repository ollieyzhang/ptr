"""``grasp_v0`` — magnetic-gripper object grasping (Stage A).

Design choices (docs/mmt_zebase_online_rl.md §2):
  * Reward = rule-based F/T **payload detection** after magnet-engage + lift — no learned
    classifier, no vision needed to close the loop. Hard to reward-hack.
  * Magnet is **scripted** (auto-engage), so the policy action stays continuous EE-delta
    only — plain RLPD, no grasp critic.
  * Policy starts **state-based** (proprio + wrench); wrist cameras are wired in the obs
    config for later but not fed to the encoder yet.
  * Reset is handled by our model-based reset method (owned by ptr.envs.reset), so the
    loop runs unattended.
"""
from __future__ import annotations

from ptr.configs.base import (
    ActionConfig,
    AgentConfig,
    Config,
    EmbodimentConfig,
    EncoderConfig,
    ObservationConfig,
    RewardConfig,
    TrainingConfig,
)


def grasp_v0() -> Config:
    return Config(
        name="grasp_v0",
        embodiment=EmbodimentConfig(
            arms=1, gripper="magnetic", base="fixed", active_arm="right", park_posture="home",
        ),
        obs=ObservationConfig(
            image_keys=["wrist_1", "wrist_2"],       # wired for later; encoder is state-based for now
            proprio_keys=["tcp_pose", "tcp_vel", "wrench"],
        ),
        action=ActionConfig(
            action_dim=6,
            action_scale_translation_m=0.01,
            action_scale_rotation_rad=0.05,
            control_hz=10.0,
            magnet_controlled_by_policy=False,       # scripted magnet
        ),
        encoder=EncoderConfig(image_encoder="none", proprio_encoder="mlp"),  # start state-based
        agent=AgentConfig(
            name="rlpd",
            num_qs=10, num_min_qs=2, critic_layer_norm=True,  # faithful RLPD
            backup_entropy=False,                    # sparse success reward
            utd_ratio=4,
            offline_ratio=0.5,                       # symmetric demo/online sampling
        ),
        reward=RewardConfig(
            type="ft_payload",
            payload_force_threshold_n=2.0,           # tune to the object's weight
            terminate_on_success=True,
        ),
        training=TrainingConfig(max_steps=50_000, start_training=1_000),
        seed=0,
        max_episode_steps=100,
        demo_path="data/demos/grasp_v0.pkl",
        checkpoint_dir="data/checkpoints/grasp_v0",
        video_dir="data/videos/grasp_v0",
    )
