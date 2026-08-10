"""Shared configuration schema for every ptr task.

A :class:`Config` is a plain, serializable dataclass tree of *parameters* — it holds no
behavior. Builders elsewhere consume it: ``ptr.envs`` builds the gym env, ``ptr.agents``
builds the policy, ``ptr.rewards`` builds the success/reward function, all selected by the
fields here. This mirrors HIL-SERL's ``DefaultTrainingConfig`` / ``EnvConfig`` split and
keeps configs diffable and framework-agnostic.

Defaults encode the decisions in docs/mmt_zebase_online_rl.md:
  * single arm of the dual-arm platform, base parked (§4.1),
  * magnetic gripper → no learned grasp critic (§4.2),
  * 6-DoF EE Cartesian delta into the compliant controller (§4.3),
  * faithful RLPD agent — ensemble + random-subset min + critic LayerNorm (§5.2),
  * symmetric 50/50 demo/online sampling (§8).
Per-task modules under ``configs/tasks/<task>/config.py`` override what they need.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EmbodimentConfig:
    """Which physical robot the task runs on (docs §4.1)."""
    arms: int = 1                       # use one arm of the dual-arm platform
    gripper: str = "magnetic"           # magnetic | parallel | suction
    base: str = "fixed"                 # fixed | mobile (parked during the task)
    active_arm: str = "right"           # which arm is controlled
    park_posture: str = "home"          # named mmt_zebase posture for base + idle arm


@dataclass
class ObservationConfig:
    """What the policy/reward observe."""
    image_keys: list[str] = field(default_factory=lambda: ["wrist_1", "wrist_2"])
    proprio_keys: list[str] = field(default_factory=lambda: ["tcp_pose", "tcp_vel", "wrench"])
    image_size: tuple[int, int] = (128, 128)
    frame_stack: int = 1


@dataclass
class ActionConfig:
    """6-DoF EE Cartesian delta into the mmt_zebase compliant controller (docs §4.3)."""
    action_dim: int = 6                 # (dx, dy, dz, drx, dry, drz)
    action_scale_translation_m: float = 0.01
    action_scale_rotation_rad: float = 0.05
    control_hz: float = 10.0            # policy rate over the fast compliant inner loop
    magnet_controlled_by_policy: bool = False  # magnetic gripper is scripted, not learned


@dataclass
class ComplianceConfig:
    """HybridCartesianController params + guarded-move safety (see mmt_zebase_compliance_control.md)."""
    force_controlled_axes: list[bool] = field(default_factory=lambda: [False, False, False, False, False, False])
    max_force_n: float = 20.0           # guarded-move force stop
    max_torque_nm: float = 5.0
    robot_padding_m: float = 0.0        # extra collision margin (docs: collision detection)


@dataclass
class EncoderConfig:
    """Representation. Start state-based, add vision once the loop runs (docs §4.4)."""
    image_encoder: str = "none"         # none (state-based) | resnet-pretrained
    proprio_encoder: str = "mlp"


@dataclass
class AgentConfig:
    """RLPD/SAC agent. Defaults are the faithful-RLPD recipe (docs §5.2)."""
    name: str = "rlpd"                  # rlpd | sac | bc
    hidden_dims: tuple = (256, 256)
    num_qs: int = 10                    # RLPD critic ensemble size
    num_min_qs: int = 2                 # REDQ random-subset size for the min target
    critic_layer_norm: bool = True      # RLPD: LayerNorm on the critic only, before activation
    discount: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temp_lr: float = 3e-4
    utd_ratio: int = 4                  # RLPD paper uses up to 20; lower for real-robot throughput
    backup_entropy: bool = False        # off for sparse success reward
    target_entropy: float | None = None  # None -> -|A|/2
    batch_size: int = 256
    offline_ratio: float = 0.5          # symmetric 50/50 demo/online sampling


@dataclass
class RewardConfig:
    """Swappable per-task success/reward source (docs §7)."""
    type: str = "ft_payload"            # ft_payload | ft_gru | image_classifier | multimodal
    checkpoint: str | None = None       # trained classifier ckpt; None for rule-based
    classifier_keys: list[str] = field(default_factory=list)  # image keys for a vision classifier
    success_threshold: float = 0.85     # for learned classifiers
    payload_force_threshold_n: float = 2.0  # ft_payload: added object weight after lift
    terminate_on_success: bool = True


@dataclass
class TrainingConfig:
    """Learner-side training/rollout schedule."""
    max_steps: int = 100_000
    start_training: int = 1_000
    checkpoint_period: int = 5_000
    eval_period: int = 5_000
    replay_buffer_capacity: int = 200_000


@dataclass
class Config:
    """Top-level task config. ``name`` must match the key in configs/registry.py."""
    name: str
    embodiment: EmbodimentConfig = field(default_factory=EmbodimentConfig)
    obs: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    compliance: ComplianceConfig = field(default_factory=ComplianceConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 0
    max_episode_steps: int = 100
    demo_path: str | None = None
    checkpoint_dir: str = "data/checkpoints"
    video_dir: str = "data/videos"
