"""SAC agent (JAX) — a thin wrapper over serl_launcher's ``SACAgent``.

Target of this module
    Build and return a configured ``serl_launcher.agents.continuous.sac.SACAgent`` from a
    ptr ``AgentConfig`` + the env's observation/action spec, so the rest of ptr never
    touches serl_launcher directly (the "hil-serl seam", docs/mmt_zebase_online_rl.md §9).
    ``rlpd.py`` is a thin config layer on top of this that sets the RLPD knobs (§5.1).

Why a wrapper, not a reimplementation
    serl_launcher's ``SACAgent`` is already the faithful, battle-tested implementation
    (auto-temp SAC + REDQ ensemble + critic LayerNorm). We *inherit* it and only translate
    our ``AgentConfig`` into its ``create`` / ``create_pixels`` kwargs. The §5.2 table is a
    validation checklist against this reference, not a spec to re-code.

Field mapping (ptr AgentConfig  ->  SACAgent.create kwargs)
    hidden_dims          -> actor_def / critic_def MLP hidden_dims
    num_qs               -> critic_ensemble_size
    num_min_qs           -> critic_subsample_size          (REDQ random-subset min)
    critic_layer_norm    -> critic network use_layer_norm  (critic only, before activation)
    discount             -> discount
    tau                  -> soft_target_update_rate
    actor/critic/temp_lr -> {actor,critic,temperature}_optimizer_kwargs["learning_rate"]
    backup_entropy       -> backup_entropy
    target_entropy       -> target_entropy (None -> -|A|/2, handled by create)
    obs.image_keys       -> image_keys (+ use create_pixels when encoder is vision)
  NOT here (they belong to the learner loop, ptr.training.learner):
    utd_ratio            -> number of critic-only updates per actor/temp update
    offline_ratio        -> 50/50 demo/online symmetric sampling
    batch_size           -> minibatch size

Status
    Scaffold. Imports of jax / serl_launcher are deferred into the factory so importing
    this module never fails before those deps are installed.
"""
from __future__ import annotations

from typing import Any

from ptr.configs.base import Config


def make_sac_agent(
    config: Config,
    sample_obs: Any,
    sample_action: Any,
    *,
    seed: int = 0,
) -> Any:
    """Construct a serl_launcher ``SACAgent`` configured from ``config``.

    Args:
        config: the resolved task config (uses ``config.agent`` and ``config.obs``).
        sample_obs: one example observation (dict for pixels; array for state) used to
            initialize network shapes.
        sample_action: one example action array (defines the action dim / target entropy).
        seed: PRNG seed for parameter init.

    Returns:
        A ``serl_launcher.agents.continuous.sac.SACAgent`` (a flax PyTreeNode).
    """
    # Deferred imports — these deps are not installed while the package is scaffolding.
    # import jax
    # from serl_launcher.agents.continuous.sac import SACAgent
    # from serl_launcher.utils.launcher import make_sac_pixel_agent  # template for building
    #   the actor/critic/temperature defs; mirror it for the state-based path.

    a = config.agent

    # TODO(ptr): build actor_def / critic_def / temperature_def from `a`:
    #   - MLP backbone with hidden_dims=a.hidden_dims
    #   - critic uses LayerNorm iff a.critic_layer_norm (before activation), actor does NOT
    #   - ensemblize the critic to a.num_qs heads
    #   Reference: serl_launcher.utils.launcher.make_sac_pixel_agent (pixels) and the
    #   state-based equivalent; networks in serl_launcher/networks/actor_critic_nets.py.

    # TODO(ptr): pick create() vs create_pixels() from config.encoder.image_encoder
    #   ("none" -> state-based create(); "resnet-pretrained" -> create_pixels() with
    #   image_keys=config.obs.image_keys and the frozen ResNet-10 encoder from
    #   serl_launcher/vision/resnet_v1.py).

    # TODO(ptr): call SACAgent.create(rng=jax.random.PRNGKey(seed), observations=sample_obs,
    #   actions=sample_action, actor_def=..., critic_def=..., temperature_def=...,
    #   discount=a.discount, soft_target_update_rate=a.tau, backup_entropy=a.backup_entropy,
    #   target_entropy=a.target_entropy, critic_ensemble_size=a.num_qs,
    #   critic_subsample_size=a.num_min_qs,
    #   actor_optimizer_kwargs={"learning_rate": a.actor_lr}, ... )

    # TODO(ptr): wrap the returned SACAgent so it satisfies ptr.agents.base.Agent
    #   (act -> sample_actions; update -> update). The high-UTD / symmetric-sampling schedule
    #   lives in ptr.training.learner, NOT here.

    raise NotImplementedError(
        "ptr.agents.rl.sac.make_sac_agent is not implemented yet — wrap serl_launcher "
        "SACAgent.create per the field mapping in this module's docstring "
        "(docs/mmt_zebase_online_rl.md §5).\n"
        f"[called] task={config.name!r} num_qs={a.num_qs} num_min_qs={a.num_min_qs} "
        f"layer_norm={a.critic_layer_norm} image_encoder={config.encoder.image_encoder!r}"
    )
