"""RLPD agent (JAX) — the RLPD-mode configuration over ``sac.py``.

Target of this module
    RLPD is not a different agent class: it is SAC with a specific set of knobs
    (large critic ensemble + random-subset min targets + critic LayerNorm + high UTD +
    50/50 symmetric sampling). Since serl_launcher's ``SACAgent`` already supports all of
    these, this module's job is small and precise:
      1. **Validate** that an ``AgentConfig`` actually expresses faithful RLPD (the §5.2
         checklist) — this is where we guard against silently degrading to vanilla SAC.
      2. **Delegate** construction to ``ptr.agents.rl.sac.make_sac_agent``.

    See docs/mmt_zebase_online_rl.md §5.1 (framework), §5.2 (the checklist).

What this module can and cannot check
    Config-level invariants (ensemble size, subsample, LayerNorm, entropy backup, UTD,
    symmetric ratio) are checked here. The remaining §5.2 items — actor loss uses the
    *mean* over the ensemble, ``log_std`` is clipped to [-20, 2], and the UTD loop is
    *critic-only* with a single actor/temp update — are properties of serl_launcher's
    ``SACAgent`` (trusted) and of ``ptr.training.learner`` (the loop), not of this config.
"""
from __future__ import annotations

from typing import Any

from ptr.configs.base import AgentConfig, Config
from ptr.agents.rl.sac import make_sac_agent


def assert_faithful_rlpd(agent: AgentConfig) -> None:
    """Raise ``ValueError`` if ``agent`` does not express faithful RLPD (docs §5.2).

    This is the config half of the checklist; call it before building the agent so a
    misconfigured run fails loudly instead of quietly training vanilla SAC.
    """
    problems: list[str] = []

    if agent.num_qs < 2:
        problems.append(f"num_qs={agent.num_qs}: critic ensemble must be >= 2 (RLPD paper default 10).")
    if agent.num_min_qs is None:
        problems.append("num_min_qs is None: RLPD needs a subset-min size (paper default 2).")
    elif agent.num_min_qs > agent.num_qs:
        problems.append(f"num_min_qs={agent.num_min_qs} must be <= num_qs={agent.num_qs}.")
    elif agent.num_qs <= 2 and agent.num_min_qs >= agent.num_qs:
        problems.append(
            f"num_qs={agent.num_qs}, num_min_qs={agent.num_min_qs}: min over a size-2 ensemble is "
            "SAC clipped double-Q, not RLPD. Use a larger ensemble (e.g. num_qs=10) and/or a "
            "smaller subsample (e.g. num_min_qs=2)."
        )
    if not agent.critic_layer_norm:
        problems.append("critic_layer_norm=False: RLPD relies on LayerNorm on the critic.")
    if agent.utd_ratio < 1:
        problems.append(f"utd_ratio={agent.utd_ratio}: must be >= 1 (RLPD uses a high UTD).")
    if not (0.0 < agent.offline_ratio < 1.0):
        problems.append(
            f"offline_ratio={agent.offline_ratio}: RLPD mixes offline+online each batch "
            "(0.5 = symmetric); 0 or 1 defeats symmetric sampling."
        )

    if problems:
        raise ValueError(
            "AgentConfig is not faithful RLPD (docs/mmt_zebase_online_rl.md §5.2):\n  - "
            + "\n  - ".join(problems)
        )


def warn_rlpd_advisories(agent: AgentConfig) -> list[str]:
    """Non-fatal advisories (returned, not raised) — e.g. entropy backup on sparse reward."""
    notes: list[str] = []
    if agent.backup_entropy:
        notes.append(
            "backup_entropy=True: RLPD turns entropy backup OFF for sparse success reward "
            "(AntMaze/Adroit/robot). Consider False."
        )
    if agent.num_qs < 10:
        notes.append(f"num_qs={agent.num_qs} < 10 (paper default). Valid, but less ensemble diversity.")
    return notes


def make_rlpd_agent(
    config: Config,
    sample_obs: Any,
    sample_action: Any,
    *,
    seed: int = 0,
    strict: bool = True,
) -> Any:
    """Validate the config as faithful RLPD, then build the agent via ``make_sac_agent``.

    Args mirror ``ptr.agents.rl.sac.make_sac_agent``. ``strict=True`` enforces the §5.2
    checklist (recommended); the RLPD knobs themselves already live in ``config.agent``.
    """
    if strict:
        assert_faithful_rlpd(config.agent)
    # Advisories are surfaced by the caller / logger; see warn_rlpd_advisories.
    # TODO(ptr): route warn_rlpd_advisories(config.agent) through ptr.utils logging.
    return make_sac_agent(config, sample_obs, sample_action, seed=seed)
