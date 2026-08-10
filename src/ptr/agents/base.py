"""The one interface every ptr policy implements.

Offline IL (BC), online RL (SAC/RLPD), and a future VLA all satisfy this contract, so
training loops and envs never branch on agent type (README "Design principles" #2).

Note on JAX agents: we build on ``serl_launcher``'s ``SACAgent``, which is an *immutable*
``flax.struct.PyTreeNode`` — ``update`` returns a **new** agent rather than mutating in
place. The interface reflects that (``update`` returns ``(agent, info)``).
"""
from __future__ import annotations

from typing import Any, Protocol, Tuple, runtime_checkable

# Loose aliases for now; tighten to jax.Array / gym spaces once deps are declared.
Observation = Any
Action = Any
Batch = Any
InfoDict = dict


@runtime_checkable
class Agent(Protocol):
    """Structural interface for all ptr policies.

    Implemented by ``ptr.agents.rl.sac``/``rlpd`` (wrapping serl_launcher ``SACAgent``),
    ``ptr.agents.imitation.bc``, etc. Kept as a Protocol (not an ABC) because JAX agents
    are PyTreeNodes and compose poorly with ABC inheritance.
    """

    def act(
        self,
        observations: Observation,
        *,
        seed: int | None = None,
        deterministic: bool = False,
    ) -> Action:
        """Return an action for ``observations`` (batched or single).

        ``deterministic=True`` selects the policy mean (evaluation); otherwise samples.
        Maps onto serl_launcher ``SACAgent.sample_actions``.
        """
        ...

    def update(self, batch: Batch) -> Tuple["Agent", InfoDict]:
        """One gradient step on ``batch``; returns the updated agent + a metrics dict.

        For RLPD the high-UTD / critic-only schedule and 50/50 symmetric batch are the
        *learner loop's* responsibility (``ptr.training.learner``), not this method.
        """
        ...


# TODO(ptr): decide the checkpoint contract (save/restore) — likely thin wrappers over
#   flax.training.checkpoints / orbax, living in ptr.utils.checkpoint rather than here.
# TODO(ptr): add a `make_agent(config, observation_space, action_space)` dispatcher
#   (agents/__init__.py) that returns the right Agent by `config.agent.name`
#   ("rlpd" -> ptr.agents.rl.rlpd, "sac" -> .sac, "bc" -> ptr.agents.imitation.bc).
