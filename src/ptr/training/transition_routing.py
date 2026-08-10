"""Shared routing rule for one ``MmtOnlineRlEnv.step()`` transition.

Single source of truth for "does this step's transition go to the online replay
buffer, the demo/intervention buffer, or get skipped" — used by both
``mmt_online_rl.py``'s real actor loop and the test scripts that exercise the same
logic (``test_action_attribution.py``, ``test_onlinerl_loop.py``), so the rule can't
drift between the two the way ``PickEnv.normalize_action`` (formerly
``pick_config.normalize_action``) once did against the real
``executed_parts_reference_motions`` field.
"""
from __future__ import annotations


def classify_transition(info: dict) -> str:
    """Classify one step's ``info`` dict from ``MmtOnlineRlEnv.step()``.

    Returns:
        "demo": a server-side teleop intervention (``info["intervene_action"]``) —
            route to both the online and the demo/intervention buffer.
        "skip": a pure safety-latch hold (``info["expert_control"]`` with no
            intervention) — not a policy transition, don't store it.
        "online": a normal policy (or random-exploration) step — online buffer only.
    """
    if "intervene_action" in info:
        return "demo"
    if info.get("expert_control"):
        return "skip"
    return "online"
