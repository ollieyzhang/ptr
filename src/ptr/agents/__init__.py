"""Learning policies — offline IL, interactive IL, online RL — behind one interface.

Every agent implements ``base.py`` (``act(obs) -> action``, ``update(batch) -> info``) so
training loops and envs never branch on agent type (README "Design principles").
"""
