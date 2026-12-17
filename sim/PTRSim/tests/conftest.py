import pytest

from config.ptrsim_config import PTRSimConfig
from envs.ptrsim_env import PTRSimEnv


@pytest.fixture
def make_env():
    def _make(**kwargs):
        cfg = PTRSimConfig(**kwargs)
        return PTRSimEnv(cfg)
    return _make
