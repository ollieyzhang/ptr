"""The per-episode arm reset of the tzkm0004 place envs has NO planned (collision-free return-to-posture) move (2026-12-01)."""
import numpy as np
import pytest

from src.ptr.envs import mmt_online_rl_place_large_env as large_mod
from src.ptr.envs import mmt_online_rl_place_middle_env as middle_mod
from src.ptr.envs import mmt_online_rl_place_small_env as small_mod


def _types(phases):
    return [p.type for p in phases]


def test_no_planned_phase_in_any_reset_sequence():
    for name, seq in (("small calibrating", small_mod.CALIBRATING_ARM_MOVE_PHASES),
                      ("small steady", small_mod.RESET_ARM_MOVE_PHASES),
                      ("middle", middle_mod.RESET_ARM_MOVE_PHASES),
                      ("large", large_mod.RESET_ARM_MOVE_PHASES)):
        assert "planned" not in _types(seq), name


def test_phase_order():
    assert _types(small_mod.CALIBRATING_ARM_MOVE_PHASES) == ["manual_relative", "demonstration"]
    assert _types(small_mod.RESET_ARM_MOVE_PHASES) == ["manual_relative", "demonstration"]
    assert _types(large_mod.RESET_ARM_MOVE_PHASES) == ["manual_relative", "demonstration", "manual_relative"]
    assert _types(middle_mod.RESET_ARM_MOVE_PHASES) == ["manual_relative", "demonstration", "manual_relative"][:len(middle_mod.RESET_ARM_MOVE_PHASES)]


def test_small_calibrating_variant_only_adds_the_calibration_flag():
    bias = (0.0,) * 6
    cal = small_mod._arm_move_phases_for_reset(True, bias)
    steady = small_mod._arm_move_phases_for_reset(False, bias)
    assert _types(cal) == _types(steady) == ["manual_relative", "demonstration"]
    assert [p.perform_mobile_base_calibration for p in cal] == [False, True]
    assert [p.perform_mobile_base_calibration for p in steady] == [False, False]


def test_large_phases_for_reset_keep_the_bias_on_the_demonstration_only():
    bias = (0.01, -0.01, 0.0, 0.0, 0.0, 0.05)
    phases = large_mod._arm_move_phases_for_reset(bias)
    assert "planned" not in _types(phases)
    demo = [p for p in phases if p.type == "demonstration"][0]
    assert tuple(demo.target_bias) == pytest.approx(bias)
