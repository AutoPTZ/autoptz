from __future__ import annotations

import pytest

from autoptz.engine.ptz.virtual import VirtualPTZBackend, VirtualPTZConfig


def test_command_latency_and_inertia_are_modeled() -> None:
    ptz = VirtualPTZBackend(VirtualPTZConfig(command_latency_s=0.1, motor_time_constant_s=0.1))
    ptz.move_velocity(1.0, 0.0)
    assert ptz.advance(0.05).pan == 0.0
    early = ptz.advance(0.10).pan
    later = ptz.advance(0.30).pan
    assert 0.0 < early < later


def test_position_limits_and_presets_are_deterministic() -> None:
    ptz = VirtualPTZBackend(VirtualPTZConfig(command_latency_s=0.0))
    ptz.move_absolute(2.0, -2.0, 0.5)
    assert ptz.get_position().pan == 1.0
    assert ptz.get_position().tilt == -1.0
    ptz.save_preset(3)
    ptz.move_absolute(0.0, 0.0, 0.0)
    ptz.goto_preset(3)
    assert ptz.get_position().zoom == 0.5


def test_zoom_changes_projection_gain() -> None:
    ptz = VirtualPTZBackend()
    wide_error = ptz.project_horizontal_error(5.0)
    ptz.move_absolute(0.0, 0.0, 1.0)
    tele_error = ptz.project_horizontal_error(5.0)
    assert tele_error > wide_error
    assert ptz.horizontal_fov_deg() == pytest.approx(12.0)
