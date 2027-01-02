from types import SimpleNamespace

import pytest

from autoptz.config.models import PTZConfig
from autoptz.engine.ptz.controller import _zone_norm


def test_guides_use_separate_output_and_sensor_coordinates():
    from autoptz.ui.widgets.framing_guides import layout

    cfg = PTZConfig(hybrid_framing=True)
    tel = SimpleNamespace(width=1920, height=1080, digital_crop_rect=(240, 270, 960, 540))
    dot, crop, motor = layout(cfg, "upper_body", tel)
    assert dot == (0.5, 0.38)
    assert crop == (0.5, 0.38, 0.08, 0.08)
    assert motor == pytest.approx((0.75, 0.38, 0.15 * 2 * 1.25, 0.22 * 2 * 1.25))
    assert layout(cfg.model_copy(update={"safe_zone_enabled": False}), "upper_body", tel)[2] is None
    assert (
        layout(
            cfg.model_copy(update={"backend": "digital", "hybrid_framing": False}),
            "upper_body",
            tel,
        )[2]
        is None
    )
    assert layout(PTZConfig(), "face", None)[:2] == ((0.5, 0.5), None)


def test_intermediate_shapes_follow_motor_math():
    from autoptz.ui.widgets.framing_guides import outline

    for x, y in outline(0.4):
        assert _zone_norm(x, y, 1, 1, 0.4) == pytest.approx(1)


def test_framing_status_independent_of_motor_hold():
    from autoptz.config.models import CameraConfig
    from autoptz.engine.camera_worker import CameraWorker

    cfg = CameraConfig(name="test", ptz=PTZConfig(backend="digital", safe_zone_enabled=False))
    worker = CameraWorker(cfg.id, cfg, lambda _: None)
    assert "Track" in worker._framing_service_row().detail
    worker._tracking_enabled = True
    worker._target_track_id = 1
    worker._last_tracks = [SimpleNamespace(track_id=1, lost=False)]
    assert worker._framing_service_row().active
    worker._features["detection"] = False
    assert "Find people" in worker._framing_service_row().detail


def test_hybrid_reports_real_connection_and_limit_state():
    from autoptz.config.models import CameraConfig
    from autoptz.engine.camera_worker import CameraWorker

    cfg = CameraConfig(name="test", ptz=PTZConfig(hybrid_framing=True))
    worker = CameraWorker(cfg.id, cfg, lambda _: None)
    worker._tracking_enabled = True
    worker._target_track_id = 1
    worker._last_tracks = [SimpleNamespace(track_id=1, lost=False)]
    worker._ptz_backend = SimpleNamespace(connected=False)
    assert "Motor disconnected" in worker._framing_service_row().detail
    worker._ptz_backend.connected = True
    worker._ptz = SimpleNamespace(limits_waiting=True)
    assert "Waiting for travel limits" in worker._framing_service_row().detail
    worker._ptz.limits_waiting = False
    assert "Crop + motor" in worker._framing_service_row().detail
