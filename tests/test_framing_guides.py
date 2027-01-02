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


def test_crop_and_motor_share_diagonal_boundary():
    from autoptz.engine.pipeline.digital_framer import DigitalFramer
    from autoptz.ui.widgets.framing_guides import layout

    for shape in (0.0, 0.5, 1.0):
        cfg = PTZConfig(hybrid_framing=True, shot_x=0.33, safe_zone_roundness=shape)
        dot, crop, motor = layout(cfg, "face", None)
        assert dot[0] == crop[0] == motor[0] == 0.33
        framer = DigitalFramer(hold_xy=(0.04, 0.04), hold_roundness=shape)
        framer._step((100, 100, 800, 450))
        framer._step((125.6, 114.4, 800, 450))
        assert framer._following == (_zone_norm(0.8, 0.8, 1, 1, shape) > 1)


def test_headroom_distinguishes_measured_and_requested_margin():
    from autoptz.ui.widgets.framing_guides import headroom_mark

    t = SimpleNamespace(is_target=True, lost=False, bbox=SimpleNamespace(y1=54))
    tel = SimpleNamespace(height=1080, tracks=[t])
    assert headroom_mark(PTZConfig(), "face", tel) == (0.05, "Top gap")
    t.lost = True
    assert headroom_mark(PTZConfig(), "face", tel) is None
    assert headroom_mark(PTZConfig(backend="digital"), "face", tel) == (0.06, "Min. headroom")
    assert headroom_mark(PTZConfig(head_framing=True), "face", tel) == (0.11, "Headroom")


def test_shot_guide_stays_pixel_identical_as_hybrid_crop_moves(qapp):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter

    from autoptz.ui.widgets.framing_guides import paint

    def render(left, zones):
        cfg = PTZConfig(
            hybrid_framing=True,
            framing_guide=True,
            head_framing=True,
            headroom=0.18,
            shot_x=0.34,
            show_movement_zones=zones,
        )
        tel = SimpleNamespace(width=1920, height=1080, digital_crop_rect=(left, 150, 1280, 720))
        image = QImage(640, 360, QImage.Format.Format_ARGB32)
        image.fill(0)
        painter = QPainter(image)
        try:
            paint(painter, QRectF(0, 0, 640, 360), cfg, "upper_body", tel)
        finally:
            painter.end()
        return image

    shot = render(100, False)
    assert shot.pixelColor(218, 60).alpha() > 0
    assert shot == render(480, False)
    assert render(100, True) != render(480, True)
