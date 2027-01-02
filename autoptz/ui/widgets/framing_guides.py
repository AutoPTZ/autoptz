"""Project the two independent hold boundaries into the monitor image."""

from __future__ import annotations

import math
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from autoptz.config.models import PTZConfig
from autoptz.engine.composition import MIN_HEADROOM, MOTOR_RELEASE_SCALE, placement, zone_norm
from autoptz.engine.runtime.messages import TelemetryMsg

Zone = tuple[float, float, float, float]


def layout(
    cfg: PTZConfig, framing: str, tel: TelemetryMsg | None
) -> tuple[tuple[float, float], Zone | None, Zone | None]:
    digital = cfg.backend == "digital"
    hybrid = cfg.hybrid_framing and not digital
    dot = placement(cfg, framing) if digital or hybrid or cfg.head_framing else (cfg.shot_x, 0.5)
    crop = None
    if (digital or hybrid) and cfg.hold_crop and cfg.digital_max_zoom != 1:
        crop = (*dot, cfg.crop_zone_w, cfg.crop_zone_h)
    if digital or not cfg.safe_zone_enabled:
        return dot, crop, None
    x, y = dot
    sx = sy = 1.0
    rect = getattr(tel, "digital_crop_rect", None)
    if hybrid and rect and tel and tel.width > 0 and tel.height > 0:
        left, top, w, h = rect
        if w > 0 and h > 0:
            sx, sy = tel.width / w, tel.height / h
            x += (tel.width / 2 - left - w / 2) / w
            y += (tel.height / 2 - top - h / 2) / h
    motor = (
        x + cfg.safe_zone_x * sx / 2,
        y - cfg.safe_zone_y * sy / 2,
        cfg.safe_zone_w * sx * MOTOR_RELEASE_SCALE,
        cfg.safe_zone_h * sy * MOTOR_RELEASE_SCALE,
    )
    return dot, crop, motor


@lru_cache(maxsize=32)
def outline(roundness: float) -> tuple[tuple[float, float], ...]:
    """Sample the controller's blended rectangle/ellipse boundary once."""
    points = []
    for i in range(96):
        x, y = math.cos(i * math.tau / 96), math.sin(i * math.tau / 96)
        scale = math.sqrt(zone_norm(x, y, 1, 1, roundness))
        points.append((x / scale, y / scale))
    return tuple(points)


def headroom_mark(
    cfg: PTZConfig, framing: str, tel: TelemetryMsg | None
) -> tuple[float, str] | None:
    """Distinguish a requested margin from a measurement of the selected box."""
    if cfg.head_framing:
        return cfg.headroom, "Headroom"
    if (cfg.backend == "digital" or cfg.hybrid_framing) and cfg.digital_max_zoom != 1:
        return MIN_HEADROOM.get(framing, 0.10), "Min. headroom"
    if tel and tel.height > 0:
        for track in tel.tracks:
            if track.is_target and not track.lost:
                return max(0.0, min(1.0, track.bbox.y1 / tel.height)), "Top gap"
    return None


def paint(p: QPainter, r: QRectF, cfg: PTZConfig, framing: str, tel: TelemetryMsg | None) -> None:
    # Sensor coordinates are useful only while tuning. In the normal
    # monitor, a moving crop must never move the composition reference.
    dot, crop, motor = layout(cfg, framing, tel if cfg.show_movement_zones else None)
    if not cfg.show_movement_zones:
        crop = motor = None
    p.save()
    try:
        p.setClipRect(r)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for zone, is_motor in ((motor, True), (crop, False)):
            if zone is None:
                continue
            x, y, w, h = zone
            box = QRectF(0, 0, w * r.width(), h * r.height())
            box.moveCenter(QPointF(r.x() + x * r.width(), r.y() + y * r.height()))
            shape = cfg.safe_zone_roundness
            color = QColor("#ffc15c" if is_motor else "#67e8f9")
            polygon = None
            if 0 < shape < 1:
                polygon = QPolygonF(
                    [
                        box.center() + QPointF(dx * box.width() / 2, dy * box.height() / 2)
                        for dx, dy in outline(shape)
                    ]
                )
            for ink, width in ((QColor(0, 0, 0, 155), 3.0), (color, 1.6)):
                pen = QPen(ink, width)
                if is_motor:
                    pen.setDashPattern([6 / width, 4 / width])
                p.setPen(pen)
                if polygon is not None:
                    p.drawPolygon(polygon)
                elif shape == 1:
                    p.drawEllipse(box)
                else:
                    p.drawRect(box)
        if not cfg.framing_guide:
            return
        x = r.left() + dot[0] * r.width()
        y = r.top() + dot[1] * r.height()
        mark = headroom_mark(cfg, framing, tel)
        if mark:
            gap, title = mark
            measured = title == "Top gap"
            # A live box measurement can change. Keep its label anchored
            # and draw a horizontal rule only for an actual framing goal.
            line_y = r.top() + gap * r.height()
            if not measured:
                for color, width in ((QColor(0, 0, 0, 150), 2.5), (QColor("white"), 1.25)):
                    pen = QPen(color, width)
                    pen.setDashPattern([5 / width, 4 / width])
                    p.setPen(pen)
                    p.drawLine(QPointF(r.left(), line_y), QPointF(r.right(), line_y))
            if r.width() >= 260 and r.height() >= 125:
                label = f"{'Headroom goal' if cfg.head_framing else title} {gap:.0%}"
                badge = QRectF(
                    0,
                    0,
                    p.fontMetrics().horizontalAdvance(label) + 14,
                    p.fontMetrics().height() + 4,
                )
                left = r.right() - badge.width() - 8 if dot[0] <= 0.5 else r.left() + 8
                top = r.top() + 34 if measured else max(r.top() + 34, line_y - badge.height() / 2)
                badge.moveTopLeft(QPointF(left, top))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 185))
                p.drawRoundedRect(badge, 4, 4)
                p.setPen(QColor("white"))
                p.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)
        # A single pointer replaces the cross and rings. Its tip is the
        # target, independent of the actual dot or the person box.
        direction = 1 if y - r.top() < 13 else -1
        p.setPen(QPen(QColor(0, 0, 0, 210), 1.5))
        p.setBrush(QColor("white"))
        p.drawPolygon(
            QPolygonF(
                [
                    QPointF(x, y),
                    QPointF(x - 8, y + direction * 11),
                    QPointF(x + 8, y + direction * 11),
                ]
            )
        )
    finally:
        p.restore()
