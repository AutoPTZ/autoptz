"""CameraInfoPanel — live per-camera stats, reactive off telemetry.

An earlier reactive panel froze because it rendered a computed-array snapshot.  This one
holds named value labels and updates them imperatively whenever
``telemetryUpdated`` fires for the shown camera (plus a slow fallback timer and
on ``configChanged``/``engineStateChanged``), so it actually shows live data.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

from PySide6.QtCore import QT_TRANSLATE_NOOP, QCoreApplication, QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from autoptz.ui import theme as T
from autoptz.ui.widgets.common import (
    CollapsibleGroup,
    HelpBadge,
    on_theme_changed,
    scroll_chrome_width,
    visible_min_width,
)
from autoptz.ui.widgets.live_status import cadence, native_status, transport_label

log = logging.getLogger(__name__)


class CameraInfoPanel(QWidget):
    """Spec-sheet + live stats for the selected camera."""

    def __init__(self, client: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cameraInfoPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._client = client
        self._camera_id = ""
        self._vals: dict[str, QLabel] = {}
        self._keys: list[QLabel] = []
        # key → its caption QLabel, so conditional rows can be hidden as a pair.
        self._key_labels: dict[str, QLabel] = {}
        # Remember the semantic color requested per value so a theme flip can
        # re-resolve palette-driven defaults without losing status colors.
        self._val_colors: dict[str, str | None] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        root.addWidget(scroll)
        self._scroll = scroll

        body = QWidget()
        self._col = QVBoxLayout(body)
        self._col.setContentsMargins(12, 12, 12, 12)
        self._col.setSpacing(6)
        scroll.setWidget(body)

        self._empty = QLabel(
            QCoreApplication.translate("CameraInfoPanel", "Select a camera to view its info")
        )
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._col.addWidget(self._empty)

        self._groups = QWidget()
        gcol = QVBoxLayout(self._groups)
        gcol.setContentsMargins(0, 0, 0, 0)
        gcol.setSpacing(10)
        self._build_groups(gcol)
        self._col.addWidget(self._groups)
        self._col.addStretch(1)
        self._groups.setVisible(False)

        self._restyle()
        on_theme_changed(client, self._restyle)
        _connect(client, "telemetryUpdated", self._on_telemetry)
        _connect(client, "configChanged", self._on_config_changed)
        _connect(client, "engineStateChanged", self.refresh)

        self._timer = QTimer(self)
        self._timer.timeout.connect(lambda: self.refresh() if self.isVisible() else None)
        self._timer.start(1000)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """The real floor: the live (font-metric-driven) group layout minimum.

        No panel-level floor existed here before — Qt's default
        ``minimumSizeHint()`` for a ``QVBoxLayout → QScrollArea`` tree is a
        small, content-unrelated constant (``QScrollArea.minimumSizeHint()``
        ignores its contained widget entirely; see
        :func:`~autoptz.ui.widgets.common.scroll_content_min_width`), so this
        panel relied entirely on the test's own hardcoded ``280`` floor — which
        is a macOS/Linux-tuned guess with no headroom for a wider font
        (Windows' default UI font measurably renders wider at the same point
        size). ``self._groups`` starts hidden (no camera selected yet) and a
        hidden widget's size is normally excluded from its PARENT layout's
        (``self._col``) minimum — so it's measured directly via
        :func:`~autoptz.ui.widgets.common.visible_min_width`, plus the margins
        ``self._col`` wraps it in, so the real requirement counts whether or
        not a camera happens to be selected yet.
        """
        scroll = getattr(self, "_scroll", None)
        if scroll is None:
            return super().minimumSizeHint()
        body = scroll.widget()
        content_w = visible_min_width(body) if body is not None else 0
        groups = getattr(self, "_groups", None)
        if groups is not None and body is not None and body.layout() is not None:
            margins = body.layout().contentsMargins()
            content_w = max(content_w, visible_min_width(groups) + margins.left() + margins.right())
        return QSize(content_w + scroll_chrome_width(scroll), super().minimumSizeHint().height())

    def _restyle(self) -> None:
        """Re-apply literal-color styling (construction + theme change).

        Field *keys* are secondary text and field *values* default to primary
        text — both read from the active palette so they stay legible in light
        and dark (no washed-out hardcoded gray).
        """
        self._empty.setStyleSheet(f"color: {T.CURRENT.muted};")
        for k in self._keys:
            k.setStyleSheet(f"color: {T.CURRENT.subtext};")
        for key, lab in self._vals.items():
            self._paint(lab, self._val_colors.get(key))
        # Re-resolve palette-derived value colors (subtext/muted) for the live
        # camera so they don't linger from the previous appearance.
        if self._camera_id:
            self.refresh()

    # ── construction ─────────────────────────────────────────────────────────────

    # Live decisions first. Lower sections explain problems without competing
    # with the readings an operator needs while switching shots.
    _GROUPS = [
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Live picture"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Health"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Display name"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Resolution"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Live fps"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Setting cost"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracking"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Following"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Lock"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "People in view"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Framing mode"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Backend"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracking fps"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Detection rate"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Outputs"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Local webcam"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "OBS link"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI output"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Virtual camera"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Services"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Detector service"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracker service"),
                "ReID",
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Face"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Pose"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Framing"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Video input"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Source"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Address"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Target fps"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Dropped frames"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Est. source drops"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Delivered / source"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Duplicate / stale"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI input"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI recv drops"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI connections"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI queue depth"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI format"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI buffer"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI conversion"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "NDI copy"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Detection details"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Match"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Face scans"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Quality active"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Quality floor"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Quality reason"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Frame budget"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Runtime load"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Processing times"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Ingest"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Detector stage"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracker stage"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Face stage"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Face queue"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Pose stage"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Latency"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "End-to-end latency"),
            ],
        ),
        (
            QT_TRANSLATE_NOOP("CameraInfoPanel", "Models"),
            [
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Detector model"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Detector tier"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Model switch"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracker backend"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracker switch"),
                QT_TRANSLATE_NOOP("CameraInfoPanel", "Inference EP"),
            ],
        ),
    ]

    _GROUP_HELP = {
        "Live picture": "Capture counts incoming pictures. Frame age measures local time through tracking, excluding display and motor delay.",
        "Tracking": "Click a person to follow them. The tracker can predict movement between fresh scans. Control shows the active connection.",
        "Outputs": "Auto Crop and Hybrid each make one clean shot. Share it as a local webcam, a browser link or a named NDI feed. OBS is optional.",
        "Video input": "Video source, rate and delivery problems. Duplicate frames do not provide new tracking information.",
        "NDI input": "Receive queue and video conversion details for this network camera.",
        "Detection details": "Confidence describes the person box. At 30 fps a frame arrives every 33 ms. Auto spaces out detections when busy. Face matching runs separately.",
        "Models": "Check the actual detector file here if a model is missing. The accelerator runs the detector.",
        "Services": "Live activity on this camera. Change switches for all cameras in Services.",
        "Processing times": "Stage costs in milliseconds. Face wait measures time waiting for the shared model. Control delay includes estimated motor response.",
    }

    def _build_groups(self, col: QVBoxLayout) -> None:
        self._sections = {}
        for title, keys in self._GROUPS:
            section = CollapsibleGroup(
                QCoreApplication.translate("CameraInfoPanel", title),
                expanded=title in {"Live picture", "Tracking", "Outputs"},
            )
            section.instant = True
            self._sections[title] = section
            section.layout().replaceWidget(section._toggle, header := QWidget())
            header.setObjectName("infoHeader")
            header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            head = QHBoxLayout(header)
            head.setContentsMargins(0, 0, 8, 0)
            head.addWidget(section._toggle, 1)
            head.addWidget(HelpBadge(self._GROUP_HELP[title]))
            col.addWidget(section)
            form = QFormLayout()
            form.setContentsMargins(6, 0, 6, 0)
            form.setHorizontalSpacing(16)
            form.setVerticalSpacing(4)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
            for key in keys:
                labels = {
                    "Display name": QT_TRANSLATE_NOOP("CameraInfoPanel", "Camera"),
                    "Lock": QT_TRANSLATE_NOOP("CameraInfoPanel", "Status"),
                    "Framing mode": QT_TRANSLATE_NOOP("CameraInfoPanel", "Framing"),
                    "Match": QT_TRANSLATE_NOOP("CameraInfoPanel", "Box confidence"),
                    "Inference EP": QT_TRANSLATE_NOOP("CameraInfoPanel", "Accelerator"),
                    "OBS link": QT_TRANSLATE_NOOP("CameraInfoPanel", "Local link"),
                    "Virtual camera": "Loopback"
                    if sys.platform.startswith("linux")
                    else "OBS webcam",
                    "ReID": QT_TRANSLATE_NOOP("CameraInfoPanel", "Body matching"),
                    "Face queue": QT_TRANSLATE_NOOP("CameraInfoPanel", "Face wait"),
                    "Quality reason": QT_TRANSLATE_NOOP("CameraInfoPanel", "Rate change"),
                    "Frame budget": QT_TRANSLATE_NOOP("CameraInfoPanel", "Time per frame"),
                    "Runtime load": QT_TRANSLATE_NOOP("CameraInfoPanel", "Tracking work"),
                    "Quality floor": QT_TRANSLATE_NOOP("CameraInfoPanel", "Rate setting"),
                    "Quality active": QT_TRANSLATE_NOOP("CameraInfoPanel", "Detect people"),
                    "Live fps": QT_TRANSLATE_NOOP("CameraInfoPanel", "Capture fps"),
                    "Backend": QT_TRANSLATE_NOOP("CameraInfoPanel", "Control"),
                    "Setting cost": QT_TRANSLATE_NOOP("CameraInfoPanel", "Frame age"),
                    "Latency": QT_TRANSLATE_NOOP("CameraInfoPanel", "Read + tracking"),
                    "End-to-end latency": QT_TRANSLATE_NOOP("CameraInfoPanel", "Control estimate"),
                }
                k = QLabel(QCoreApplication.translate("CameraInfoPanel", labels.get(key, key)))
                self._keys.append(k)
                self._key_labels[key] = k
                v = QLabel("—")
                v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                v.setWordWrap(True)
                self._vals[key] = v
                self._val_colors[key] = None
                form.addRow(k, v)
            holder = QWidget()
            holder.setLayout(form)
            section.add_widget(holder)

    # ── public ─────────────────────────────────────────────────────────────────

    def set_camera(self, camera_id: str) -> None:
        self._camera_id = camera_id or ""
        self._empty.setVisible(not self._camera_id)
        self._groups.setVisible(bool(self._camera_id))
        self.refresh()

    # ── reactive hooks ───────────────────────────────────────────────────────────

    def _on_telemetry(self, camera_id: str) -> None:
        if camera_id == self._camera_id and self.isVisible():
            now = time.monotonic()
            if now - getattr(self, "_last_update", 0.0) >= 0.25:
                self._last_update = now
                self.refresh()

    def _on_config_changed(self, camera_id: str) -> None:
        if camera_id == self._camera_id:
            self.refresh()

    # ── refresh ──────────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        if not self._camera_id:
            return
        running = bool(_safe(lambda: self._client.engineRunning, False))
        cfg = _safe(lambda: self._client.getCameraConfig(self._camera_id), {}) or {}
        rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)

        src = cfg.get("source", {}) or {}
        track_cfg = cfg.get("tracking", {}) or {}
        ptz_cfg = cfg.get("ptz", {}) or {}

        self._sections["NDI input"].setVisible(src.get("type") == "ndi")
        # Identity / config
        self._set("Display name", cfg.get("name", "—"))
        # Prefer the friendly source kind ("Built-in"/"Continuity Camera"/…) over
        # the bare "usb" type; fall back to the type when no label was captured.
        self._set(
            "Source",
            src.get("source_label") or src.get("type", "—"),
        )
        # For USB the raw address is the opaque usb://N index — show the stable
        # device id instead when we have one; otherwise the sanitized address.
        usb_with_uid = src.get("type") == "usb" and src.get("unique_id")
        self._set(
            "Address",
            str(src.get("unique_id")) if usb_with_uid else _sanitize(src.get("address", "")),
        )
        digital = ptz_cfg.get("backend") == "digital"
        self._set(
            "Framing mode",
            "Auto Crop" if digital else "Hybrid" if ptz_cfg.get("hybrid_framing") else "PTZ",
        )
        self._set_row_visible("Backend", not digital)
        self._set(
            "Backend",
            transport_label(
                ptz_cfg.get("backend", "auto"),
                getattr(rec, "telemetry", None) if running else None,
                ptz_cfg.get(
                    "direct_transport"
                    if ptz_cfg.get("backend") == "visca_direct"
                    else "visca_transport",
                    "tcp",
                ),
            ),
        )
        self._set("Tracker backend", track_cfg.get("tracker", "—"))

        if not running or rec is None:
            for k in self._vals:
                if k in {
                    "Display name",
                    "Source",
                    "Address",
                    "Backend",
                    "Tracker backend",
                    "Framing mode",
                }:
                    continue
                self._set(
                    k,
                    "Engine stopped" if not running and k == "Health" else "—",
                    color=T.CURRENT.muted,
                )
            return

        tel = getattr(rec, "telemetry", None)
        streaming = bool(getattr(rec, "streaming", False))
        tracks = _tracks(rec)
        target = next((t for t in tracks if t.get("is_target")), None)

        self._set(
            "Following",
            (target.get("identity") or f"ID {target.get('track_id')}")
            if target
            else "No selection",
            color=T.TRACKING if target else T.CURRENT.subtext,
        )
        conf = target.get("confidence") if target else None
        self._set(
            "Match",
            f"{round(conf * 100)}%" if isinstance(conf, int | float) and conf > 0 else "—",
        )
        status_headline = str(getattr(getattr(tel, "tracking_status", None), "headline", "") or "")
        self._set(
            "Lock",
            status_headline
            or (
                "Locked"
                if target
                else "Searching"
                if getattr(rec, "tracking_enabled", False)
                else "Paused"
            ),
            color=T.TRACKING if target else T.WARNING if status_headline else T.CURRENT.subtext,
        )
        self._set("People in view", str(len(tracks)))

        self._set(
            "Resolution",
            getattr(rec, "resolution", "")
            or (
                QCoreApplication.translate("CameraInfoPanel", "waiting for video…")
                if not streaming
                else "—"
            ),
        )
        fps = float(getattr(rec, "fps", 0.0) or 0.0)
        self._set(
            "Live fps",
            f"{fps:.1f} fps"
            if fps > 0
            else (
                "waiting…"
                if not streaming
                else QCoreApplication.translate("CameraInfoPanel", "0 fps")
            ),
        )
        health = str(getattr(rec, "health", "ok"))
        self._set(
            "Health",
            "Live"
            if health == "ok" and streaming
            else "Connecting"
            if health == "ok"
            else health.capitalize(),
            color=T.TRACKING if health == "ok" else T.ERROR if health == "error" else T.WARNING,
        )
        self._set(
            "Dropped frames",
            str(getattr(rec, "dropped_frames", 0)),
        )

        # Phase 0a per-source delivery telemetry.
        drops_est = int(getattr(rec, "frames_dropped_est", 0) or 0)
        self._set(
            "Est. source drops",
            str(drops_est),
            color=T.WARNING if drops_est > 0 else None,
        )
        src_fps = float(getattr(rec, "source_fps", 0.0) or 0.0)
        deliv_fps = float(getattr(rec, "delivered_fps", 0.0) or 0.0)
        show_rates = src_fps > 0
        self._set_row_visible("Delivered / source", show_rates)
        if show_rates:
            self._set(
                "Delivered / source",
                f"{deliv_fps:.1f} / {src_fps:.1f} fps",
            )
        duplicate_frames = int(getattr(rec, "duplicate_frames", 0) or 0)
        stale_frames = int(getattr(rec, "stale_frames", 0) or 0)
        show_stale = duplicate_frames > 0 or stale_frames > 0
        self._set_row_visible("Duplicate / stale", show_stale)
        if show_stale:
            self._set(
                "Duplicate / stale",
                f"{duplicate_frames} / {stale_frames}",
                color=T.WARNING if stale_frames > 0 else None,
            )
        ndi_recv_drops = int(getattr(rec, "ndi_dropped_video_frames", 0) or 0)
        ndi_recv_total = int(getattr(rec, "ndi_total_video_frames", 0) or 0)
        show_recv_drops = ndi_recv_total > 0 or ndi_recv_drops > 0
        self._set_row_visible("NDI recv drops", show_recv_drops)
        if show_recv_drops:
            self._set(
                "NDI recv drops",
                f"{ndi_recv_drops} / {ndi_recv_total}",
                color=T.WARNING if ndi_recv_drops > 0 else None,
            )
        ndi_connections = int(getattr(rec, "ndi_connections", -1))
        show_connections = ndi_connections >= 0
        self._set_row_visible("NDI connections", show_connections)
        if show_connections:
            self._set(
                "NDI connections",
                str(ndi_connections),
            )
        # -1 == the source exposes no queue; omit the row entirely so non-NDI /
        # no-queue sources don't show a confusing "-1".
        queue_depth = int(getattr(rec, "ndi_queue_depth", -1))
        show_queue = queue_depth >= 0
        self._set_row_visible("NDI queue depth", show_queue)
        if show_queue:
            self._set("NDI queue depth", str(queue_depth))
        fourcc = str(getattr(rec, "ndi_fourcc", "") or "")
        self._set_row_visible("NDI format", bool(fourcc))
        if fourcc:
            self._set("NDI format", fourcc)
        buffer_ms = float(getattr(rec, "ndi_buffer_ms", 0.0) or 0.0)
        show_buffer = buffer_ms > 0.0
        self._set_row_visible("NDI buffer", show_buffer)
        if show_buffer:
            self._set("NDI buffer", f"{buffer_ms:.2f} ms")
        conversion_ms = float(getattr(rec, "ndi_conversion_ms", 0.0) or 0.0)
        show_conversion = conversion_ms > 0.0
        self._set_row_visible("NDI conversion", show_conversion)
        if show_conversion:
            self._set(
                "NDI conversion",
                f"{conversion_ms:.2f} ms",
            )
        copy_ms = float(getattr(rec, "ndi_copy_ms", 0.0) or 0.0)
        show_copy = copy_ms > 0.0
        self._set_row_visible("NDI copy", show_copy)
        if show_copy:
            self._set("NDI copy", f"{copy_ms:.2f} ms")

        self._set("Tracking fps", f"{getattr(tel, 'tracking_fps', 0):.1f} fps")
        self._set("Detection rate", f"{getattr(tel, 'detector_fps', 0):.1f} scans/s")
        self._set("Face scans", f"{getattr(tel, 'face_fps', 0):.1f} scans/s")

        webcam = bool(ptz_cfg.get("native_camera_out"))
        self._set("Local webcam", native_status(tel) if webcam else "Off")
        viewers = getattr(tel, "browser_viewers", 0)
        self._set(
            "OBS link",
            (f"{viewers} watching" if viewers else "Ready")
            if getattr(tel, "browser_port", 0)
            else ("Waiting" if ptz_cfg.get("browser_out") else "Off"),
        )
        self._set(
            "NDI output",
            (ptz_cfg.get("ndi_output_name") or "AutoPTZ " + cfg.get("name", ""))
            if ptz_cfg.get("ndi_out")
            else "Off",
        )
        state = getattr(tel, "virtual_camera_state", "off")
        self._set(
            "Virtual camera",
            f"{getattr(tel, 'virtual_camera_fps', 0):.1f} fps sent"
            if state == "active"
            else state.capitalize(),
        )
        target_fps = float(getattr(tel, "target_fps", 0.0) or src.get("fps", 30.0) or 30.0)
        budget_ms = float(getattr(tel, "frame_budget_ms", 0.0) or (1000.0 / max(1.0, target_fps)))
        self._set("Target fps", f"{target_fps:.0f} fps")
        self._set("Frame budget", f"{budget_ms:.1f} ms/frame")
        self._set("Runtime load", *_runtime_load(tel, budget_ms))
        self._set("Setting cost", _ms(tel, "tracking_age_ms"), color=T.CURRENT.subtext)

        qs = getattr(tel, "quality_state", None)
        floor = _field(qs, "floor", track_cfg.get("quality_floor", "—"))
        active = _field(qs, "active", "—")
        self._set("Quality floor", floor)
        # Surface the effective detector cadence alongside the active level, and
        # flag (amber) when "auto" is actively scaling away from the floor — so
        # the operator can SEE the system adapting rather than guessing.
        active_txt = str(active)
        interval = _field(qs, "detect_interval", None)
        try:
            n = int(interval)
            active_txt = cadence(n)
        except (TypeError, ValueError):
            pass
        diverged = str(floor) == "auto" and str(active) in ("balanced", "low")
        self._set("Quality active", active_txt, color=T.WARNING if diverged else None)
        self._set("Quality reason", _field(qs, "reason", "—"), color=T.CURRENT.subtext)
        self._set("Detector model", _field(qs, "detector_model", "—") or "—")
        self._set("Detector tier", _field(qs, "detector_tier", "—") or "—")
        self._set(
            "Model switch",
            _switch_text(getattr(tel, "model_switch", None)),
            color=_switch_color(getattr(tel, "model_switch", None)),
        )
        self._set(
            "Tracker switch",
            _switch_text(getattr(tel, "tracker_switch", None)),
            color=_switch_color(getattr(tel, "tracker_switch", None)),
        )

        for key, label in (
            ("detector", "Detector service"),
            ("tracker", "Tracker service"),
            ("reid", "ReID"),
            ("face", "Face"),
            ("pose", "Pose"),
            ("framing", "Framing"),
        ):
            text, color = _service_text(tel, key)
            self._vals[label].setToolTip(text)
            self._set(
                label, text.split(" · ", 1)[0] if text.startswith("Active") else text, color=color
            )

        self._set("Ingest", *_stage_text(tel, "ingest", "ingest_ms"))
        self._set("Detector stage", *_stage_text(tel, "detect", "detect_ms"))
        self._set("Tracker stage", *_stage_text(tel, "track", "track_ms"))
        self._set("Face queue", _ms(tel, "face_wait_ms"), color=T.CURRENT.subtext)
        self._set("Face stage", *_stage_text(tel, "face", "face_ms"))
        self._set("Pose stage", *_stage_text(tel, "pose", "pose_ms"))
        lat = int(getattr(rec, "latency_ms", 0) or 0)
        self._set(
            "Latency",
            f"{lat} ms" if lat > 0 else "—",
        )
        # Phase 0b end-to-end control dead time — 0.0 until the probe runs, so
        # hide the row entirely until there's a real measurement.
        e2e = float(getattr(rec, "end_to_end_ms", 0.0) or 0.0)
        show_e2e = e2e > 0
        self._set_row_visible("End-to-end latency", show_e2e)
        if show_e2e:
            self._set("End-to-end latency", f"{e2e:.0f} ms")

        ep = (_safe(lambda: self._client.engineEp, "") or "—").replace("ExecutionProvider", "")
        self._set("Inference EP", ep)

    def _set(self, key: str, value: str, color: str | None = None) -> None:
        lab = self._vals.get(key)
        if lab is None:
            return
        if lab.text() != str(value):
            lab.setText(str(value))
        if self._val_colors[key] == color:
            return
        self._val_colors[key] = color
        self._paint(lab, color)

    def _set_row_visible(self, key: str, visible: bool) -> None:
        """Show/hide a whole form row (its caption + value) as a pair.

        Used for rows that would otherwise show a confusing sentinel (e.g. the
        ``-1`` "no queue" NDI depth) or pure noise (zero/undriven values).
        """
        val = self._vals.get(key)
        cap = self._key_labels.get(key)
        if val is not None:
            val.setVisible(visible)
        if cap is not None:
            cap.setVisible(visible)

    @staticmethod
    def _paint(lab: QLabel, color: str | None) -> None:
        """Color a value label, defaulting to the active palette's primary text."""
        lab.setStyleSheet(f"color: {color or T.CURRENT.text};")


# ── helpers ─────────────────────────────────────────────────────────────────────


def _ms(tel: Any, attr: str) -> str:
    v = getattr(tel, attr, None) if tel is not None else None
    if isinstance(v, int | float) and v >= 0:
        return f"{v:.1f} ms"
    return "—"


def _runtime_load(tel: Any, budget_ms: float) -> tuple[str, str]:
    latency_ms = float(getattr(tel, "work_ms", 0.0) or 0.0)
    if latency_ms <= 0 or budget_ms <= 0:
        return "—", T.CURRENT.muted
    ratio = latency_ms / budget_ms
    text = f"{latency_ms:.1f} of {budget_ms:.1f} ms"
    if ratio < 0.65:
        return text, T.TRACKING
    if ratio < 0.95:
        return text, T.WARNING
    return text, T.ERROR


def _stage_text(tel: Any, key: str, fallback_attr: str) -> tuple[str, str | None]:
    row = _find_by_key(getattr(tel, "stage_timings", []) or [], key)
    if row is None:
        return _ms(tel, fallback_attr), None
    status = str(_field(row, "status", "idle"))
    last = float(_field(row, "last_ms", 0.0) or 0.0)
    avg = float(_field(row, "avg_ms", 0.0) or 0.0)
    cadence = str(_field(row, "cadence", "") or "")
    text = f"{last:.1f} ms  avg {avg:.1f}"
    if cadence:
        text += f"  {cadence}"
    if status in {"disabled", "stale", "warming", "idle"}:
        text = f"{status.title()} · {text}"
    color = T.CURRENT.muted if status in {"disabled", "stale", "idle"} else None
    if status == "warming":
        color = T.WARNING
    return text, color


def _service_text(tel: Any, key: str) -> tuple[str, str | None]:
    row = _find_by_key(getattr(tel, "runtime_services", []) or [], key)
    if row is None:
        return "—", T.CURRENT.muted
    state = str(_field(row, "state", "idle"))
    detail = str(_field(row, "detail", "") or "")
    model = str(_field(row, "model", "") or _field(row, "backend", "") or "")
    text = state.title()
    if model:
        text += f" · {model}"
    if detail and detail != model:
        text += f" · {detail}"
    color = (
        T.ERROR
        if state == "failed"
        else T.TRACKING
        if state == "active"
        else T.WARNING
        if state == "warming"
        else T.CURRENT.muted
    )
    return text, color


def _switch_text(sw: Any) -> str:
    if sw is None:
        return "—"
    state = str(_field(sw, "state", "idle"))
    to_value = str(_field(sw, "to_value", "") or _field(sw, "active_value", "") or "")
    reason = str(_field(sw, "reason", "") or "")
    text = state.title()
    if to_value:
        text += f" · {to_value}"
    if reason:
        text += f" · {reason}"
    return text


def _switch_color(sw: Any) -> str | None:
    state = str(_field(sw, "state", "idle")) if sw is not None else "idle"
    if state == "failed":
        return T.ERROR
    if state == "warming":
        return T.WARNING
    if state == "active":
        return T.TRACKING
    return T.CURRENT.muted


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _find_by_key(rows: list[Any], key: str) -> Any | None:
    for row in rows:
        if _field(row, "key", "") == key:
            return row
    return None


def _sanitize(addr: str) -> str:
    from autoptz.config.display import display_address

    return display_address(str(addr or "—"))


def _tracks(rec: Any) -> list[dict[str, Any]]:
    try:
        return rec.tracks_as_list()
    except Exception:  # noqa: BLE001
        return []


def _connect(obj: Any, name: str, slot: Any) -> None:
    try:
        getattr(obj, name).connect(slot)
    except Exception:  # noqa: BLE001
        log.debug("connect %s failed", name, exc_info=True)


def _safe(fn: Any, default: Any) -> Any:
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default
