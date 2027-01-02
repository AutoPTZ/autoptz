"""PropertiesPanel — per-camera inspector (native, collapsible, cost-aware).

Loads the selected camera's config (``getCameraConfig``), edits it through native
widgets grouped in collapsible sections, and writes back debounced via
``updateCameraConfig``.  Intensive settings carry a Light/Medium/Heavy cost chip
with a tooltip so the user can see what's expensive.  A compact manual PTZ pad
nudges the camera; Remove deletes it (with confirmation).
"""

from __future__ import annotations

import base64
import json
import logging
import sys
import time
from typing import Any

from PySide6.QtCore import (
    QT_TRANSLATE_NOOP,
    QBuffer,
    QByteArray,
    QCoreApplication,
    QIODevice,
    QSignalBlocker,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from autoptz.config.models import PTZConfig, TrackingConfig
from autoptz.ui import theme as T
from autoptz.ui.widgets.camera_controls import ExactValue, MotorAddress, ValueSlider, slider_field
from autoptz.ui.widgets.common import (
    CollapsibleGroup,
    CostChip,
    DangerButton,
    HelpBadge,
    data_uri_to_pixmap,
    on_theme_changed,
    scroll_content_min_width,
    section_label,
)
from autoptz.ui.widgets.joystick import JoystickPad
from autoptz.ui.widgets.live_status import (
    cadence,
    crop_zoom,
    motor_advice,
    native_status,
    transport_label,
)
from autoptz.ui.widgets.properties_helpers import (  # noqa: F401  re-exported
    _connect,
    _form,
    _restyle_chip,
    _ro_value,
    _safe,
    _set_combo,
    _set_combo_data,
    _short,
    _source_supports_substream,
    _with_chip,
    _wrap,
)
from autoptz.ui.widgets.shot_preview import ShotPreview

log = logging.getLogger(__name__)

_NUDGE = 0.6


_PRESET_COUNT = 6  # quick-recall slots shown as tiles in the PTZ section
_PRESET_THUMB = 84  # preset tile thumbnail edge (px)

# Friendly labels for the unified Framing control (value → caption shown to user).
# Captions are marked for translation with QT_TRANSLATE_NOOP and translated where shown.
_FRAMING_CHOICES = [
    ("face", QT_TRANSLATE_NOOP("PropertiesPanel", "Face")),
    ("head_shoulders", QT_TRANSLATE_NOOP("PropertiesPanel", "Head & Shoulders")),
    ("upper_body", QT_TRANSLATE_NOOP("PropertiesPanel", "Upper body")),
    ("full_body", QT_TRANSLATE_NOOP("PropertiesPanel", "Full body")),
]

_TRACKING_MODE_CHOICES = [
    ("stable", QT_TRANSLATE_NOOP("PropertiesPanel", "Stable target")),
    ("responsive", QT_TRANSLATE_NOOP("PropertiesPanel", "Responsive")),
]

# Base tooltip for the "Track person" combo when nothing identity-specific is
# selected ("— Anyone —"). Overridden with the full, unelided identity name
# whenever a specific person is selected — see _update_target_combo_tooltip.
_TARGET_COMBO_HELP = QT_TRANSLATE_NOOP(
    "PropertiesPanel",
    "Lock tracking to a registered person — the camera follows them "
    "whenever they're recognized. Choose “— Anyone —” to follow whoever "
    "is detected.",
)

_TRACKER_HELP = {
    "botsort": QT_TRANSLATE_NOOP(
        "PropertiesPanel",
        "BoT-SORT: best default for people. Uses motion plus optional appearance cues; "
        "steady but medium cost.",
    ),
    "deepocsort": QT_TRANSLATE_NOOP(
        "PropertiesPanel",
        "DeepOCSORT: stronger through occlusion and crossing people; "
        "usually heavier than BoT-SORT.",
    ),
    "bytetrack": QT_TRANSLATE_NOOP(
        "PropertiesPanel",
        "ByteTrack: fastest/lightest. Good boxes, less robust when people overlap or disappear.",
    ),
}

# Plain-English cost notes shown as tooltips next to the chips.
_COST_HELP = {
    "detect_interval": QT_TRANSLATE_NOOP(
        "PropertiesPanel",
        "How often the detector runs. Every frame (1) is heaviest; "
        "higher values skip frames and cost far less CPU.",
    ),
    "reid": QT_TRANSLATE_NOOP(
        "PropertiesPanel",
        "Appearance re-identification recovers a target after occlusion — "
        "accurate but the most expensive option (runs an extra model).",
    ),
}


def _tr(text: str) -> str:
    """Translate a ``QT_TRANSLATE_NOOP("PropertiesPanel", …)`` constant at display time."""
    return QCoreApplication.translate("PropertiesPanel", text)


def _cost_help(key: str) -> str:
    """Translated cost tooltip; ``tracker`` joins the three tracker descriptions."""
    if key == "tracker":
        return "\n".join(_tr(t) for t in _TRACKER_HELP.values())
    return _tr(_COST_HELP[key])


class _PresetTile(QWidget):
    """One PTZ preset slot rendered as a snapshot thumbnail + label tile.

    * Empty slots read as a dashed "+ Save" placeholder.
    * Occupied slots show the thumbnail (or a numbered placeholder when no
      snapshot was captured) with the label below.
    * Left-click an occupied tile recalls it; left-click an empty tile saves
      into it.  Right-click (or the ⋯ corner button) opens a Save / Overwrite /
      Clear menu.
    """

    recallRequested = Signal(int)  # slot index
    saveRequested = Signal(int)  # slot index
    clearRequested = Signal(int)  # slot index

    def __init__(self, slot: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.slot = slot
        self._occupied = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(self.sizePolicy().horizontalPolicy(), self.sizePolicy().verticalPolicy())

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)

        self._thumb = QLabel()
        self._thumb.setObjectName("presetThumb")
        self._thumb.setFixedSize(_PRESET_THUMB, int(_PRESET_THUMB * 0.62))
        self._thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        col.addWidget(self._thumb)

        self._caption = QLabel("")
        self._caption.setObjectName("presetLabel")
        self._caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._caption.setFixedWidth(_PRESET_THUMB)
        col.addWidget(self._caption)

        # ⋯ overflow menu pinned to the thumbnail's top-right corner.
        self._menu_btn = QPushButton("⋯", self._thumb)
        self._menu_btn.setObjectName("presetMenuBtn")
        _menu_sz = T.fs(18)
        self._menu_btn.setFixedSize(_menu_sz, _menu_sz)
        self._menu_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._menu_btn.setCursor(Qt.CursorShape.ArrowCursor)
        self._menu_btn.move(_PRESET_THUMB - _menu_sz - 2, 2)
        self._menu_btn.clicked.connect(self._open_menu)

        self.restyle()
        self.set_state(occupied=False, label="", thumbnail=None)

    # ── state ────────────────────────────────────────────────────────────────────

    def set_state(self, *, occupied: bool, label: str, thumbnail: str | None) -> None:
        self._occupied = bool(occupied)
        pm = (
            data_uri_to_pixmap(thumbnail, size=_PRESET_THUMB, circular=False) if thumbnail else None
        )
        if pm is not None and not pm.isNull():
            self._thumb.setPixmap(
                pm.scaled(
                    self._thumb.size(),
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            self._thumb.setText("")
        else:
            self._thumb.setPixmap(QPixmap())
            self._thumb.setText(f"{self.slot + 1}" if occupied else "＋")
        self._caption.setText(
            label
            if (occupied and label)
            else (
                QCoreApplication.translate("_PresetTile", "Preset")
                if occupied
                else QCoreApplication.translate("_PresetTile", "Empty")
            )
        )
        number = self.slot + 1
        if occupied:
            if label:
                tip = QCoreApplication.translate(
                    "_PresetTile",
                    "Preset {number} — “{label}”: click to recall, ⋯ to overwrite/clear.",
                ).format(number=number, label=label)
            else:
                tip = QCoreApplication.translate(
                    "_PresetTile", "Preset {number}: click to recall, ⋯ to overwrite/clear."
                ).format(number=number)
        else:
            tip = QCoreApplication.translate(
                "_PresetTile", "Preset {number} (empty): click to save the current view."
            ).format(number=number)
        self.setToolTip(tip)
        self.setProperty("occupied", self._occupied)
        self.style().unpolish(self)
        self.style().polish(self)
        self.restyle()

    def restyle(self) -> None:
        pal = T.CURRENT
        occ = self._occupied
        border = T.TRACKING if occ else pal.border
        style = "solid" if occ else "dashed"
        self._thumb.setStyleSheet(
            f"QLabel#presetThumb {{ background: {pal.surface_hov};"
            f" border: 1px {style} {border}; border-radius: {T.RADIUS}px;"
            f" color: {pal.muted}; font-size: {T.fs(18)}px; font-weight: 700; }}"
        )
        self._caption.setStyleSheet(
            f"color: {pal.subtext if occ else pal.muted}; font-size: {T.fs(10)}px;"
        )
        self._menu_btn.setStyleSheet(
            f"QPushButton#presetMenuBtn {{ background: rgba(0,0,0,140); color: #ffffff;"
            f" border: none; border-radius: 9px; font-weight: 700; }}"
            f"QPushButton#presetMenuBtn:hover {{ background: {T.ACCENT.name()}; }}"
        )

    # ── interaction ──────────────────────────────────────────────────────────────

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._occupied:
                self.recallRequested.emit(self.slot)
            else:
                self.saveRequested.emit(self.slot)
        elif event.button() == Qt.MouseButton.RightButton:
            self._open_menu()
        super().mousePressEvent(event)

    def _open_menu(self) -> None:
        menu = QMenu(self)
        if self._occupied:
            menu.addAction(
                QCoreApplication.translate("_PresetTile", "Overwrite (save current view)"),
                lambda: self.saveRequested.emit(self.slot),
            )
            menu.addAction(
                QCoreApplication.translate("_PresetTile", "Recall"),
                lambda: self.recallRequested.emit(self.slot),
            )
            menu.addSeparator()
            menu.addAction(
                QCoreApplication.translate("_PresetTile", "Clear"),
                lambda: self.clearRequested.emit(self.slot),
            )
        else:
            menu.addAction(
                QCoreApplication.translate("_PresetTile", "Save current view here"),
                lambda: self.saveRequested.emit(self.slot),
            )
        menu.exec(self.mapToGlobal(self._menu_btn.geometry().bottomLeft()))


class PropertiesPanel(QWidget):
    """Inspector for the selected camera."""

    def __init__(
        self,
        client: Any,
        parent: QWidget | None = None,
        *,
        frame_source: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("propertiesPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        # Width floor so nothing EVER clips horizontally, whatever a saved
        # layout restored: see :meth:`minimumSizeHint`, computed from the real
        # (font-metric-driven) content layout rather than a flat guess — the
        # invariant is pinned by tests/test_panel_min_width_no_clip.py.
        self._client = client
        # Optional live-frame handle (a ``ShmFrameSource`` like the camera tiles
        # use).  When supplied, "Save preset" grabs the current frame as a JPEG
        # data-URI thumbnail; when ``None`` the preset still saves, just without a
        # snapshot.  Wire it from the host with ``PropertiesPanel(client,
        # frame_source=frames)``.
        self._frames = frame_source
        self._camera_id = ""
        self._cfg: dict[str, Any] = {}
        self._loading = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # Per-widget styled elements that bake T.CURRENT/T.ERROR colors at build
        # time are collected here so :meth:`_restyle_all` can re-apply them on a
        # Light/Dark switch (otherwise they keep the previous palette's colors).
        self._muted_captions: list[QLabel] = []  # muted "caption" labels
        self._ro_values: list[QLabel] = []  # read-only primary-text values

        self._empty = QLabel(
            QCoreApplication.translate("PropertiesPanel", "Select a camera to edit its settings")
        )
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self._empty)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        # Never scroll sideways: the form fits the panel width; content-hungry
        # fields (combos/line edits) are constrained below so labels aren't
        # truncated behind a horizontal scrollbar in a narrow dock.
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # And pin the hidden bar to 0 — Qt can still auto-scroll sideways (focus
        # navigation), which reads as content clipped at the left edge.
        hsb = self._scroll.horizontalScrollBar()
        hsb.valueChanged.connect(lambda v: hsb.setValue(0) if v else None)
        root.addWidget(self._scroll)

        body = QWidget()
        self._col = QVBoxLayout(body)
        self._col.setContentsMargins(10, 10, 10, 10)
        self._col.setSpacing(6)
        self._build_controls()
        for group in body.findChildren(CollapsibleGroup):
            group.instant = True
        self._col.addStretch(1)
        self._constrain_field_widths(body)
        self._scroll.setWidget(body)
        self._scroll.setVisible(False)

        # Debounced write-back.
        self._push_timer = QTimer(self)
        self._push_timer.setSingleShot(True)
        self._push_timer.setInterval(400)
        self._push_timer.timeout.connect(self._push)
        # Show the number immediately. Commit on release so an entire drag
        # does not generate a stream of camera rebuilds and database writes.
        self._dragging_value = False
        for slider in body.findChildren(ValueSlider):
            if slider is not self._fps:
                slider.sliderPressed.connect(self._begin_adjustment)
                slider.sliderReleased.connect(self._finish_adjustment)
                if slider is not self._detect_interval.parentWidget().findChild(ValueSlider):
                    slider.valueChanged.connect(self._preview_guide)
        # Apply the literal-color styling for every per-widget styled element once,
        # and re-run it when the user flips Light/Dark (these widgets bake
        # T.CURRENT.*/T.ERROR/T.ACCENT colors that go stale on a theme switch).
        self._apply_track_label(self._track_btn.isChecked())
        self._restyle_all()
        on_theme_changed(self._client, self._restyle_all)

        # Keep the target dropdown and the live "measured fps" readout fresh, and
        # mirror tracking on/off when it's flipped elsewhere (tile overlay, Stop
        # All) so the Start/Stop Tracking button never goes stale.
        _connect(self._client, "identitiesChanged", self._reload_targets)
        # Reflect target changes made elsewhere (e.g. clicking a recognized person
        # on the video) in the "Track person" dropdown.
        _connect(self._client, "targetChanged", self._on_external_target_changed)
        _connect(
            self._client,
            "trackingChanged",
            lambda cid: self._sync_track_state() if cid == self._camera_id else None,
        )
        _connect(self._client, "telemetryUpdated", self._on_telemetry)
        _connect(self._client, "engineStateChanged", self._update_effective_detection)
        # Re-grey Mode▸Stable live when the global ReID feature is toggled.
        _connect(self._client, "featuresChanged", self._refresh_reid_gating)
        _connect(self._client, "featuresChanged", self._update_effective_detection)
        _connect(self._client, "featuresChanged", self._update_tracking_state_row)
        # Re-render preset tiles when this camera's config changes (e.g. after a
        # save/clear writes the new ``preset_slots`` back asynchronously).
        _connect(self._client, "configChanged", self._on_config_changed)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        """The real floor: the scroll body's live layout minimum + scrollbar chrome.

        Previously a flat ``setMinimumWidth(360)`` — "sized for the widest
        expanded section" by eyeballing it once on macOS/Linux — which
        silently under-budgets on any font that renders wider at the same
        point size (Windows' default UI font measurably does; this is what
        broke on Windows CI while macOS/Linux stayed green). Computed instead
        from :func:`~autoptz.ui.widgets.common.scroll_content_min_width`, which
        reads the scrolled content's OWN (font-metric-driven) layout minimum —
        correct on any platform/DPI. ``CollapsibleGroup.minimumSizeHint``
        already reports its EXPANDED content's width even while collapsed, so
        this reflects the worst case regardless of which sections happen to be
        open right now. ``root`` has zero contents margins, so no extra
        padding is needed beyond the scroll area's own chrome.
        """
        scroll = getattr(self, "_scroll", None)
        if scroll is None:
            return super().minimumSizeHint()
        return QSize(scroll_content_min_width(scroll), super().minimumSizeHint().height())

    def _constrain_field_widths(self, body: QWidget) -> None:
        """Let content-hungry fields shrink to the panel width.

        QComboBox/QLineEdit report a content-sized minimum width; in a narrow dock
        that pushes the form wider than the panel, truncating labels behind a
        horizontal scrollbar. Give them an ``Ignored`` horizontal size policy so the
        form's ``AllNonFixedFieldsGrow`` fills the available field column and nothing
        overflows. Preset thumbnails / the fps readout keep their fixed sizes.
        """
        from PySide6.QtWidgets import QComboBox, QLineEdit

        for field in (*body.findChildren(QComboBox), *body.findChildren(QLineEdit)):
            vpol = field.sizePolicy().verticalPolicy()
            field.setSizePolicy(QSizePolicy.Policy.Ignored, vpol)
            field.setMinimumWidth(48)

    def _restyle_all(self) -> None:
        """Re-apply EVERY per-widget literal-color style from the LIVE palette.

        Routes all elements that bake ``T.CURRENT``/``T.ERROR``/``T.ACCENT`` into
        a ``setStyleSheet`` (track button, measured-fps caption, PTZ pad, preset
        tiles, cost chips, section captions, read-only values, the empty-state
        label, and the Remove button) through one method invoked on construction
        and on every ``themeChanged`` — so nothing keeps a previous appearance's
        colors after a Light↔Dark switch.
        """
        pal = T.CURRENT
        self._empty.setStyleSheet(f"color: {pal.muted};")
        for cap in getattr(self, "_muted_captions", []):
            cap.setStyleSheet(f"color: {pal.subtext}; font-size: {T.fs(12)}px;")
        for lab in getattr(self, "_ro_values", []):
            lab.setStyleSheet(f"color: {pal.text};")
        # _remove_btn is a DangerButton — styled by the global stylesheet, so it
        # tracks the theme with no per-widget restyle here.
        self._restyle_track_btn(self._track_btn.isChecked())
        self._restyle_fps_measured()
        self._restyle_ptz_pad()
        for tile in getattr(self, "_preset_tiles", []):
            tile.restyle()
        # Cost chips re-resolve their semantic colors from the active palette.
        self._refresh_cost_chips()
        self._refresh_reid_gating()

    # ── construction ─────────────────────────────────────────────────────────────

    def _build_controls(self) -> None:
        general = self._build_general()
        video = self._build_video_input()
        detection = self._build_detection()
        overlays = self._build_overlays()
        tracking = self._build_tracking()
        self._build_motor_connection()
        framing, adjustments = self._build_framing()
        self._framing_group = framing
        self._build_manual()
        outputs = self._build_outputs()

        for group in (
            general,
            tracking,
            overlays,
            framing,
            outputs,
            adjustments,
            video,
            detection,
            self._motor_section,
            self._manual,
        ):
            self._col.addWidget(group)

        # Remove — the shared destructive button (theme-tracked, no inline color).
        self._remove_btn = DangerButton("Remove Camera")
        self._remove_btn.clicked.connect(self._remove)
        self._col.addWidget(self._remove_btn)

    def _build_general(self) -> CollapsibleGroup:
        # General
        g = CollapsibleGroup(QCoreApplication.translate("PropertiesPanel", "General"))
        gf = _form()
        self._name = QLineEdit()
        self._name.editingFinished.connect(self._schedule)
        gf.addRow(QCoreApplication.translate("PropertiesPanel", "Name"), self._name)
        self._control_status = QLabel()
        self._control_status.setWordWrap(True)
        gf.addRow(QCoreApplication.translate("PropertiesPanel", "Control"), self._control_status)
        self._route = QLabel()
        self._route.setTextFormat(Qt.TextFormat.PlainText)
        self._route.setWordWrap(True)
        gf.addRow(QCoreApplication.translate("PropertiesPanel", "Output"), self._route)
        self._preview = None
        self._preview_button = QToolButton()
        self._preview_button.setText(QCoreApplication.translate("PropertiesPanel", "Clean preview"))
        self._preview_button.setAutoRaise(True)
        self._preview_button.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "See the framed shot without tracking boxes. Uses the existing monitor feed.",
            )
        )
        self._preview_button.setEnabled(self._frames is not None)
        self._preview_button.clicked.connect(self._show_preview)
        self._route_button = QToolButton()
        self._route_button.setText(QCoreApplication.translate("PropertiesPanel", "Outputs…"))
        self._route_button.setAutoRaise(True)
        self._route_button.clicked.connect(self._show_outputs)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        buttons.addWidget(self._preview_button)
        buttons.addWidget(self._route_button)
        buttons.addStretch()
        gf.addRow(buttons)
        g.add_widget(_wrap(gf))
        return g

    def _build_video_input(self) -> CollapsibleGroup:
        camera = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Video input"), expanded=False
        )
        inputs = _form()
        self._source_type = _ro_value()
        self._ro_values.append(self._source_type)
        inputs.addRow(QCoreApplication.translate("PropertiesPanel", "Source"), self._source_type)
        self._address = _ro_value()
        self._ro_values.append(self._address)
        inputs.addRow(QCoreApplication.translate("PropertiesPanel", "Address"), self._address)
        self._substream = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "Use camera sub-stream")
        )
        self._substream.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Pull the camera's lower-resolution sub-stream (IP cameras). Much "
                "cheaper to decode; slightly less detail for detection.",
            )
        )
        self._substream.toggled.connect(self._schedule)
        self._substream_holder = _with_chip(
            self._substream,
            HelpBadge(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Pulls the camera's lower-resolution sub-stream (IP cameras only). "
                    "Much cheaper to decode and keeps the UI responsive; detection loses "
                    "a little detail on small/distant people.",
                )
            ),
        )
        inputs.addRow("", self._substream_holder)
        inputs.addRow(
            QCoreApplication.translate("PropertiesPanel", "Frame rate"),
            _with_chip(
                self._build_fps_row(),
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Frames per second requested from the camera. Higher is smoother for "
                        "tracking but costs more CPU/GPU; the slider's max is the source's "
                        "detected hardware ceiling, and changes apply live.",
                    )
                ),
            ),
        )
        camera.add_widget(_wrap(inputs))
        camera._toggle.clicked.connect(lambda: QTimer.singleShot(0, self, self._reelide_captions))
        return camera

    def _option(self, title: str, help_text: str, slot=None) -> QCheckBox:
        box = QCheckBox(title)
        box.setToolTip(help_text)
        box.toggled.connect(slot or self._schedule)
        return box

    @staticmethod
    def _check_row(form, box: QCheckBox) -> QWidget:
        row = _with_chip(box, HelpBadge(box.toolTip()))
        form.addRow(row)
        return row

    def _build_detection(self) -> CollapsibleGroup:
        self._auto_setup = QPushButton(
            QCoreApplication.translate("PropertiesPanel", "Auto-set tracking rate")
        )
        self._auto_setup.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Start with every frame and adapt to available processing time. Keeps video, framing, model and motor settings.",
            )
        )
        self._auto_setup.clicked.connect(self._auto_rate)
        # Detection
        d = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Detection settings"), expanded=False
        )
        df = _form()
        df.addRow(self._auto_setup)
        self._quality = QComboBox()
        self._quality.addItems(["auto", "high", "balanced", "low"])
        rate_help = (
            "Auto adjusts how often people are detected. High uses your interval. "
            "Balanced scans at most every second frame and low every third. "
            "The detector model stays the same."
        )
        self._quality.setToolTip(rate_help)
        self._quality.currentTextChanged.connect(self._schedule)
        df.addRow(
            QCoreApplication.translate("PropertiesPanel", "Scan rate"),
            _with_chip(self._quality, HelpBadge(rate_help)),
        )
        # Live readout of what "auto" is actually resolving to right now (and why).
        self._quality_effective = QLabel("")
        self._quality_effective.setWordWrap(True)
        self._muted_captions.append(self._quality_effective)
        df.addRow("", self._quality_effective)
        self._detect_interval = ExactValue()
        self._detect_interval.setRange(1, 30)
        self._detect_interval.valueChanged.connect(self._schedule)
        self._detect_chip = CostChip("heavy")
        self._detect_chip.setToolTip(_cost_help("detect_interval"))
        df.addRow(
            QCoreApplication.translate("PropertiesPanel", "Frame interval"),
            _with_chip(
                slider_field(
                    "Frame interval",
                    self._detect_interval,
                    _cost_help("detect_interval"),
                    TrackingConfig().detect_interval,
                ),
                self._detect_chip,
            ),
        )
        # Live readout of the *effective* cadence when the engine auto-adjusts it.
        self._detect_effective = QLabel("")
        self._detect_effective.setWordWrap(True)
        self._muted_captions.append(self._detect_effective)
        df.addRow("", self._detect_effective)
        self._track_reason = QLabel(" ")
        self._track_reason.setWordWrap(False)
        self._track_reason.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._muted_captions.append(self._track_reason)
        df.addRow(self._track_reason)
        self._track_reason.hide()

        self._tracker = QComboBox()
        self._tracker.addItems(["botsort", "deepocsort", "bytetrack"])
        self._tracker.setToolTip(_cost_help("tracker"))
        self._tracker.currentTextChanged.connect(self._schedule)
        self._tracker.currentTextChanged.connect(self._refresh_tracker_tip)
        self._tracker_chip = CostChip("medium")
        self._tracker_chip.setToolTip(_cost_help("tracker"))
        df.addRow(
            QCoreApplication.translate("PropertiesPanel", "Tracker"),
            _with_chip(
                self._tracker,
                self._tracker_chip,
                HelpBadge(_cost_help("tracker")),
            ),
        )
        self._distant_people = self._option(
            QCoreApplication.translate("PropertiesPanel", "Find distant people"),
            "For wide shots where people go undetected. BoT-SORT waits for three scans before showing a weaker match. May add false tracks in busy scenes.",
        )
        distant_row = self._check_row(df, self._distant_people)
        self._tracker.currentTextChanged.connect(
            lambda value: df.setRowVisible(distant_row, value == "botsort")
        )
        d.add_widget(_wrap(df))
        return d

    def _build_overlays(self) -> CollapsibleGroup:
        # Overlays — global on-video display toggles (mirror View ▸ Overlays).
        ov = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Overlays"), expanded=False
        )
        ovf = _form()
        scope = QLabel(
            QCoreApplication.translate(
                "PropertiesPanel", "All camera previews · hidden from outputs"
            )
        )
        scope.setWordWrap(True)
        self._muted_captions.append(scope)
        ovf.addRow(scope)
        self._overlay_boxes: dict[str, QCheckBox] = {}
        cur_ov = _safe(lambda: self._client.overlays(), {}) or {}
        for key, label, tip in (
            (
                "detection",
                QCoreApplication.translate("PropertiesPanel", "Detection boxes"),
                QCoreApplication.translate(
                    "PropertiesPanel", "Show a box around every detected person."
                ),
            ),
            (
                "faces",
                QCoreApplication.translate("PropertiesPanel", "Face boxes"),
                "Show face-recognition boxes with the matched name "
                "(turn on Recognize faces in Services).",
            ),
            (
                "pose",
                QCoreApplication.translate("PropertiesPanel", "Pose skeleton"),
                "Draw the selected person's body skeleton — shows for whoever you "
                "click/track (turn on Body framing in Services).",
            ),
            (
                "prediction",
                QCoreApplication.translate("PropertiesPanel", "Motion prediction"),
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Debug overlay: draw predicted target motion/ghost box. Off by "
                    "default so the target overlay stays one true box plus PTZ aim dot.",
                ),
            ),
        ):
            cb = QCheckBox(label)
            cb.setChecked(bool(cur_ov.get(key, key in {"detection", "faces"})))
            cb.setToolTip(tip)
            cb.toggled.connect(lambda on, k=key: self._client.setOverlay(k, on))
            self._overlay_boxes[key] = cb
            ovf.addRow(_with_chip(cb, HelpBadge(tip)))
        ov.add_widget(_wrap(ovf))

        _connect(self._client, "overlaysChanged", self._refresh_overlay_boxes)
        return ov

    def _build_tracking(self) -> CollapsibleGroup:
        # Tracking
        tr = CollapsibleGroup(QCoreApplication.translate("PropertiesPanel", "Tracking"))
        # Prominent Start/Stop button — the unmistakable master switch (the #1
        # ask was an obvious STOP).  Big, full-width, accent when off / red when
        # on, with enough height that the descender in "Stop" isn't clipped.
        self._track_btn = QPushButton(QCoreApplication.translate("PropertiesPanel", "Track"))
        self._track_btn.setObjectName("trackToggleBtn")
        self._track_btn.setCheckable(True)
        self._track_btn.setMinimumHeight(T.fs(34))
        self._track_btn.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel", "Master on/off for detection-driven PTZ tracking on this camera."
            )
        )
        self._track_btn.toggled.connect(self._on_track_toggled)
        tr.add_widget(self._track_btn)

        # One useful line in every state keeps controls still during changes.
        self._track_state = QLabel(" ")
        self._track_state.setWordWrap(False)
        self._track_state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._muted_captions.append(self._track_state)

        tf = _form()
        self._target_combo = QComboBox()
        self._target_combo.setToolTip(_tr(_TARGET_COMBO_HELP))
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)
        tf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Track person"),
            _with_chip(
                self._target_combo,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Lock tracking to a registered person — the camera follows them whenever they're recognized. Choose “— Anyone —” to follow whoever is detected. Double-click a person in the video to add a name.",
                    )
                ),
            ),
        )
        self._tracking_mode = QComboBox()
        for value, caption in _TRACKING_MODE_CHOICES:
            self._tracking_mode.addItem(_tr(caption), value)
        mode_help = (
            "Stable uses appearance to keep the same person through crossings. "
            "Turn on Recover after crossings in Services. Responsive follows the "
            "latest detection with less delay and works best for one person."
        )
        self._tracking_mode.setToolTip(mode_help)
        self._tracking_mode.currentIndexChanged.connect(self._schedule)
        self._tracking_mode.currentIndexChanged.connect(self._refresh_reid_gating)
        tf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Mode"),
            _with_chip(self._tracking_mode, HelpBadge(mode_help)),
        )
        # Caption shown when Stable is picked but the global ReID feature is off.
        self._mode_caption = QLabel("")
        self._mode_caption.setWordWrap(True)
        self._muted_captions.append(self._mode_caption)
        tf.addRow(self._mode_caption)
        # ReID is no longer a per-camera checkbox: it's the global "reid" feature
        # (Services) combined with the per-camera Mode above ("Stable" uses it).
        # Face recognition likewise has no per-camera toggle — it's the global
        # "face_recognition" feature (Services), gated per the selected target.
        tr.add_widget(_wrap(tf))
        tr.add_widget(self._track_state)
        return tr

    def _build_motor_connection(self) -> None:
        change = self._on_center_stage_toggled
        self._motor_section = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "PTZ connection"), expanded=False
        )
        mf = _form()
        self._motor_section.add_widget(_wrap(mf))
        self._backend = QComboBox()
        for label, value in (
            (QCoreApplication.translate("PropertiesPanel", "Auto"), "auto"),
            (QCoreApplication.translate("PropertiesPanel", "USB · VISCA serial"), "visca_usb"),
            (QCoreApplication.translate("PropertiesPanel", "VISCA IP · Direct"), "visca_direct"),
            (QCoreApplication.translate("PropertiesPanel", "VISCA IP · Traditional"), "visca_ip"),
            (QCoreApplication.translate("PropertiesPanel", "NDI PTZ"), "ndi"),
            ("ONVIF", "onvif"),
        ):
            self._backend.addItem(label, value)
        self._backend.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Choose how to send movement commands. The video cable can be different. Auto looks for a compatible connection.",
            )
        )
        self._backend.currentIndexChanged.connect(change)
        mf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Control"),
            _with_chip(self._backend, HelpBadge(self._backend.toolTip())),
        )
        self._endpoint = MotorAddress()
        self._ptz_address = self._endpoint.lineEdit()
        self._endpoint.activated.connect(self._schedule)
        self._ptz_address.editingFinished.connect(self._schedule)
        self._addr_label = QLabel()
        self._addr_tip = HelpBadge("")
        self._addr_row = _with_chip(self._endpoint, self._addr_tip)
        mf.addRow(self._addr_label, self._addr_row)
        self._protocols = {"visca_ip": "tcp", "visca_direct": "tcp"}
        self._visca_transport = QComboBox()
        for name in ("TCP", "UDP"):
            self._visca_transport.addItem(name, name.lower())
        tip = QCoreApplication.translate(
            "Motor",
            "Match the camera’s raw VISCA port. Start with TCP for reliable delivery. UDP skips retransmission, so a lost Stop may leave the camera moving.",
        )
        self._visca_transport.setToolTip(tip)
        self._visca_transport.currentIndexChanged.connect(change)
        self._protocol_row = _with_chip(self._visca_transport, HelpBadge(tip))
        self._connection_form = mf
        mf.addRow(QCoreApplication.translate("PropertiesPanel", "Transport"), self._protocol_row)
        self._ptz_baud = QComboBox()
        self._ptz_baud.setEditable(True)
        self._ptz_baud.addItems(["9600", "38400", "115200"])
        self._ptz_baud.currentTextChanged.connect(self._schedule)
        self._baud_row = _with_chip(
            self._ptz_baud,
            HelpBadge(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Use the serial speed in your camera manual. The wrong speed can prevent movement.",
                )
            ),
        )
        self._baud_label = QLabel(QCoreApplication.translate("PropertiesPanel", "Baud rate"))
        mf.addRow(self._baud_label, self._baud_row)
        self._motor_state = QLabel()
        self._motor_state.setWordWrap(True)
        self._muted_captions.append(self._motor_state)
        mf.addRow(self._motor_state)
        self._motor_advice = QLabel()
        self._motor_advice.setWordWrap(True)
        self._muted_captions.append(self._motor_advice)
        mf.addRow(self._motor_advice)
        self._network_hint = QLabel(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Ethernet or Wi-Fi both work. Prefer Ethernet for more consistent timing.",
            )
        )
        self._network_hint.setWordWrap(True)
        self._muted_captions.append(self._network_hint)
        mf.addRow(self._network_hint)

    def _build_framing(self) -> tuple[CollapsibleGroup, CollapsibleGroup]:
        # PTZ
        pz = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Framing + PTZ"), expanded=False
        )

        def section(title, group=pz):
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(0, 4, 0, 0)
            layout.setSpacing(6)
            layout.addWidget(section_label(title))
            form = _form()
            layout.addLayout(form)
            group.add_widget(widget)
            return widget, form

        change = self._on_center_stage_toggled
        self._zone_mode = False
        self._zone_draft = {}
        self._follow_mode = QButtonGroup(self)
        self._center_stage = QPushButton(QCoreApplication.translate("PropertiesPanel", "Auto Crop"))
        self._ptz_only = QPushButton("PTZ")
        self._hybrid = QPushButton(QCoreApplication.translate("PropertiesPanel", "Hybrid"))
        mode_row = QHBoxLayout()
        mode_row.setSpacing(3)
        for button, tip in (
            (self._ptz_only, "Move the camera and keep the full sensor view."),
            (self._center_stage, "Follow people digitally without moving the camera."),
            (
                self._hybrid,
                "One shot. The crop follows small shifts. The motor follows larger moves. Share this shot from Outputs.",
            ),
        ):
            button.setObjectName("followMode")
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setAccessibleDescription(tip)
            self._follow_mode.addButton(button)
            mode_row.addWidget(button, 1)
        self._follow_mode.buttonClicked.connect(self._choose_framing)
        self._follow_mode.buttonToggled.connect(lambda _button, on: change() if on else None)
        pz.body.addLayout(mode_row)
        self._mode_hint = QLabel()
        self._mode_hint.setWordWrap(True)
        self._muted_captions.append(self._mode_hint)
        pz.add_widget(self._mode_hint)
        _, pf = section(QCoreApplication.translate("PropertiesPanel", "Composition"))
        self._framing = QComboBox()
        for value, caption in _FRAMING_CHOICES:
            self._framing.addItem(_tr(caption), value)
        self._framing.currentIndexChanged.connect(self._schedule)
        self._framing.currentIndexChanged.connect(
            lambda: None if self._loading else self._update_effective_detection()
        )
        pf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Frame on"),
            _with_chip(
                self._framing,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Choose a body region to aim at. Face works without name recognition. Zoom can change the shot size only when enabled.",
                    )
                ),
            ),
        )
        self._ignore_arms = self._option(
            QCoreApplication.translate("PropertiesPanel", "Ignore raised arms"),
            "Use pose to aim at the torso so a wave has less effect on the shot. Falls back to the person box without pose.",
        )
        self._group_framing = self._option(
            QCoreApplication.translate("PropertiesPanel", "Fit group until a person is selected"),
            "With tracking on, follow the group while no person is selected. Select one person to follow them instead. Fixed zoom can limit who fits.",
        )
        self._guide = self._option(
            QCoreApplication.translate("PropertiesPanel", "Show shot guide"),
            "The white pointer stays where you want the subject. With headroom on, it marks the desired top of the head. Open Clean preview to see the shot without guides.",
        )
        self._portrait = self._option(
            QCoreApplication.translate("PropertiesPanel", "Set space above the head"),
            "Place the top of the person at a fixed distance from the top edge. This replaces target height. Raised hands can affect the estimate.",
            change,
        )
        self._check_row(pf, self._ignore_arms)
        self._pose_hint = QLabel()
        self._pose_hint.setWordWrap(True)
        self._muted_captions.append(self._pose_hint)
        pf.addRow(self._pose_hint)
        self._check_row(pf, self._group_framing)
        tune = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Framing adjustments"), expanded=False
        )
        _, pf = section(QCoreApplication.translate("PropertiesPanel", "Position"), tune)
        self._check_row(pf, self._guide)
        self._guide_caption = QLabel()
        self._guide_caption.setWordWrap(True)
        self._muted_captions.append(self._guide_caption)
        pf.addRow(self._guide_caption)
        self._guide.toggled.connect(self._guide_caption.setVisible)
        self._check_row(pf, self._portrait)

        defaults = PTZConfig()

        def percent(form, name, low, high, default, tip):
            spin = ExactValue()
            spin.setRange(low, high)
            spin.setSuffix("%")
            if low == 0:
                spin.setSpecialValueText(QCoreApplication.translate("PropertiesPanel", "Preset"))
            spin.valueChanged.connect(self._schedule)
            field = slider_field(name, spin, tip, default)
            form.addRow(name, field)
            return spin, field

        self._shot_form = pf
        self._shot_x, self._x_field = percent(
            pf,
            QCoreApplication.translate("PropertiesPanel", "Subject position"),
            20,
            80,
            round(100 * defaults.shot_x),
            "One person, measured from the left edge. Try 33% for left third, 50% for centre or 67% for right third. Groups stay centred.",
        )
        self._headroom, self._head_field = percent(
            pf,
            QCoreApplication.translate("PropertiesPanel", "Headroom"),
            4,
            35,
            round(100 * defaults.headroom),
            "Gap above the person as a percentage of picture height. Default is 11%.",
        )
        self._shot_height, self._height_field = percent(
            pf,
            QCoreApplication.translate("PropertiesPanel", "Target height"),
            0,
            90,
            round(100 * defaults.shot_height),
            "Where the tracking dot sits, measured from the top of the crop. Set to zero for the framing preset.",
        )

        self._crop_section, cf = section(
            QCoreApplication.translate("PropertiesPanel", "Digital zoom")
        )
        self._digital_zoom = self._option(
            QCoreApplication.translate("PropertiesPanel", "Adjust zoom as people move"),
            "Zoom in digitally when a person moves away. Turn off to keep one magnification. Higher zoom loses detail.",
            change,
        )
        self._check_row(cf, self._digital_zoom)
        self._zoom_limit = QComboBox()
        for value in (1.25, 1.5, 2, 2.5, 3, 4, 5, 6):
            self._zoom_limit.addItem(f"{value:g}×", value)
        self._zoom_limit.currentIndexChanged.connect(change)
        self._zoom_label = QLabel()
        cf.addRow(self._zoom_label, self._zoom_limit)
        self._live_zoom = QLabel("—")
        cf.addRow("Current zoom", self._live_zoom)
        self._wide_hint = QLabel()
        self._wide_hint.setWordWrap(True)
        self._muted_captions.append(self._wide_hint)
        cf.addRow(self._wide_hint)
        self._lens_section, lf = section(
            QCoreApplication.translate("PropertiesPanel", "Camera lens")
        )
        self._auto_zoom = self._option(
            QCoreApplication.translate("PropertiesPanel", "Zoom the lens automatically"),
            "Moves the camera lens to keep the chosen shot size. Requires a zoom lens. In Hybrid mode, the lens stays wider and waits for panning to settle before zooming in.",
        )
        self._check_row(lf, self._auto_zoom)
        self._lens_hint = QLabel(
            QCoreApplication.translate(
                "PropertiesPanel", "Automatic lens zoom needs a connected motor with zoom support."
            )
        )
        self._lens_hint.setWordWrap(True)
        self._muted_captions.append(self._lens_hint)
        lf.addRow(self._lens_hint)

        self._zone_section, zf = section(
            QCoreApplication.translate("PropertiesPanel", "When to follow"), tune
        )
        self._zone_form = zf
        self._zone = self._option(
            QCoreApplication.translate("PropertiesPanel", "Ignore small movements"),
            "Let the subject move within a central area. A wider area means less following. Turn on Show movement zones to see the limits.",
            change,
        )
        self._movement_zones = self._option(
            QCoreApplication.translate("PropertiesPanel", "Show movement zones"),
            "For tuning only. Hiding the outlines keeps the same following behavior. They never appear in the output.",
        )
        self._check_row(zf, self._movement_zones)
        self._zone_key = QLabel()
        self._zone_key.setWordWrap(True)
        zf.addRow(self._zone_key)
        self._movement_zones.toggled.connect(self._zone_key.setVisible)
        self._zone_editor = QComboBox()
        self._zone_editor.addItems(
            [
                QCoreApplication.translate("PropertiesPanel", "Camera motor"),
                QCoreApplication.translate("PropertiesPanel", "Digital crop"),
            ]
        )
        self._zone_editor.currentIndexChanged.connect(self._select_zone)
        zf.addRow(QCoreApplication.translate("PropertiesPanel", "Adjust"), self._zone_editor)
        self._check_row(zf, self._zone)
        self._guide_w, self._width_field = percent(
            zf,
            QCoreApplication.translate("PropertiesPanel", "Width"),
            3,
            90,
            lambda: round(
                100 * (defaults.safe_zone_w if self._zone_mode else defaults.crop_zone_w)
            ),
            "Horizontal freedom before following. Increase this if the picture moves too often.",
        )
        self._guide_h, self._zone_height_field = percent(
            zf,
            QCoreApplication.translate("PropertiesPanel", "Height"),
            3,
            90,
            lambda: round(
                100 * (defaults.safe_zone_h if self._zone_mode else defaults.crop_zone_h)
            ),
            "Vertical freedom before following. Increase this for a person who often nods.",
        )
        self._zone_hint = QLabel()
        self._zone_hint.setWordWrap(True)
        self._muted_captions.append(self._zone_hint)
        zf.addRow(self._zone_hint)
        return pz, tune

    def _build_manual(self) -> None:
        self._motor_pad = self._build_ptz_controls()
        self._motor_presets = self._build_presets()
        self._manual = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Manual PTZ"), expanded=False
        )
        self._manual.add_widget(self._motor_pad)
        self._manual.add_widget(self._motor_presets)
        self._manual.hide()

    def _build_ptz_controls(self) -> QWidget:
        """Manual PTZ: a draggable joystick (pan/tilt) beside the button pad."""
        holder = QWidget()
        outer = QVBoxLayout(holder)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(6)
        cap = QLabel(QCoreApplication.translate("PropertiesPanel", "Manual control"))
        self._muted_captions.append(cap)
        head.addWidget(cap)
        head.addWidget(
            HelpBadge(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Drive the camera by hand: drag the joystick or hold a D-pad arrow (including the diagonals) to pan/tilt, hold ＋/－ to zoom — release to stop. ⌂ recalls Home, ☰ opens the camera's menu. The same controls are available when a PTZ device is connected. Tracking pauses while you nudge.",
                )
            )
        )
        head.addStretch(1)
        outer.addLayout(head)
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(14)
        self._joystick = JoystickPad(118)
        self._joystick.moved.connect(lambda pan, tilt: self._nudge(pan, tilt, 0.0))
        row.addWidget(self._joystick)
        row.addWidget(self._build_ptz_pad())
        row.addStretch(1)
        outer.addLayout(row)
        return holder

    def _build_ptz_pad(self) -> QWidget:
        """A clean 3×3 D-pad (8 directions, empty centre) + zoom and Home/Menu.

        Press-and-hold drives ``ptzNudge``; release stops (0,0,0).  There is no
        centre stop button by design — releasing any direction stops motion.
        The 4 diagonals drive pan and tilt together for smooth corner moves.
        """
        holder = QWidget()
        col = QVBoxLayout(holder)
        col.setContentsMargins(0, 4, 0, 0)
        col.setSpacing(8)

        # Row of [3×3 D-pad] [zoom +/- column].
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)

        self._pad_btns: list[QPushButton] = []
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)
        # (label, row, col, (pan, tilt, zoom)) — row 0 top; centre (1,1) is empty.
        dirs = [
            ("↖", 0, 0, (-1, 1, 0)),
            ("↑", 0, 1, (0, 1, 0)),
            ("↗", 0, 2, (1, 1, 0)),
            ("←", 1, 0, (-1, 0, 0)),
            ("→", 1, 2, (1, 0, 0)),
            ("↙", 2, 0, (-1, -1, 0)),
            ("↓", 2, 1, (0, -1, 0)),
            ("↘", 2, 2, (1, -1, 0)),
        ]
        for text, r, c, vec in dirs:
            b = QPushButton(text)
            b.setObjectName("ptzPadBtn")
            b.setFixedSize(T.fs(38), T.fs(34))
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.pressed.connect(lambda v=vec: self._nudge(*v))
            b.released.connect(lambda: self._nudge(0, 0, 0))
            grid.addWidget(b, r, c)
            self._pad_btns.append(b)
        body.addLayout(grid)

        # Prettier zoom controls: a labelled +/- stack.
        zoom_col = QVBoxLayout()
        zoom_col.setContentsMargins(0, 0, 0, 0)
        zoom_col.setSpacing(4)
        self._zoom_in = QPushButton("＋")
        self._zoom_out = QPushButton("－")
        zoom_cap = QLabel(QCoreApplication.translate("PropertiesPanel", "Zoom"))
        zoom_cap.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        zoom_cap.setObjectName("ptzZoomCap")
        for b, vec, tip in (
            (
                self._zoom_in,
                (0, 0, 1),
                QCoreApplication.translate("PropertiesPanel", "Zoom in (hold)"),
            ),
            (
                self._zoom_out,
                (0, 0, -1),
                QCoreApplication.translate("PropertiesPanel", "Zoom out (hold)"),
            ),
        ):
            b.setObjectName("ptzZoomBtn")
            b.setFixedSize(T.fs(38), T.fs(34))
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(tip)
            b.pressed.connect(lambda v=vec: self._nudge(*v))
            b.released.connect(lambda: self._nudge(0, 0, 0))
        zoom_col.addWidget(self._zoom_in)
        zoom_col.addWidget(zoom_cap)
        zoom_col.addWidget(self._zoom_out)
        zoom_col.addStretch(1)
        body.addLayout(zoom_col)
        body.addStretch(1)
        col.addLayout(body)

        # Home / Menu actions row.
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        self._home_btn = QPushButton(QCoreApplication.translate("PropertiesPanel", "⌂  Home"))
        self._home_btn.setObjectName("ptzActionBtn")
        self._home_btn.setMinimumHeight(T.fs(28))
        self._home_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._home_btn.setToolTip(
            QCoreApplication.translate("PropertiesPanel", "Recall the camera's home position.")
        )
        self._home_btn.clicked.connect(self._ptz_home)
        self._menu_btn = QPushButton(QCoreApplication.translate("PropertiesPanel", "☰  Menu"))
        self._menu_btn.setObjectName("ptzActionBtn")
        self._menu_btn.setMinimumHeight(T.fs(28))
        self._menu_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._menu_btn.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel", "Open the camera's on-screen menu (if supported)."
            )
        )
        self._menu_btn.clicked.connect(self._ptz_menu)
        actions.addWidget(self._home_btn, 1)
        actions.addWidget(self._menu_btn, 1)
        col.addLayout(actions)

        self._restyle_ptz_pad()
        return holder

    def _restyle_ptz_pad(self) -> None:
        """Theme-correct styling for the D-pad, zoom, and Home/Menu buttons."""
        pal = T.CURRENT
        pad_css = (
            f"QPushButton#ptzPadBtn, QPushButton#ptzZoomBtn {{"
            f" background: {pal.surface_hov}; color: {pal.text}; border: none;"
            f" border-radius: {T.RADIUS}px; font-size: {T.fs(15)}px; font-weight: 700;"
            f" padding-bottom: 2px; }}"
            f"QPushButton#ptzPadBtn:hover, QPushButton#ptzZoomBtn:hover {{"
            f" background: {T.ACCENT.name()}; color: #ffffff; }}"
            f"QPushButton#ptzPadBtn:pressed, QPushButton#ptzZoomBtn:pressed {{"
            f" background: {T.ACCENT.lighter(120).name()}; color: #ffffff; }}"
            f"QLabel#ptzZoomCap {{ color: {pal.muted}; font-size: {T.fs(10)}px; }}"
            f"QPushButton#ptzActionBtn {{ background: {pal.surface};"
            f" color: {pal.text}; border: 1px solid {pal.border};"
            f" border-radius: {T.RADIUS}px; font-weight: 600; padding: 5px 10px;"
            f" font-size: {T.fs(12)}px; }}"
            f"QPushButton#ptzActionBtn:hover {{ border-color: {T.ACCENT.name()};"
            f" color: {T.ACCENT.name()}; }}"
        )
        for b in getattr(self, "_pad_btns", []):
            b.setStyleSheet(pad_css)
        for name in ("_zoom_in", "_zoom_out", "_home_btn", "_menu_btn"):
            w = getattr(self, name, None)
            if w is not None:
                w.setStyleSheet(pad_css)

    # ── presets ──────────────────────────────────────────────────────────────────

    def _build_presets(self) -> QWidget:
        """A grid of up to six preset tiles (snapshot thumbnail + label).

        Click an occupied tile to recall it; click the ⋯ corner (or an empty
        tile) to save / overwrite / clear.  The thumbnail is grabbed from the
        live frame source when available (see :meth:`_capture_thumbnail`).
        """
        holder = QWidget()
        outer = QVBoxLayout(holder)
        outer.setContentsMargins(0, 8, 0, 0)
        outer.setSpacing(4)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(6)
        cap = QLabel(QCoreApplication.translate("PropertiesPanel", "Presets"))
        self._muted_captions.append(cap)
        head.addWidget(cap)
        head.addWidget(
            HelpBadge(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Saved camera views. Click an occupied preset to recall it. Use a "
                    "tile's ⋯ menu (or click an empty tile) to save the current view, "
                    "overwrite, or clear it. Saving captures a snapshot thumbnail.",
                )
            )
        )
        head.addStretch(1)
        outer.addLayout(head)

        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 0)
        grid.setSpacing(6)
        self._preset_tiles: list[_PresetTile] = []
        for i in range(_PRESET_COUNT):
            tile = _PresetTile(i)
            tile.recallRequested.connect(self._on_preset_recall)
            tile.saveRequested.connect(self._on_preset_save)
            tile.clearRequested.connect(self._on_preset_clear)
            grid.addWidget(tile, i // 3, i % 3)
            self._preset_tiles.append(tile)
        outer.addLayout(grid)
        return holder

    def _preset_slots(self) -> dict[int, dict[str, Any]]:
        """Read the ``ptz.preset_slots`` map from the loaded config (slot → meta)."""
        pz = (self._cfg.get("ptz", {}) or {}) if self._cfg else {}
        raw = pz.get("preset_slots", {}) or {}
        out: dict[int, dict[str, Any]] = {}
        for k, v in raw.items():
            try:
                slot = int(k)
            except (TypeError, ValueError):
                continue
            if isinstance(v, dict):
                out[slot] = v
            elif isinstance(v, str):  # legacy plain-string label
                out[slot] = {"label": v, "thumbnail": None}
        return out

    def _refresh_presets(self) -> None:
        """Render each tile from the current ``preset_slots`` map."""
        slots = self._preset_slots()
        for tile in getattr(self, "_preset_tiles", []):
            meta = slots.get(tile.slot)
            tile.set_state(
                occupied=meta is not None,
                label=(meta or {}).get("label", "") or "",
                thumbnail=(meta or {}).get("thumbnail"),
            )

    def _on_preset_recall(self, slot: int) -> None:
        if not self._camera_id:
            return
        try:
            self._client.recallPtzPreset(self._camera_id, int(slot))
        except Exception:  # noqa: BLE001
            log.debug("recallPtzPreset failed", exc_info=True)

    def _on_preset_save(self, slot: int) -> None:
        """Prompt for a label, grab a thumbnail, and save into *slot*."""
        if not self._camera_id:
            return
        slots = self._preset_slots()
        existing = (slots.get(int(slot)) or {}).get("label", "")
        label, ok = QInputDialog.getText(
            self,
            QCoreApplication.translate("PropertiesPanel", "Save preset"),
            QCoreApplication.translate("PropertiesPanel", "Label for preset {number}:").format(
                number=int(slot) + 1
            ),
            text=existing
            or QCoreApplication.translate("PropertiesPanel", "Preset {number}").format(
                number=int(slot) + 1
            ),
        )
        if not ok:
            return
        thumbnail = self._capture_thumbnail()
        try:
            self._client.savePtzPreset(self._camera_id, int(slot), label.strip(), thumbnail or "")
        except Exception:  # noqa: BLE001
            log.debug("savePtzPreset failed", exc_info=True)
        # Reflect immediately (the config write-back is async); configChanged
        # will re-render with the authoritative state shortly after.
        for tile in getattr(self, "_preset_tiles", []):
            if tile.slot == int(slot):
                tile.set_state(occupied=True, label=label.strip(), thumbnail=thumbnail)

    def _on_preset_clear(self, slot: int) -> None:
        """Clear a slot by saving an empty preset (label="", no thumbnail)."""
        if not self._camera_id:
            return
        if (
            QMessageBox.question(
                self,
                QCoreApplication.translate("PropertiesPanel", "Clear preset"),
                QCoreApplication.translate("PropertiesPanel", "Clear preset {number}?").format(
                    number=int(slot) + 1
                ),
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self._client.savePtzPreset(self._camera_id, int(slot), "", "")
        except Exception:  # noqa: BLE001
            log.debug("clear preset (savePtzPreset) failed", exc_info=True)
        for tile in getattr(self, "_preset_tiles", []):
            if tile.slot == int(slot):
                tile.set_state(occupied=False, label="", thumbnail=None)

    def _capture_thumbnail(self) -> str:
        """Grab the current camera frame as a JPEG ``data:`` URI, or "".

        Uses the same live-frame handle the camera tiles use
        (``frame_source.latest_qimage(camera_id)``).  Returns an empty string
        when no frame source is wired or no frame is available yet — the preset
        still saves, just without a snapshot.
        """
        frames = getattr(self, "_frames", None)
        if frames is None or not self._camera_id:
            # TODO: no frame handle wired — pass ``frame_source=`` to
            # PropertiesPanel(...) to enable snapshot thumbnails.
            return ""
        try:
            img = frames.latest_qimage(self._camera_id)
        except Exception:  # noqa: BLE001
            log.debug("latest_qimage failed", exc_info=True)
            return ""
        if img is None or img.isNull():
            return ""
        try:
            scaled = img.scaled(
                QSize(160, 160),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            ba = QByteArray()
            buf = QBuffer(ba)
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            scaled.save(buf, "JPEG", 70)
            buf.close()
            b64 = base64.b64encode(bytes(ba)).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
        except Exception:  # noqa: BLE001
            log.debug("thumbnail encode failed", exc_info=True)
            return ""

    def _on_config_changed(self, camera_id: str) -> None:
        if camera_id == self._camera_id:
            pending = self._cfg.get("ptz", {}).get("discover_framing")
            # Re-pull just the preset state (cheap; avoids clobbering edits in flight).
            self._cfg = (
                _safe(lambda: self._client.getCameraConfig(self._camera_id), self._cfg) or self._cfg
            )
            if pending and self._cfg.get("ptz", {}).get("backend") == "digital":
                self._center_stage.setChecked(True)
            self._refresh_presets()

    def _build_fps_row(self) -> QWidget:
        """A frame-rate slider with a live value + measured-fps readout.

        The slider's max tracks the source's *detected* hardware fps ceiling
        (``client.source_fps_cap``) when known, and moving it applies the new
        rate live via ``client.setTargetFps`` on release/keyboard changes.
        """
        holder = QWidget()
        col = QVBoxLayout(holder)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(8)
        self._fps = ValueSlider(30)
        self._fps.setAccessibleName("Camera frame rate")
        self._fps.setRange(1, 60)
        self._fps.setTracking(False)
        self._fps.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Frames per second to request from the camera. Higher is smoother for "
                "tracking but uses more CPU/GPU; the cap reflects the source's "
                "detected hardware maximum. Double-click to reset to 30 fps or the camera limit.",
            )
        )
        self._fps.sliderMoved.connect(self._set_fps_value_label)
        self._fps.valueChanged.connect(self._on_fps_changed)
        self._fps_value = QLabel(QCoreApplication.translate("PropertiesPanel", "30 fps"))
        self._fps_value.setMinimumWidth(48)
        self._fps_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self._fps, 1)
        top.addWidget(self._fps_value)
        col.addLayout(top)
        self._fps_measured = QLabel("")
        self._fps_measured.setObjectName("fpsMeasured")
        # This caption grows a long suffix under load ("— source isn't reaching
        # 30 fps") — it must WRAP, and must never widen the form (a QLabel's
        # minimum width is otherwise its full text width).
        self._fps_measured.setWordWrap(True)
        self._fps_measured.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._restyle_fps_measured()
        col.addWidget(self._fps_measured)
        return holder

    def _restyle_fps_measured(self) -> None:
        """Theme-aware styling for the measured-fps caption (re-runs on switch)."""
        self._fps_measured.setStyleSheet(f"color: {T.CURRENT.muted}; font-size: {T.fs(11)}px;")

    def _fps_cap(self) -> int:
        """The slider max: trusted hardware cap, else current requested rate.

        When AVFoundation/OpenCV reports a real source ceiling we trust it. When
        the cap is still unknown, do not invent a USB 60 fps range for a 30 fps
        camera; expose the configured/measured neighborhood instead.
        """
        cap = 0.0
        if self._camera_id:
            cap = _safe(lambda: float(self._client.sourceFpsCap(self._camera_id)), 0.0)
        if cap and cap >= 1.0:
            return int(round(cap))
        src = (self._cfg.get("source", {}) or {}) if self._cfg else {}
        configured = int(round(float(src.get("fps", 30) or 30)))
        measured = 0
        if self._camera_id:
            measured = int(
                round(
                    _safe(
                        lambda: float(self._client.cameraModel.get_record(self._camera_id).fps),
                        0.0,
                    )
                    or 0.0
                )
            )
        return max(1, min(120, max(30, configured, measured)))

    def _has_trusted_fps_cap(self) -> bool:
        if not self._camera_id:
            return False
        cap = _safe(lambda: float(self._client.sourceFpsCap(self._camera_id)), 0.0)
        return bool(cap and cap >= 1.0)

    def _refresh_substream_visibility(self, src: dict[str, Any]) -> None:
        """Show the substream toggle only when this source has a usable alternate stream."""
        supported = _source_supports_substream(src)
        self._substream_holder.setVisible(supported)
        self._substream.setEnabled(supported)
        if not supported:
            self._substream.blockSignals(True)
            self._substream.setChecked(False)
            self._substream.blockSignals(False)

    # ── public ─────────────────────────────────────────────────────────────────

    def _show_preview(self):
        if self._frames is None or not self._camera_id:
            return
        if self._preview is None:
            self._preview = ShotPreview(self, self._frames)
        self._preview.present(self._camera_id, self._name.text())

    def _show_outputs(self):
        self._show_group(self._outputs_group)

    def _show_framing(self):
        self._show_group(self._framing_group)

    def _show_group(self, group):
        if not group._expanded:
            group._toggle.click()
        QTimer.singleShot(0, self, lambda: self._scroll.ensureWidgetVisible(group, 0, 12))

    def _used_unity_devices(self) -> set[str]:
        devices = set()
        for cid in self._client.cameraModel.camera_ids():
            if cid == self._camera_id:
                continue
            ptz = self._client.getCameraConfig(cid).get("ptz", {})
            if ptz.get("native_camera_out") and ptz.get("unity_device"):
                devices.add(ptz["unity_device"].casefold())
        return devices

    def _show_unity_devices(self, on: bool):
        from autoptz.engine.pipeline.native_camera import unity_devices

        self._output_form.setRowVisible(self._unity, on)
        if not on:
            return
        used = self._used_unity_devices()
        saved = self._unity.currentText()
        choices = [name for name in unity_devices() if name.casefold() not in used]
        self._unity.clear()
        self._unity.addItems(choices)
        if self._loading or (saved and saved.casefold() not in used):
            self._unity.setEditText(saved)

    def _build_outputs(self) -> CollapsibleGroup:
        output = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Outputs"), expanded=False
        )
        self._outputs_group = output
        pf = _form()
        hint = QLabel(
            QCoreApplication.translate(
                "PropertiesPanel",
                "OBS is optional. The clean preview works without any output. Share one framed shot with the apps you choose.",
            )
        )
        hint.setWordWrap(True)
        self._muted_captions.append(hint)
        pf.addRow(hint)
        pf.addRow(
            section_label(QCoreApplication.translate("PropertiesPanel", "Webcam for video apps"))
        )
        windows = sys.platform == "win32"
        self._native_out = self._option(
            "Use Unity Capture" if windows else "Create webcam",
            "Choose this source as a local webcam in a meeting or video app. Sends clean video at up to 720p, 30 fps. Other apps with camera access can see it.",
        )
        native_row = self._check_row(pf, self._native_out)
        if sys.platform == "darwin":
            manage = QToolButton()
            manage.setAutoRaise(True)
            manage.setText(self.tr("Manage…"))
            manage.setToolTip(self.tr("Stop all webcam feeds or remove the Mac camera extension."))
            manage.clicked.connect(self._manage_webcams)
            native_row.layout().addWidget(manage)
        if windows:
            self._unity = QComboBox()
            self._unity.setEditable(True)
            self._unity.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self._unity.lineEdit().setPlaceholderText(
                QCoreApplication.translate("PropertiesPanel", "Choose or enter device")
            )
            self._unity.lineEdit().setMaxLength(128)
            self._unity.lineEdit().editingFinished.connect(self._schedule)
            self._unity.activated.connect(self._schedule)
            pf.addRow(QCoreApplication.translate("PropertiesPanel", "Device"), self._unity)
            self._native_out.toggled.connect(
                lambda on: None if self._loading else self._show_unity_devices(on)
            )
        self._native_status = QLabel()
        self._native_status.setTextFormat(Qt.TextFormat.PlainText)
        self._native_status.setWordWrap(True)
        self._muted_captions.append(self._native_status)
        pf.addRow(self._native_status)
        if sys.platform == "darwin":
            from .webcam_setup import WebcamSetup

            self._setup_webcams = WebcamSetup()
            self._setup_webcams.changed.connect(self._refresh_route)
            self._setup_webcams.removed.connect(self._disable_webcams)
            pf.addRow(self._setup_webcams)
        self._native_out.toggled.connect(lambda: self._refresh_route())
        pf.addRow(section_label(QCoreApplication.translate("PropertiesPanel", "Local link")))
        self._browser_out = self._option(
            QCoreApplication.translate("PropertiesPanel", "Share in a browser"),
            "Open on this computer in a browser or OBS Browser Source. Each live shot needs extra JPEG encoding while viewed. Keep the link private.",
        )
        self._check_row(pf, self._browser_out)
        self._copy_link = QPushButton(
            QCoreApplication.translate("PropertiesPanel", "Copy local link")
        )
        self._copy_link.clicked.connect(self._copy_browser_link)
        self._browser_status = QLabel()
        self._browser_status.setWordWrap(True)
        self._browser_status.setTextFormat(Qt.TextFormat.PlainText)
        pf.addRow(self._copy_link)
        pf.addRow(self._browser_status)
        self._browser_out.toggled.connect(self._refresh_browser)
        self._vcam_out = self._option(
            "Use existing loopback"
            if sys.platform.startswith("linux")
            else "Use OBS Virtual Camera",
            "Uses the first available v4l2loopback device. Use Create webcam for separate devices."
            if sys.platform.startswith("linux")
            else "Requires the OBS virtual camera driver. Only one source can use it at a time. Switching here moves that output. Leave OBS’s own virtual camera stopped.",
        )
        self._output_status = QLabel()
        self._output_status.setWordWrap(True)
        pf.addRow(section_label(QCoreApplication.translate("PropertiesPanel", "Network")))
        self._ndi_out = self._option(
            QCoreApplication.translate("PropertiesPanel", "Share via NDI"),
            "Publishes video to receivers on your network. Use a different name for each camera. Leave off for local browser links.",
        )
        self._check_row(pf, self._ndi_out)
        self._ndi_name = QLineEdit()
        self._ndi_name.editingFinished.connect(self._schedule)
        self._output_form = pf
        self._ndi_out.toggled.connect(
            lambda on: self._output_form.setRowVisible(self._ndi_name, on)
        )
        pf.addRow(QCoreApplication.translate("PropertiesPanel", "Feed name"), self._ndi_name)
        pf.addRow(section_label(QCoreApplication.translate("PropertiesPanel", "Existing driver")))
        self._check_row(pf, self._vcam_out)
        pf.addRow(self._output_status)
        output.add_widget(_wrap(pf))
        return output

    def _disable_webcams(self):
        # Commit pending edits before patching only the native output flag.
        current = self._camera_id
        self.set_camera("")
        try:
            for cid in self._client.cameraModel.camera_ids():
                if self._client.getCameraConfig(cid).get("ptz", {}).get("native_camera_out"):
                    self._client.updateCameraConfigPatch(cid, {"ptz": {"native_camera_out": False}})
        finally:
            self.set_camera(current)

    def _manage_webcams(self):
        from .webcam_setup import WebcamManager

        manager = WebcamManager(self, self.window())
        manager.exec()
        manager.deleteLater()

    def _refresh_route(self, live=None):
        routes = []
        setup_hint = ""
        if hasattr(self, "_setup_webcams"):
            setup_hint = self._setup_webcams.describe(
                self._native_out.isChecked(),
                native_status(live) in {"Sending", "Waiting for a reader"},
            )
        self._native_status.setVisible(self._native_out.isChecked() or sys.platform != "darwin")
        if self._native_out.isChecked():
            status = native_status(live)
            if getattr(
                getattr(self, "_setup_webcams", None), "state", None
            ) == "ready" and status in {"Waiting for webcam setup", "Waiting for macOS"}:
                status = "Webcams enabled. If video does not start, quit and reopen AutoPTZ."
            if sys.platform == "win32" and not self._unity.currentText().strip():
                status = "Choose an unused Unity Capture device"
            fps = getattr(live, "native_camera_fps", 0.0)
            if status == "Sending" and fps > 0:
                status = f"Sending {fps:.1f} fps"
            routes.append(f"Webcam · {status}")
            label = getattr(live, "native_camera_name", "")
            self._native_status.setText(setup_hint or (f"{label} · {status}" if label else status))
        elif sys.platform == "darwin":
            self._native_status.clear()
        elif sys.platform == "win32":
            self._native_status.setText(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Install Unity Capture and use a different device name for each source.",
                )
            )
        else:
            self._native_status.setText(
                QCoreApplication.translate(
                    "PropertiesPanel", "One per source. Requires v4l2loopback and v4l2loopback-ctl."
                )
            )
        if self._browser_out.isChecked():
            viewers = getattr(live, "browser_viewers", 0)
            routes.append(
                f"Link · {viewers} viewing"
                if viewers
                else "Local link · ready"
                if getattr(live, "browser_port", 0)
                else "Local link · waiting"
            )
        if self._vcam_out.isChecked():
            state = getattr(live, "virtual_camera_state", "off")
            driver = "Loopback" if sys.platform.startswith("linux") else "OBS webcam"
            routes.append(
                driver
                if state == "active"
                else f"{driver} · " + ("unavailable" if state == "unavailable" else "waiting")
            )
        if self._ndi_out.isChecked():
            routes.append("NDI")
        summary = " · ".join(routes) or "Preview only"
        if summary != self._route.text():
            self._route.setText(summary)

    def set_camera(self, camera_id: str) -> None:
        if self._preview is not None and self._camera_id != camera_id:
            self._preview.close()
        self._finish_adjustment()
        if self._push_timer.isActive():
            self._push_timer.stop()
            self._push()
        self._camera_id = camera_id or ""
        self._empty.setVisible(not self._camera_id)
        self._scroll.setVisible(bool(self._camera_id))
        if self._camera_id:
            self._load()
            # Elided values (Address, tracking captions) were set while the
            # layout was still settling — re-elide once widths are real.
            QTimer.singleShot(0, self._reelide_captions)

    # ── load / push ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        cfg = _safe(lambda: self._client.getCameraConfig(self._camera_id), {}) or {}
        self._cfg = cfg
        self._loading = True
        try:
            src = cfg.get("source", {}) or {}
            tr = cfg.get("tracking", {}) or {}
            pz = cfg.get("ptz", {}) or {}
            self._name.setText(cfg.get("name", ""))
            self._source_type.setText(src.get("source_label") or str(src.get("type", "—")).upper())
            # Long addresses (NDI names / RTSP URLs) are elided with the full
            # value on the tooltip so they can never widen the form.
            self._set_caption(self._address, _short(src.get("address", "")))
            self._refresh_substream_visibility(src)
            self._substream.setChecked(bool(src.get("substream", False)))
            cap = self._fps_cap()
            self._fps.blockSignals(True)
            self._fps.setRange(1, cap)
            self._fps.setValue(min(int(src.get("fps", 30) or 30), cap))
            self._fps.blockSignals(False)
            self._set_fps_value_label(self._fps.value())
            self._update_measured_fps()
            _set_combo(self._quality, tr.get("quality_floor", "auto"))
            self._detect_interval.setValue(int(tr.get("detect_interval", 1) or 1))
            _set_combo_data(self._tracking_mode, tr.get("tracking_mode", "stable"))
            _set_combo(self._tracker, tr.get("tracker", "botsort"))
            self._distant_people.setChecked(bool(tr.get("distant_people", False)))
            # Framing: read ``tracking.framing``; fall back to a legacy ``aim_region``
            # key from older configs so the selection migrates instead of resetting.
            _set_combo_data(
                self._framing,
                tr.get("framing") or tr.get("aim_region") or "upper_body",
            )
            self._ignore_arms.setChecked((tr.get("aim_body_mode") or "torso") == "torso")
            self._group_framing.setChecked(bool(tr.get("group_framing", False)))
            backend = pz.get("backend", "auto")
            digital = backend == "digital"
            selected = (
                self._center_stage
                if digital
                else self._hybrid
                if pz.get("hybrid_framing", False)
                else self._ptz_only
            )
            selected.setChecked(True)
            _set_combo_data(self._backend, pz.get("motor_backend", "auto") if digital else backend)
            self._digital_zoom.setChecked(pz.get("digital_auto_zoom", True))
            self._guide.setChecked(pz.get("framing_guide", False))
            self._movement_zones.setChecked(pz.get("show_movement_zones", False))
            with QSignalBlocker(self._zone_editor):
                self._zone_editor.setCurrentIndex(0)
            self._zone_mode = not digital
            self._zone_draft = {
                True: (
                    round(100 * pz.get("safe_zone_w", 0.15)),
                    round(100 * pz.get("safe_zone_h", 0.22)),
                    pz.get("safe_zone_enabled", True),
                ),
                False: (
                    round(100 * pz.get("crop_zone_w", 0.08)),
                    round(100 * pz.get("crop_zone_h", 0.08)),
                    pz.get("crop_zone_enabled")
                    if pz.get("crop_zone_enabled") is not None
                    else (pz.get("safe_zone_enabled", True) or pz.get("hybrid_framing", False)),
                ),
            }
            self._zone.setChecked(self._zone_draft[not digital][2])
            self._portrait.setChecked(pz.get("head_framing", False))
            self._headroom.setValue(round(100 * pz.get("headroom", 0.11)))
            self._shot_x.setValue(round(100 * pz.get("shot_x", 0.5)))
            self._shot_height.setValue(round(100 * pz.get("shot_height", 0)))
            self._guide_w.setValue(self._zone_draft[not digital][0])
            self._guide_h.setValue(self._zone_draft[not digital][1])
            self._endpoint.load(
                self._backend.currentData(), pz.get("address") or "", src.get("address", "")
            )
            self._protocols = {
                "visca_ip": pz.get("visca_transport", "tcp"),
                "visca_direct": pz.get("direct_transport", "tcp"),
            }
            _set_combo_data(
                self._visca_transport, self._protocols.get(self._backend.currentData(), "tcp")
            )
            self._ptz_baud.setCurrentText(str(pz.get("baud", 9600)))
            self._auto_zoom.setChecked(bool(pz.get("auto_zoom", False)))
            self._on_center_stage_toggled()
            limit = float(pz.get("digital_max_zoom", 0))
            # Retain old saved values only on the camera that used them.
            while self._zoom_limit.count() > 8:
                self._zoom_limit.removeItem(8)
            if self._zoom_limit.findData(limit) < 0:
                if limit == 0:
                    label = "Automatic" if self._digital_zoom.isChecked() else "Saved shot size"
                else:
                    label = "1× (no crop)" if limit == 1 else f"{limit:g}×"
                self._zoom_limit.addItem(label, limit)
            self._zoom_limit.setCurrentIndex(self._zoom_limit.findData(limit))
            self._ndi_name.setText(pz.get("ndi_output_name", ""))
            self._ndi_name.setPlaceholderText("AutoPTZ " + self._name.text())
            self._output_form.setRowVisible(self._ndi_name, bool(pz.get("ndi_out", False)))

            self._native_out.setChecked(bool(pz.get("native_camera_out")))
            if sys.platform == "win32":
                self._unity.clear()
                self._unity.setEditText(pz.get("unity_device", ""))
                self._show_unity_devices(self._native_out.isChecked())
            self._browser_out.setChecked(bool(pz.get("browser_out")))
            self._refresh_browser()
            self._vcam_out.setChecked(bool(pz.get("vcam_out", False)))
            self._ndi_out.setChecked(bool(pz.get("ndi_out", False)))
            self._refresh_presets()
            # Tracking target + on/off (driven via dedicated client calls).
            enabled = _safe(
                lambda: bool(self._client.cameraModel.get_record(self._camera_id).tracking_enabled),
                False,
            )
            self._track_btn.blockSignals(True)
            self._track_btn.setChecked(enabled)
            self._apply_track_label(enabled)
            self._track_btn.blockSignals(False)
            self._reload_targets()
        finally:
            self._loading = False
        self._refresh_cost_chips()
        self._refresh_reid_gating()
        self._update_effective_detection()
        self._update_tracking_state_row()

    def _refresh_reid_gating(self) -> None:
        """Grey Mode▸Stable when the global ReID feature is off, and caption why.

        Stable mode depends on the ReID feature (Services). When it's off, Stable
        can't hold via ReID, so we disable the option and note that a still-stored
        Stable selection behaves like Responsive until ReID is turned back on."""
        from autoptz.engine.runtime.diagnostics import reid_status

        available = reid_status()["state"] == "ok"
        reid_on = available and bool(
            (_safe(lambda: self._client.features(), {}) or {}).get("reid", True)
        )
        missing = "Basic tracking is active. Stable needs optional BoxMOT. See Help → Setup guide."

        idx = self._tracking_mode.findData("stable")
        model = self._tracking_mode.model()
        item = model.item(idx) if (idx >= 0 and hasattr(model, "item")) else None
        if item is not None:
            item.setEnabled(reid_on)
            item.setToolTip(
                ""
                if reid_on
                else (
                    "Turn on Recover after crossings in Services to use Stable"
                    if available
                    else missing
                )
            )
            item.setData(QColor(T.CURRENT.text), Qt.ItemDataRole.ForegroundRole)
            item.setData(QColor(T.CURRENT.surface), Qt.ItemDataRole.BackgroundRole)
            if not reid_on:
                item.setData(QColor(T.CURRENT.muted), Qt.ItemDataRole.ForegroundRole)
                item.setData(QColor(T.CURRENT.surface_alt), Qt.ItemDataRole.BackgroundRole)
        for value, _caption in _TRACKING_MODE_CHOICES:
            row = self._tracking_mode.findData(value)
            opt = model.item(row) if (row >= 0 and hasattr(model, "item")) else None
            if opt is not None and value != "stable":
                opt.setData(QColor(T.CURRENT.text), Qt.ItemDataRole.ForegroundRole)
                opt.setData(QColor(T.CURRENT.surface), Qt.ItemDataRole.BackgroundRole)
        self._tracking_mode.view().setPalette(self.palette())
        cur = self._tracking_mode.currentData()
        if not available and cur == "stable":
            self._mode_caption.setText(missing)
            self._mode_caption.setVisible(True)
        elif not reid_on and cur == "stable":
            self._mode_caption.setText(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Using Responsive. Turn on Recover after crossings in Services to use Stable.",
                )
            )
            self._mode_caption.setVisible(True)
        else:
            self._mode_caption.clear()
            self._mode_caption.setVisible(False)

    def _begin_adjustment(self) -> None:
        self._dragging_value = True
        self._push_timer.stop()

    def _preview_guide(self) -> None:
        if self._loading or not self._dragging_value:
            return
        rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)
        if not rec or not rec.camera_config:
            return
        zone = "safe_zone_" if self._zone_mode else "crop_zone_"
        slider = self.sender()
        tuning_zone = isinstance(slider, ValueSlider) and slider.parentWidget() in (
            self._width_field,
            self._zone_height_field,
        )
        rec.guide_preview = rec.camera_config.ptz.model_copy(
            update={
                "framing_guide": True,
                "show_movement_zones": self._movement_zones.isChecked() or tuning_zone,
                # During a drag isolate the boundary being edited on the monitor.
                **(
                    {"crop_zone_enabled" if self._zone_mode else "safe_zone_enabled": False}
                    if tuning_zone
                    else {}
                ),
                "head_framing": self._portrait.isChecked(),
                "headroom": self._headroom.value() / 100,
                "shot_x": self._shot_x.value() / 100,
                "shot_height": self._shot_height.value() / 100,
                zone + "enabled": self._zone.isChecked(),
                zone + "w": self._guide_w.value() / 100,
                zone + "h": self._guide_h.value() / 100,
            }
        )

    def _finish_adjustment(self) -> None:
        if self._dragging_value:
            self._dragging_value = False
            rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)
            if rec:
                rec.guide_preview = None
            if not self._loading:
                self._push_timer.stop()
                self._push()

    def _schedule(self) -> None:
        if self._loading or not self._camera_id:
            return
        self._refresh_cost_chips()
        if not self._dragging_value:
            self._push_timer.start()

    def _refresh_overlay_boxes(self) -> None:
        """Mirror the global overlay flags into the checkboxes (e.g. View-menu toggle)."""
        cur = _safe(lambda: self._client.overlays(), {}) or {}
        for key, cb in getattr(self, "_overlay_boxes", {}).items():
            on = bool(cur.get(key, key == "detection"))
            if cb.isChecked() != on:
                cb.blockSignals(True)
                cb.setChecked(on)
                cb.blockSignals(False)

    def _refresh_tracker_tip(self) -> None:
        tracker_tip = _TRACKER_HELP.get(self._tracker.currentText())
        tip = _tr(tracker_tip) if tracker_tip else _cost_help("tracker")
        self._tracker.setToolTip(tip)

    def _choose_framing(self, *_):
        if (
            self._camera_id
            and not self._loading
            and self._cfg.get("ptz", {}).get("discover_framing")
        ):
            self._push_timer.stop()
            self._client.updateCameraConfigPatch(
                self._camera_id, {"ptz": {"discover_framing": False}}
            )
            self._push()

    def _on_center_stage_toggled(self, *_: object) -> None:
        motor = not self._center_stage.isChecked()
        crop = not self._ptz_only.isChecked()
        wide = crop and self._zoom_limit.currentData() == 1
        self._motor_section.setVisible(motor)
        self._backend.setEnabled(motor)
        mode = self._backend.currentData()
        if not self._loading:
            previous = self._endpoint.mode
            if previous != mode:
                if previous in self._protocols:
                    self._protocols[previous] = self._visca_transport.currentData()
                with QSignalBlocker(self._visca_transport):
                    _set_combo_data(self._visca_transport, self._protocols.get(mode, "tcp"))
            self._endpoint.switch(mode)
        usb = mode == "visca_usb"
        self._connection_form.setRowVisible(
            self._protocol_row, mode in ("visca_ip", "visca_direct")
        )
        self._addr_label.setText("Serial port" if usb else "Address")
        tip = (
            "Select the camera's USB serial adapter or enter its port. A webcam cable alone may only carry video."
            if usb
            else "Choose the host from the video source or enter host:port. The video and control ports can differ. Auto can discover NDI and USB control with a blank address."
        )
        self._addr_tip.set_help(tip)
        self._endpoint.setToolTip(tip)
        self._ptz_address.setPlaceholderText(
            "Select or enter port"
            if usb
            else "Auto-detect"
            if mode == "auto"
            else "Choose host or type address"
        )
        for widget in (self._addr_row, self._addr_label):
            widget.setVisible(mode != "ndi")
        for widget in (self._baud_label, self._baud_row):
            widget.setVisible(usb)
        self._crop_section.setVisible(crop)
        automatic = self._digital_zoom.isChecked()
        self._zoom_label.setText("Maximum zoom" if automatic else "Fixed zoom")
        value = self._zoom_limit.currentData()
        if value == 0:
            self._zoom_limit.setItemText(
                self._zoom_limit.currentIndex(), "Automatic" if automatic else "Saved shot size"
            )
        if wide:
            hint = "Saved at 1×. Choose 1.5× or higher to let the crop follow."
        elif automatic:
            hint = "Choose Frame on for a tighter or wider shot. Raising the limit only helps when the current zoom reaches it."
        else:
            hint = "Stays at this zoom even up close. Turn on automatic zoom to avoid cutting off the subject."
        self._wide_hint.setText(hint)
        self._lens_section.setVisible(motor)
        self._shot_form.setRowVisible(self._head_field, self._portrait.isChecked())
        self._shot_form.setRowVisible(
            self._height_field, crop and not wide and not self._portrait.isChecked()
        )
        self._zone_section.setVisible(motor or not wide)
        self._guide.setEnabled(motor or not wide)
        self._guide_caption.setText(
            "1× leaves no room to crop."
            if not motor and wide
            else "The pointer marks where the top of the head should sit. The line shows the requested gap above it."
            if self._portrait.isChecked()
            else "The pointer marks where the tracking dot should sit. The dot moves with the person."
        )
        self._guide_caption.setVisible(self._guide.isChecked())
        self._x_field.setEnabled(motor or not wide)
        self._portrait.setEnabled(motor or not wide)
        self._head_field.setEnabled(motor or not wide)
        dual = self._hybrid.isChecked() and not wide
        self._zone_form.setRowVisible(self._zone_editor, dual)
        if not dual:
            with QSignalBlocker(self._zone_editor):
                self._zone_editor.setCurrentIndex(0)
        self._select_zone(self._zone_editor.currentIndex())
        rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)
        source = self._cfg.get("source", {}).get("type", "")
        for index in range(self._backend.count()):
            option = self._backend.itemData(index)
            self._backend.setItemData(
                index,
                motor_advice(
                    option,
                    source,
                    self._visca_transport.currentData() == "udp"
                    if option == mode
                    else self._protocols.get(option) == "udp",
                ),
                Qt.ItemDataRole.ToolTipRole,
            )
        self._refresh_connection(
            getattr(rec, "telemetry", None)
            if getattr(self._client, "engineRunning", False)
            else None
        )
        self._schedule()

    def _select_zone(self, index: int) -> None:
        """Switch the editor without switching the camera or sending a command."""
        crop = not self._ptz_only.isChecked() and self._zoom_limit.currentData() != 1
        motor = not self._center_stage.isChecked()
        edit_motor = motor and not (crop and index == 1)
        if not self._loading and self._zone_mode != edit_motor:
            self._zone_draft[self._zone_mode] = (
                self._guide_w.value(),
                self._guide_h.value(),
                self._zone.isChecked(),
            )
            self._zone_mode = edit_motor
            width, height, enabled = self._zone_draft[edit_motor]
            self._loading = True
            try:
                self._guide_w.setValue(width)
                self._guide_h.setValue(height)
            finally:
                self._loading = False
            with QSignalBlocker(self._zone):
                self._zone.setChecked(enabled)
        self._zone.setText(
            "Hold camera for small movements" if edit_motor else "Hold crop for small movements"
        )
        enabled = self._zone.isChecked()
        for field in (self._width_field, self._zone_height_field):
            self._zone_form.setRowVisible(field, enabled)

        def status(key):
            on = enabled if key == edit_motor else self._zone_draft.get(key, (0, 0, False))[2]
            return "" if on else " (off)"

        lines = []
        shape = self._cfg.get("ptz", {}).get("safe_zone_roundness", 1)
        label = "oval" if shape == 1 else "rectangle" if shape == 0 else "rounded zone"
        if crop:
            lines.append(f"Cyan {label} · crop stays still inside" + status(False))
        if motor:
            lines.append(f"Gold {label} · motor stays still inside" + status(True))
            if crop and not status(True):
                lines.append("Gold moves on screen as the crop slides across the camera view.")
        self._zone_key.setText("\n".join(lines))
        self._zone_key.setVisible(self._movement_zones.isChecked())
        self._zone_hint.setText(
            "Custom motor zone off. The camera keeps a small central tolerance."
            if edit_motor and not enabled
            else "Crop hold is off. The crop still glides."
            if not enabled
            else "Size uses the full sensor. The motor zone includes 25% extra travel to prevent repeated starts. The camera can keep moving until settled."
            if edit_motor
            else "Size uses the cropped picture. Small shifts inside the zone are ignored. Frame edges can limit placement."
        )

    def _refresh_pose_hint(self, live) -> None:
        features = _safe(lambda: self._client.features(), {}) or {}
        pose = next(
            (row for row in getattr(live, "runtime_services", ()) if row.key == "pose"), None
        )
        if not features.get("detection", True):
            reason = "Turn on Find people in Services first."
        elif not features.get("pose", True):
            reason = "Body framing is off in Services. Using the person box."
        elif pose and pose.state in {"failed", "disabled"}:
            reason = "Body framing unavailable. Check the pose model in Manage Models. Using the person box."
        else:
            reason = ""
        self._ignore_arms.setEnabled(not reason)
        self._pose_hint.setText(
            reason or "Face aims near the head. Recognize faces is only needed for names."
        )
        self._pose_hint.setVisible(bool(reason) or self._framing.currentData() == "face")

    def _refresh_connection(self, tel=None):
        mode = self._backend.currentData()
        current = getattr(getattr(tel, "ptz", None), "backend", "")
        linked = (
            self._backend.isEnabled()
            and current in {"visca_usb", "visca_ip", "visca_direct", "onvif", "ndi"}
            and mode in ("auto", current)
        )
        if self._hybrid.isChecked() and not linked and self._zoom_limit.currentData() == 1:
            self._mode_hint.setText(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Motor disconnected and 1× zoom selected. Increase digital zoom or connect a motor to follow.",
                )
            )
        elif self._hybrid.isChecked() and not linked:
            self._mode_hint.setText(
                QCoreApplication.translate(
                    "PropertiesPanel", "Motor disconnected. Only the crop can follow."
                )
            )
        elif self._ptz_only.isChecked() and not linked:
            self._mode_hint.setText(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Connect a motor under PTZ connection to move the camera. The guide is a preview.",
                )
            )
        else:
            selected = self._follow_mode.checkedButton()
            self._mode_hint.setText(selected.toolTip() if selected else "")
        self._lens_hint.setVisible(not linked)
        self._auto_zoom.setEnabled(linked or self._auto_zoom.isChecked())
        self._manual.setVisible(linked)
        self._motor_pad.setVisible(linked)
        self._motor_presets.setVisible(linked)
        udp = self._visca_transport.currentData() == "udp"
        source = self._cfg.get("source", {}).get("type", "")
        limits = self._cfg.get("ptz", {}).get("soft_limits")
        self._network_hint.setVisible(mode != "visca_usb" and (mode != "auto" or source != "usb"))
        self._motor_advice.setText(
            "Direct cannot enforce travel limits. Choose VISCA IP · Traditional with position feedback."
            if mode == "visca_direct" and limits is not None
            else motor_advice(mode, source, udp)
        )
        self._backend.model().item(self._backend.findData("visca_direct")).setEnabled(
            limits is None
        )
        if linked and getattr(tel.ptz, "limits_waiting", False):
            message = "Auto movement paused. Travel limits need a camera that reports position."
        elif linked and getattr(tel.ptz, "network_transport", "") == "udp":
            message = f"{transport_label(mode, tel, 'udp')} · camera response unverified"
        elif linked:
            message = f"Connected · {transport_label(mode, tel)}"
        else:
            message = "No active control" if tel else "Waiting for video"
        self._motor_state.setText(message)

    def _refresh_browser(self, *_):
        on = self._browser_out.isChecked()
        self._copy_link.setVisible(on)
        self._browser_status.setVisible(on)
        self._copy_link.setEnabled(False)
        self._browser_status.setText(
            QCoreApplication.translate("PropertiesPanel", "Start the camera to get a local link.")
        )

    def _copy_browser_link(self):
        from PySide6.QtWidgets import QApplication

        from autoptz.engine.pipeline.obs_browser import browser_url

        rec = self._client.cameraModel.get_record(self._camera_id)
        port = getattr(getattr(rec, "telemetry", None), "browser_port", 0)
        key = self._cfg.get("ptz", {}).get("browser_key")
        if port and key and self._browser_out.isChecked():
            QApplication.clipboard().setText(browser_url(key, port))
            self._copy_link.setText(QCoreApplication.translate("PropertiesPanel", "Link copied"))
            QTimer.singleShot(
                1800,
                self,
                lambda: self._copy_link.setText(
                    QCoreApplication.translate("PropertiesPanel", "Copy local link")
                ),
            )

    def _auto_rate(self) -> None:
        self._quality.setCurrentText("auto")
        self._detect_interval.setValue(1)
        self._push_timer.stop()
        self._push()
        self._update_effective_detection()

    def _refresh_cost_chips(self) -> None:
        di = self._detect_interval.value()
        _restyle_chip(self._detect_chip, "heavy" if di <= 2 else "medium" if di <= 5 else "light")
        _restyle_chip(
            self._tracker_chip, "light" if self._tracker.currentText() == "bytetrack" else "medium"
        )

    def _push(self) -> None:
        self._push_timer.stop()
        if not self._camera_id or not self._cfg:
            return
        cfg = dict(_safe(lambda: self._client.getCameraConfig(self._camera_id), None) or self._cfg)
        cfg.setdefault("source", {})
        cfg["source"] = dict(cfg["source"])
        cfg.setdefault("tracking", {})
        cfg["tracking"] = dict(cfg["tracking"])
        cfg.setdefault("ptz", {})
        cfg["ptz"] = dict(cfg["ptz"])
        cfg["name"] = self._name.text().strip() or cfg.get("name", "Camera")
        cfg["source"]["substream"] = (
            self._substream.isChecked() if _source_supports_substream(cfg["source"]) else False
        )
        cfg["source"]["fps"] = float(self._fps.value())
        cfg["tracking"]["quality_floor"] = self._quality.currentText()
        cfg["tracking"]["detect_interval"] = self._detect_interval.value()
        cfg["tracking"]["tracking_mode"] = self._tracking_mode.currentData() or "stable"
        cfg["tracking"]["tracker"] = self._tracker.currentText()
        cfg["tracking"]["distant_people"] = self._distant_people.isChecked()
        # The single Framing control drives both aim and zoom. The worker reads
        # ``tracking.framing`` for aim; the PTZ controller reads ``ptz.zoom_framing``
        # for zoom, so mirror the value there too (zoom_framing also offers a "wide"
        # option that the controller can use).
        framing = self._framing.currentData() or "upper_body"
        cfg["tracking"]["framing"] = framing
        cfg["tracking"]["aim_body_mode"] = (
            "torso" if self._ignore_arms.isChecked() else "full_silhouette"
        )
        cfg["tracking"]["group_framing"] = self._group_framing.isChecked()
        hybrid = self._hybrid.isChecked()
        motor = self._backend.currentData() or "auto"
        pz = cfg["ptz"]
        if hybrid or motor != "auto" or self._center_stage.isChecked():
            pz["discover_framing"] = False
        pz["motor_backend"] = motor
        pz["backend"] = "digital" if self._center_stage.isChecked() else motor
        pz["hybrid_framing"] = hybrid
        pz["digital_auto_zoom"] = self._digital_zoom.isChecked()
        pz["framing_guide"] = self._guide.isChecked()
        pz["show_movement_zones"] = self._movement_zones.isChecked()
        pz["head_framing"] = self._portrait.isChecked()
        if round(100 * pz.get("headroom", 0.11)) != self._headroom.value():
            pz["headroom"] = self._headroom.value() / 100
        self._zone_draft[self._zone_mode] = (
            self._guide_w.value(),
            self._guide_h.value(),
            self._zone.isChecked(),
        )
        for is_motor, (width, height, enabled) in self._zone_draft.items():
            zone = "safe_zone_" if is_motor else "crop_zone_"
            pz[zone + "enabled"] = enabled
            for key, value in ((zone + "w", width), (zone + "h", height)):
                if round(pz.get(key, 0) * 100) != value:
                    pz[key] = value / 100
        if round(100 * pz.get("shot_x", 0.5)) != self._shot_x.value():
            pz["shot_x"] = self._shot_x.value() / 100
        if round(100 * pz.get("shot_height", 0)) != self._shot_height.value():
            pz["shot_height"] = self._shot_height.value() / 100
        pz["native_camera_out"] = self._native_out.isChecked()
        if sys.platform == "win32":
            device = self._unity.currentText().strip()
            if self._native_out.isChecked() and device.casefold() in self._used_unity_devices():
                device = ""
                self._unity.setEditText("")
            pz["unity_device"] = device
        pz["browser_out"] = self._browser_out.isChecked()
        if pz["browser_out"] and not pz.get("browser_key"):
            import secrets

            pz["browser_key"] = secrets.token_hex(16)
        if motor in self._protocols:
            self._protocols[motor] = self._visca_transport.currentData() or "tcp"
        pz["visca_transport"] = self._protocols["visca_ip"]
        pz["direct_transport"] = self._protocols["visca_direct"]
        cfg["ptz"]["address"] = self._ptz_address.text().strip() or None
        try:
            cfg["ptz"]["baud"] = int(str(self._ptz_baud.currentText()).strip())
        except (TypeError, ValueError):
            cfg["ptz"]["baud"] = 9600
        cfg["ptz"]["auto_zoom"] = self._auto_zoom.isChecked()
        cfg["ptz"]["vcam_out"] = self._vcam_out.isChecked()
        cfg["ptz"]["ndi_out"] = self._ndi_out.isChecked()
        cfg["ptz"]["ndi_output_name"] = self._ndi_name.text().strip()
        cfg["ptz"]["digital_max_zoom"] = float(self._zoom_limit.currentData() or 0)
        cfg["ptz"]["zoom_framing"] = framing
        # Advanced PTZ internals are no longer normal-user controls. Preserve any
        # saved legacy values from ``_cfg``; do not rewrite speed/gain/dead-zone
        # fields during ordinary PropertiesPanel saves.
        self._cfg = cfg
        self._refresh_route()
        try:
            self._client.updateCameraConfig(self._camera_id, json.dumps(cfg))
        except Exception:  # noqa: BLE001
            log.debug("updateCameraConfig failed", exc_info=True)

    # ── tracking target + fps (dedicated client calls, not the cfg push) ─────────

    def _set_fps_value_label(self, value: int) -> None:
        """Show the requested fps, flagging when it's pinned at the hardware cap.

        Dragging past the source's detected ceiling has no effect (the request is
        clamped), which reads as "the slider does nothing" — so say "(max)" rather
        than silently ignore it.
        """
        at_max = self._has_trusted_fps_cap() and value >= self._fps.maximum()
        self._fps_value.setText(f"{value} fps" + ("  (max)" if at_max else ""))

    def _on_fps_changed(self, value: int) -> None:
        self._set_fps_value_label(value)
        if self._loading or not self._camera_id:
            return
        # Apply live for immediate effect (the worker re-paces ingest at once)…
        try:
            self._client.setTargetFps(self._camera_id, float(value))
        except Exception:  # noqa: BLE001
            log.debug("setTargetFps failed", exc_info=True)

    def _on_telemetry(self, camera_id: str = "") -> None:
        if camera_id and camera_id != self._camera_id:
            return
        now = time.monotonic()
        if camera_id and now - getattr(self, "_last_refresh", 0.0) < 0.2:
            return
        self._last_refresh = now
        self._update_measured_fps()
        self._update_effective_detection()
        self._sync_track_state()
        self._update_tracking_state_row()

    def _update_tracking_state_row(self) -> None:
        """Keep one stable status line under the target settings. Explain scan changes below."""
        if not self._camera_id:
            return
        rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)
        self._live_zoom.setText(crop_zoom(getattr(rec, "telemetry", None)))
        status = _safe(lambda: rec.tracking_status_as_dict(), {}) if rec is not None else {}
        state = str(status.get("state", "") or "")
        features = _safe(lambda: self._client.features(), {}) or {}
        needed = next(
            (
                label
                for key, label in (("detection", "Find people"), ("tracking", "Follow a person"))
                if not features.get(key, True)
            ),
            None,
        )
        # A stop action must remain usable even when a service is disabled.
        self._track_btn.setEnabled(not needed or self._track_btn.isChecked())
        if needed:
            self._set_caption(self._track_state, f"Turn on {needed} in Services.")
        elif state and state != "idle":
            headline = str(status.get("headline", "") or "") or state.capitalize()
            self._set_caption(
                self._track_state,
                f"{state.capitalize()} · {headline}" if headline.lower() != state else headline,
            )
        else:
            self._set_caption(self._track_state, "Click a person in the preview to follow them.")

        qs = _safe(lambda: rec.quality_state_as_dict(), {}) if rec is not None else {}
        configured = int(qs.get("configured_interval", 1) or 1)
        effective = int(qs.get("detect_interval", configured) or configured)
        self._track_reason.setVisible(configured > 0 and effective > configured)
        if configured > 0 and effective > configured:
            reason = str(qs.get("reason", "") or "") or cadence(effective)
            self._set_caption(self._track_reason, reason)
        else:
            self._set_caption(self._track_reason, "")

    @staticmethod
    def _set_caption(label: QLabel, text: str) -> None:
        """Update an always-visible one-line caption without moving the layout.

        Empty text becomes a single space (keeps the line's height reserved);
        long text is elided to the label's current width with the full string on
        the tooltip (from which :meth:`resizeEvent` re-elides after a panel
        resize, so the ellipsis tracks the real width). The label is never
        shown/hidden, so surrounding widgets never shift when the state flips.
        """
        full = (text or "").strip()
        if not full:
            label.setText(" ")
            label.setToolTip("")
            return
        fm = label.fontMetrics()
        width = max(60, label.width() - 4)
        label.setText(fm.elidedText(full, Qt.TextElideMode.ElideRight, width))
        label.setToolTip(full)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        # Re-elide the one-line captions to the new width (their full text lives
        # on the tooltip) so a narrower panel shows "…" instead of a hard cut.
        # DEFERRED one event-loop turn: during resizeEvent the labels still
        # report their OLD width, so an immediate elide targets a stale size
        # (the bug that left a full-length Address hard-clipped in a narrow
        # label). Same deferral after a camera load, when widths settle late.
        QTimer.singleShot(0, self._reelide_captions)

    def _reelide_captions(self) -> None:
        for label in (
            getattr(self, "_track_state", None),
            getattr(self, "_track_reason", None),
            getattr(self, "_address", None),
        ):
            if label is not None and label.toolTip():
                self._set_caption(label, label.toolTip())

    def _update_effective_detection(self, *_: object) -> None:
        """Echo what the engine is *actually* doing next to the configured values.

        When the user picks ``auto`` quality or the engine relaxes the detector
        cadence under load, show the resolved value (and the reason, on hover) so
        the auto-scaling stays transparent instead of looking like the control
        does nothing."""
        if not self._camera_id:
            return
        rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)
        tel = getattr(rec, "telemetry", None) if rec is not None else None
        qs = getattr(tel, "quality_state", None) if tel is not None else None

        live = tel if getattr(self._client, "engineRunning", False) else None
        self._refresh_connection(live)
        self._refresh_pose_hint(live)
        self._refresh_route(live)
        if self._browser_out.isChecked():
            port = getattr(live, "browser_port", 0)
            pz = self._cfg.get("ptz", {})
            self._copy_link.setEnabled(bool(port and pz.get("browser_key")))
            self._browser_status.setText(
                f"Browser or OBS · {pz.get('digital_output_w', 1280)} × {pz.get('digital_output_h', 720)} · {getattr(live, 'browser_viewers', 0)} viewing"
                if port
                else "Waiting for camera. Start video to get a link."
            )
        configured = self._backend.currentData() if self._backend.isEnabled() else "digital"
        self._control_status.setText(
            ("Crop + " if self._hybrid.isChecked() else "")
            + transport_label(configured, live, self._visca_transport.currentData())
        )
        state = getattr(live, "virtual_camera_state", "off")
        if state == "active":
            self._output_status.setText(
                f"{getattr(live, 'virtual_camera_fps', 0):.1f} fps sent to driver"
            )
        elif state == "unavailable":
            driver = "v4l2loopback" if sys.platform.startswith("linux") else "the OBS driver"
            self._output_status.setText(f"Check {driver} and pyvirtualcam")
        self._output_status.setVisible(state != "off")
        # Quality floor: when "auto", surface the level it's resolving to + why.
        active = str(getattr(qs, "active", "") or "") if qs is not None else ""
        reason = str(getattr(qs, "reason", "") or "") if qs is not None else ""
        if self._quality.currentText() == "auto" and active and active != "auto":
            self._quality_effective.setText(cadence(getattr(qs, "detect_interval", 1)))
            self._quality_effective.setToolTip(reason)
            self._quality_effective.setVisible(True)
        else:
            self._quality_effective.clear()
            self._quality_effective.setVisible(False)

        # Detect-every: surface the effective cadence when the engine overrides it.
        base = self._detect_interval.value()
        eff = int(getattr(qs, "detect_interval", base) or base) if qs is not None else base
        if eff and eff != base:
            self._detect_effective.setText(f"Scanning every {eff} frames")
            self._detect_effective.setToolTip(reason)
            self._detect_effective.setVisible(True)
        else:
            self._detect_effective.clear()
            self._detect_effective.setVisible(False)

    def _sync_track_state(self) -> None:
        """Reflect the camera's *live* tracking on/off in the toggle button.

        Tracking can be flipped from the tile overlay or Stop-All-Tracking, so we
        re-read the authoritative record and update the button without re-emitting
        ``enableTracking`` (which would echo the command back to the engine).
        """
        if not self._camera_id or self._loading:
            return
        enabled = _safe(
            lambda: bool(self._client.cameraModel.get_record(self._camera_id).tracking_enabled),
            None,
        )
        if enabled is None or enabled == self._track_btn.isChecked():
            return
        self._track_btn.blockSignals(True)
        self._track_btn.setChecked(enabled)
        self._apply_track_label(enabled)
        self._track_btn.blockSignals(False)

    def _update_measured_fps(self) -> None:
        if not self._camera_id:
            return
        m = _safe(
            lambda: float(self._client.cameraModel.get_record(self._camera_id).fps),
            0.0,
        )
        if m <= 0:
            self._fps_measured.setText(QCoreApplication.translate("PropertiesPanel", "measured: —"))
            return
        requested = float(self._fps.value())
        text = QCoreApplication.translate("PropertiesPanel", "measured: {fps:.1f} fps").format(
            fps=m
        )
        # When the camera can't reach the requested rate, say so plainly instead
        # of leaving the operator to wonder why "30" runs at 15.
        if requested >= 1.0 and m < requested * 0.8 and (requested - m) >= 3.0:
            text += (
                f" — below target (camera limit {self._fps_cap():.0f} fps)"
                if self._has_trusted_fps_cap()
                else f" — source isn't reaching {requested:.0f} fps"
            )
        self._fps_measured.setText(text)
        # The hardware cap can arrive after load (it rides telemetry); raise the
        # slider's ceiling to the real maximum once it's known.
        cap = self._fps_cap()
        if cap != self._fps.maximum():
            cur = self._fps.value()
            new_value = min(cur, cap)
            self._fps.blockSignals(True)
            self._fps.setRange(1, cap)
            self._fps.setValue(new_value)
            self._fps.blockSignals(False)
            self._set_fps_value_label(self._fps.value())
            if new_value != cur and not self._loading and self._camera_id:
                self._on_fps_changed(new_value)

    def _on_external_target_changed(self, camera_id: str) -> None:
        """Sync the 'Track person' dropdown when the target changes elsewhere."""
        if not self._camera_id or camera_id != self._camera_id:
            return
        cfg = _safe(lambda: self._client.getCameraConfig(camera_id), None)
        if cfg and isinstance(self._cfg, dict):
            self._cfg["target"] = cfg.get("target", self._cfg.get("target", {}))
        self._reload_targets()

    def _reload_targets(self) -> None:
        """Repopulate the person dropdown from registered identities."""
        people = _safe(lambda: self._client.registeredIdentities(), []) or []
        cur = (self._cfg.get("target") or {}).get("identity_id") if self._cfg else None
        self._target_combo.blockSignals(True)
        try:
            self._target_combo.clear()
            self._target_combo.addItem(
                QCoreApplication.translate("PropertiesPanel", "— Anyone —"), ""
            )
            for p in people:
                self._target_combo.addItem(p.get("name") or "(unnamed)", p.get("id") or "")
            idx = self._target_combo.findData(cur) if cur else 0
            self._target_combo.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self._target_combo.blockSignals(False)
        # setCurrentIndex() above ran signal-blocked, so _on_target_changed's
        # tooltip refresh never fired for this (re)population — do it explicitly.
        self._update_target_combo_tooltip()

    def _update_target_combo_tooltip(self) -> None:
        """Mirror the full identity name on the tooltip — the combo's version
        of :meth:`_set_caption`'s elide+tooltip contract for labels.

        A QComboBox has no built-in elide-on-paint for its closed-box text and
        no tooltip that tracks the current selection. Combined with
        ``_constrain_field_widths`` (every combo in this panel gets an
        ``Ignored`` horizontal policy + a 48px floor so the form never widens a
        narrow dock), a long registered name can render hard-clipped with no
        way to recover the full value. Mirror the CURRENT selection's full,
        untruncated name on the tooltip so it is always one hover away; fall
        back to the descriptive help text for "— Anyone —" (nothing to show).
        """
        ident = self._target_combo.currentData() or ""
        name = self._target_combo.currentText().strip()
        self._target_combo.setToolTip(name if ident and name else _tr(_TARGET_COMBO_HELP))

    def _on_track_toggled(self, on: bool) -> None:
        self._apply_track_label(on)
        self._update_tracking_state_row()
        if self._loading or not self._camera_id:
            return
        try:
            self._client.enableTracking(self._camera_id, bool(on))
        except Exception:  # noqa: BLE001
            log.debug("enableTracking failed", exc_info=True)

    def _apply_track_label(self, on: bool) -> None:
        """Make the on-state unmistakable: a red ■ Stop Tracking button."""
        self._track_btn.setText("Stop tracking" if on else "Start tracking")
        self._restyle_track_btn(on)

    def _restyle_track_btn(self, on: bool) -> None:
        """Accent (off) / red (on) full-width toggle.  Re-runs on theme change.

        Padding + the button's min-height guarantee the descender in "Stop"
        clears the bottom edge (the reported clipping bug).
        """
        color = T.ERROR if on else T.ACCENT.name()
        self._track_btn.setStyleSheet(
            f"QPushButton#trackToggleBtn {{ background: {color}; color: #ffffff;"
            f" border: none; border-radius: {T.RADIUS}px; font-weight: 700;"
            f" padding: 7px 14px; font-size: {T.fs(13)}px; }}"
            f"QPushButton#trackToggleBtn:hover {{ background: {QColor(color).lighter(112).name()}; }}"
        )

    def _on_target_changed(self, _index: int) -> None:
        self._update_target_combo_tooltip()
        if self._loading or not self._camera_id:
            return
        ident = self._target_combo.currentData() or ""
        try:
            self._client.setTargetIdentity(self._camera_id, ident)
        except Exception:  # noqa: BLE001
            log.debug("setTargetIdentity failed", exc_info=True)

    # ── actions ────────────────────────────────────────────────────────────────

    def _nudge(self, pan: float, tilt: float, zoom: float) -> None:
        if not self._camera_id:
            return
        try:
            self._client.ptzNudge(self._camera_id, pan * _NUDGE, tilt * _NUDGE, zoom * _NUDGE)
        except Exception:  # noqa: BLE001
            log.debug("ptzNudge failed", exc_info=True)

    def _ptz_home(self) -> None:
        if not self._camera_id:
            return
        try:
            self._client.ptzHome(self._camera_id)
        except Exception:  # noqa: BLE001
            log.debug("ptzHome failed", exc_info=True)

    def _ptz_menu(self) -> None:
        if not self._camera_id:
            return
        try:
            self._client.ptzMenu(self._camera_id)
        except Exception:  # noqa: BLE001
            log.debug("ptzMenu failed", exc_info=True)

    def _remove(self) -> None:
        if not self._camera_id:
            return
        name = self._name.text() or self._camera_id
        if (
            QMessageBox.question(
                self,
                QCoreApplication.translate("PropertiesPanel", "Remove Camera"),
                QCoreApplication.translate("PropertiesPanel", "Remove “{name}”?").format(name=name),
            )
            == QMessageBox.StandardButton.Yes
        ):
            self._client.removeCamera(self._camera_id)


# ── helpers ─────────────────────────────────────────────────────────────────────
