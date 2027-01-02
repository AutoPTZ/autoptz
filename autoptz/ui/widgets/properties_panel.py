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
from typing import Any

from PySide6.QtCore import (
    QT_TRANSLATE_NOOP,
    QBuffer,
    QByteArray,
    QCoreApplication,
    QIODevice,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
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
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from autoptz.ui import theme as T
from autoptz.ui.widgets.common import (
    CollapsibleGroup,
    CostChip,
    DangerButton,
    HelpBadge,
    data_uri_to_pixmap,
    on_theme_changed,
    scroll_content_min_width,
)
from autoptz.ui.widgets.joystick import JoystickPad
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
from autoptz.ui.widgets.tile_helpers import quality_multiplier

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
        self._col.addStretch(1)
        self._constrain_field_widths(body)
        self._scroll.setWidget(body)
        self._scroll.setVisible(False)

        # Debounced write-back.
        self._push_timer = QTimer(self)
        self._push_timer.setSingleShot(True)
        self._push_timer.setInterval(400)
        self._push_timer.timeout.connect(self._push)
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
        _connect(self._client, "telemetryUpdated", lambda *_: self._on_telemetry())
        # Re-grey Mode▸Stable live when the global ReID feature is toggled.
        _connect(self._client, "featuresChanged", self._refresh_reid_gating)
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
            cap.setStyleSheet(f"color: {pal.muted}; font-size: {T.fs(11)}px;")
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
        # General
        g = CollapsibleGroup(QCoreApplication.translate("PropertiesPanel", "General"))
        gf = _form()
        self._name = QLineEdit()
        self._name.editingFinished.connect(self._schedule)
        gf.addRow(QCoreApplication.translate("PropertiesPanel", "Name"), self._name)
        self._source_type = _ro_value()
        self._ro_values.append(self._source_type)
        gf.addRow(QCoreApplication.translate("PropertiesPanel", "Source"), self._source_type)
        self._address = _ro_value()
        self._ro_values.append(self._address)
        gf.addRow(QCoreApplication.translate("PropertiesPanel", "Address"), self._address)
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
        gf.addRow("", self._substream_holder)
        gf.addRow(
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
        g.add_widget(_wrap(gf))
        self._col.addWidget(g)

        # Detection
        d = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Detection"), expanded=False
        )
        df = _form()
        self._quality = QComboBox()
        self._quality.addItems(["auto", "high", "balanced", "low"])
        self._quality.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Minimum detection quality. Higher quality finds smaller/partly-hidden "
                "people but costs more; “auto” adapts to load.",
            )
        )
        self._quality.currentTextChanged.connect(self._schedule)
        df.addRow(
            QCoreApplication.translate("PropertiesPanel", "Quality floor"),
            _with_chip(
                self._quality,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Minimum detection quality. Higher levels find smaller or partly "
                        "hidden people but cost more CPU; “auto” adapts the floor to the "
                        "current load.",
                    )
                ),
            ),
        )
        # Live readout of what "auto" is actually resolving to right now (and why).
        self._quality_effective = QLabel("")
        self._quality_effective.setWordWrap(True)
        self._muted_captions.append(self._quality_effective)
        df.addRow("", self._quality_effective)
        self._detect_interval = QSpinBox()
        self._detect_interval.setRange(1, 30)
        self._detect_interval.valueChanged.connect(self._schedule)
        self._detect_chip = CostChip("heavy")
        self._detect_chip.setToolTip(_cost_help("detect_interval"))
        df.addRow(
            QCoreApplication.translate("PropertiesPanel", "Detect every N frames"),
            _with_chip(
                self._detect_interval,
                self._detect_chip,
                HelpBadge(_cost_help("detect_interval")),
            ),
        )
        # Live readout of the *effective* cadence when the engine auto-adjusts it.
        self._detect_effective = QLabel("")
        self._detect_effective.setWordWrap(True)
        self._muted_captions.append(self._detect_effective)
        df.addRow("", self._detect_effective)
        d.add_widget(_wrap(df))
        self._col.addWidget(d)

        # Overlays — global on-video display toggles (mirror View ▸ Overlays).
        ov = CollapsibleGroup(QCoreApplication.translate("PropertiesPanel", "Overlays"))
        ovf = _form()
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
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Show face-recognition boxes with the matched name "
                    "(needs Face recognition enabled in Services).",
                ),
            ),
            (
                "pose",
                QCoreApplication.translate("PropertiesPanel", "Pose skeleton"),
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Draw the selected person's body skeleton — shows for whoever you "
                    "click/track (needs Pose enabled in Services).",
                ),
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
            ovf.addRow("", _with_chip(cb, HelpBadge(tip)))
        ov.add_widget(_wrap(ovf))
        self._col.addWidget(ov)
        _connect(self._client, "overlaysChanged", self._refresh_overlay_boxes)

        # Tracking
        tr = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Tracking"), expanded=False
        )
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

        # Live tracking-state readout (R-6): what the engine is doing right now
        # (locked/coasting/searching/ambiguous/...) and, separately, *why* the
        # detector cadence is degraded when the quality ladder has engaged —
        # same "configured→effective(reason)" transparency as the Detection
        # section's ``_quality_effective``/``_detect_effective`` rows below.
        # Both captions are ALWAYS visible, single-line, and elided — text-only
        # updates, never show/hide — so the panel below them doesn't jump every
        # time the state or the quality ladder changes (which is frequent under
        # load). The full text lives in the tooltip. CRITICAL: a non-wrapping
        # QLabel's minimum width is its FULL text width, which would silently
        # widen the whole scroll body past the dock (clipping every row's right
        # edge) — an Ignored horizontal policy keeps them from inflating the
        # layout, so they take exactly the width the panel gives them.
        self._track_state = QLabel(" ")
        self._track_state.setWordWrap(False)
        self._track_state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._muted_captions.append(self._track_state)
        tr.add_widget(self._track_state)
        self._track_reason = QLabel(" ")
        self._track_reason.setWordWrap(False)
        self._track_reason.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._muted_captions.append(self._track_reason)
        tr.add_widget(self._track_reason)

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
                        "Lock tracking to a registered person — the camera follows them "
                        "whenever they're recognized. Choose “— Anyone —” to follow whoever "
                        "is detected. Register people in the Identities panel.",
                    )
                ),
            ),
        )
        self._tracking_mode = QComboBox()
        for value, caption in _TRACKING_MODE_CHOICES:
            self._tracking_mode.addItem(_tr(caption), value)
        self._tracking_mode.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Stable holds the selected person through crossings using appearance "
                "ReID (needs the ReID feature on in Services). Responsive follows the "
                "freshest detection with no ReID hold and less delay.",
            )
        )
        self._tracking_mode.currentIndexChanged.connect(self._schedule)
        self._tracking_mode.currentIndexChanged.connect(self._refresh_reid_gating)
        tf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Mode"),
            _with_chip(
                self._tracking_mode,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Stable is best for crowded scenes and uses ReID for person-level "
                        "recovery (toggle ReID in Services). Responsive is lower latency and "
                        "better for solo scenes, but can switch bodies more easily.",
                    )
                ),
            ),
        )
        # Caption shown when Stable is picked but the global ReID feature is off.
        self._mode_caption = QLabel("")
        self._mode_caption.setWordWrap(True)
        self._muted_captions.append(self._mode_caption)
        tf.addRow("", self._mode_caption)
        self._tracker = QComboBox()
        self._tracker.addItems(["botsort", "deepocsort", "bytetrack"])
        self._tracker.setToolTip(_cost_help("tracker"))
        self._tracker.currentTextChanged.connect(self._schedule)
        self._tracker.currentTextChanged.connect(self._refresh_tracker_tip)
        self._tracker_chip = CostChip("medium")
        self._tracker_chip.setToolTip(_cost_help("tracker"))
        tf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Tracker"),
            _with_chip(
                self._tracker,
                self._tracker_chip,
                HelpBadge(_cost_help("tracker")),
            ),
        )
        # Unified "Framing" control — one dropdown that drives BOTH where the
        # camera centers (aim) AND how tight it zooms.  Replaces the old separate
        # "Aim at" + "Zoom framing" dropdowns.
        # Builder, part 1 — the region to frame on (drives aim height + zoom).
        self._framing = QComboBox()
        for value, caption in _FRAMING_CHOICES:
            self._framing.addItem(_tr(caption), value)
        self._framing.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Where the camera centers on the person and how tightly it zooms — "
                "from a tight face shot to the full body.",
            )
        )
        self._framing.currentIndexChanged.connect(self._schedule)
        framing_help = HelpBadge(
            QCoreApplication.translate(
                "PropertiesPanel",
                "The region to build the shot around. “Face” aims high on the head and "
                "zooms in close; “Full body” aims at the torso centre and zooms out to "
                "fit the whole person. Drives BOTH the aim point and the auto-zoom "
                "tightness. Pair it with “Ignore arms” below.",
            )
        )
        tf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Frame on"),
            _with_chip(self._framing, framing_help),
        )
        # Builder, part 2 — whether arms are ignored (steady) or included (widen).
        self._ignore_arms = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "Ignore arms (steadier)")
        )
        self._ignore_arms.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "On: the aim sits on the body (pose torso) and the zoom stays steady "
                "when arms move — raising a hand won't yank or widen the shot. "
                "Off: the shot widens to include outstretched arms.",
            )
        )
        self._ignore_arms.toggled.connect(self._schedule)
        tf.addRow(
            "",
            _with_chip(
                self._ignore_arms,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Builds on “Frame on”: choose whether arms are ignored for steadier "
                        "framing, or included so reaching out widens the shot. The aim circle "
                        "always stays on the body either way.",
                    )
                ),
            ),
        )
        # ReID is no longer a per-camera checkbox: it's the global "reid" feature
        # (Services) combined with the per-camera Mode above ("Stable" uses it).
        # Face recognition likewise has no per-camera toggle — it's the global
        # "face_recognition" feature (Services), gated per the selected target.
        tr.add_widget(_wrap(tf))
        self._col.addWidget(tr)

        # PTZ
        pz = CollapsibleGroup("PTZ", expanded=False)
        pf = _form()

        # Center Stage: the user-facing toggle for software auto-framing. When on,
        # this camera uses the digital backend (crop-follow) instead of hardware PTZ;
        # the raw transport selector (moved to Advanced below) is then overridden.
        self._center_stage = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "Center Stage — auto-frame (no PTZ)")
        )
        self._center_stage.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Software auto-framing: digitally pans and zooms a crop to follow the "
                "selected target, for cameras without motorised PTZ. Select a person to "
                "follow; enable Virtual camera output to publish the framed crop.",
            )
        )
        self._center_stage.toggled.connect(self._on_center_stage_toggled)
        pf.addRow(
            "",
            _with_chip(
                self._center_stage,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Center Stage digitally frames the subject (crop + zoom) on cameras "
                        "with no motorised PTZ. It follows the target you select. Enable "
                        "Virtual camera output to send the framed crop to apps like Zoom or "
                        "OBS (needs a system virtual-camera driver installed).",
                    )
                ),
            ),
        )
        self._group_framing = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "Frame the group when no one is locked")
        )
        self._group_framing.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "With several people in view and no one locked, frame everyone together "
                "instead of one person. A person you explicitly lock always wins.",
            )
        )
        self._group_framing.toggled.connect(self._schedule)
        pf.addRow(
            "",
            _with_chip(
                self._group_framing,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "When several people are present and you have not locked a target, "
                        "widen the shot to frame the whole group rather than picking one "
                        "subject. Locking a person always overrides this.",
                    )
                ),
            ),
        )
        self._auto_zoom = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "Auto-zoom to frame the subject")
        )
        self._auto_zoom.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Let the controller zoom in/out to keep the chosen Framing "
                "(set in the Tracking section).",
            )
        )
        self._auto_zoom.toggled.connect(self._schedule)
        self._auto_zoom.setVisible(False)
        self._ndi_out = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "NDI output (other computers)")
        )
        self._ndi_out.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Publish the framed feed as an NDI source on your network, so any "
                "computer running an NDI receiver (OBS, vMix, a monitor) can pick it up.",
            )
        )
        self._ndi_out.toggled.connect(self._schedule)
        pf.addRow(
            "",
            _with_chip(
                self._ndi_out,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "NDI sends the feed over the network — recommended for using it on "
                        "OTHER computers. Any NDI receiver on the LAN sees "
                        '"<this computer> (AutoPTZ <camera name>)". Free NDI Tools can also '
                        "turn it into a webcam on the receiving machine.",
                    )
                ),
            ),
        )
        self._vcam_out = QCheckBox(
            QCoreApplication.translate("PropertiesPanel", "Virtual camera (this computer)")
        )
        self._vcam_out.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Publish the framed feed as a virtual camera device on THIS computer "
                "(Zoom / Teams / OBS). Needs a system virtual-camera driver installed.",
            )
        )
        self._vcam_out.toggled.connect(self._schedule)
        pf.addRow(
            "",
            _with_chip(
                self._vcam_out,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "A virtual camera appears in apps on THIS computer only, and needs a "
                        "system virtual-camera driver. To reach other computers, use NDI "
                        "output above.",
                    )
                ),
            ),
        )
        pz.add_widget(_wrap(pf))

        # Advanced — the raw transport selector + address, tucked away. Most users
        # use Center Stage (software) or leave the backend on auto-probe, so the
        # protocol picker lives here rather than front-and-centre.
        adv_ptz = CollapsibleGroup(
            QCoreApplication.translate("PropertiesPanel", "Advanced"), expanded=False
        )
        apf = _form()
        self._backend = QComboBox()
        self._backend.addItems(["auto", "ndi", "visca_ip", "visca_usb", "onvif"])
        self._backend.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "How PTZ move commands reach a motorised camera. “auto” probes "
                "NDI → ONVIF → VISCA-IP; pick a specific protocol if you know your camera. "
                "Overridden while Center Stage is on.",
            )
        )
        self._backend.currentTextChanged.connect(self._schedule)
        apf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Backend"),
            _with_chip(
                self._backend,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "How PTZ move commands reach a motorised camera. “auto” probes "
                        "NDI → ONVIF → VISCA-IP; pick a specific protocol if you already know "
                        "what your camera speaks. Ignored while Center Stage is enabled.",
                    )
                ),
            ),
        )
        self._ptz_address = QLineEdit()
        self._ptz_address.editingFinished.connect(self._schedule)
        self._ptz_address.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Host:port (IP backends) or serial port (VISCA-USB). Leave blank for auto.",
            )
        )
        apf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Address"),
            _with_chip(
                self._ptz_address,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Where to send PTZ commands: host:port for IP backends (NDI / ONVIF / "
                        "VISCA-IP) or the serial port for VISCA-USB. Leave blank to let the "
                        "backend auto-discover.",
                    )
                ),
            ),
        )
        self._visca_transport = QComboBox()
        self._visca_transport.addItems(["tcp", "udp"])
        self._visca_transport.setToolTip(
            "Network transport for VISCA-IP. Vaddio and some other cameras require UDP."
        )
        self._visca_transport.currentTextChanged.connect(self._schedule)
        apf.addRow(
            "VISCA transport",
            _with_chip(
                self._visca_transport,
                HelpBadge(
                    "Choose UDP when the camera manual specifies VISCA over UDP; otherwise "
                    "leave the backwards-compatible TCP default."
                ),
            ),
        )
        self._ptz_baud = QComboBox()
        self._ptz_baud.setEditable(True)
        self._ptz_baud.addItems(["9600", "38400", "115200"])
        self._ptz_baud.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "VISCA-USB serial baud. 9600 suits most Sony cameras; many newer USB "
                "PTZ cameras use 115200. Ignored by non-USB backends.",
            )
        )
        self._ptz_baud.currentTextChanged.connect(self._schedule)
        apf.addRow(
            QCoreApplication.translate("PropertiesPanel", "Baud (USB)"),
            _with_chip(
                self._ptz_baud,
                HelpBadge(
                    QCoreApplication.translate(
                        "PropertiesPanel",
                        "Serial speed for a VISCA-USB camera. If a USB camera doesn't move, "
                        "try 115200 — a camera set to the wrong baud silently ignores every "
                        "command. On the 'auto' backend this is detected for you.",
                    )
                ),
            ),
        )
        adv_ptz.add_widget(_wrap(apf))
        pz.add_widget(adv_ptz)

        pz.add_widget(self._build_ptz_controls())
        pz.add_widget(self._build_presets())
        self._col.addWidget(pz)

        # Remove — the shared destructive button (theme-tracked, no inline color).
        self._remove_btn = DangerButton(
            QCoreApplication.translate("PropertiesPanel", "Remove Camera")
        )
        self._remove_btn.clicked.connect(self._remove)
        self._col.addWidget(self._remove_btn)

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
                    "Drive the camera by hand: drag the joystick or hold a D-pad arrow "
                    "(including the diagonals) to pan/tilt, hold ＋/－ to zoom — release to "
                    "stop. ⌂ recalls Home, ☰ opens the camera's menu. The same controls "
                    "are on each camera tile (hover the top-right corner). Tracking pauses "
                    "while you nudge.",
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
            # Re-pull just the preset state (cheap; avoids clobbering edits in flight).
            self._cfg = (
                _safe(lambda: self._client.getCameraConfig(self._camera_id), self._cfg) or self._cfg
            )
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
        self._fps = QSlider(Qt.Orientation.Horizontal)
        self._fps.setRange(1, 60)
        self._fps.setTracking(False)
        self._fps.setToolTip(
            QCoreApplication.translate(
                "PropertiesPanel",
                "Frames per second to request from the camera. Higher is smoother for "
                "tracking but uses more CPU/GPU; the cap reflects the source's "
                "detected hardware maximum. Changes apply live.",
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

    def set_camera(self, camera_id: str) -> None:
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
            self._source_type.setText(src.get("type", "—"))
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
            # Framing: read ``tracking.framing``; fall back to a legacy ``aim_region``
            # key from older configs so the selection migrates instead of resetting.
            _set_combo_data(
                self._framing,
                tr.get("framing") or tr.get("aim_region") or "upper_body",
            )
            self._ignore_arms.setChecked((tr.get("aim_body_mode") or "torso") == "torso")
            self._group_framing.setChecked(bool(tr.get("group_framing", False)))
            backend = pz.get("backend", "auto")
            is_center_stage = backend == "digital"
            self._center_stage.setChecked(is_center_stage)
            _set_combo(self._backend, "auto" if is_center_stage else backend)
            self._backend.setEnabled(not is_center_stage)
            self._ptz_address.setText(pz.get("address") or "")
            _set_combo(self._visca_transport, pz.get("visca_transport", "tcp"))
            self._ptz_baud.setCurrentText(str(pz.get("baud", 9600)))
            self._auto_zoom.setChecked(bool(pz.get("auto_zoom", False)))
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

    def _refresh_reid_gating(self) -> None:
        """Grey Mode▸Stable when the global ReID feature is off, and caption why.

        Stable mode depends on the ReID feature (Services). When it's off, Stable
        can't hold via ReID, so we disable the option and note that a still-stored
        Stable selection behaves like Responsive until ReID is turned back on."""
        reid_on = bool((_safe(lambda: self._client.features(), {}) or {}).get("reid", True))
        idx = self._tracking_mode.findData("stable")
        model = self._tracking_mode.model()
        item = model.item(idx) if (idx >= 0 and hasattr(model, "item")) else None
        if item is not None:
            item.setEnabled(reid_on)
            item.setToolTip(
                ""
                if reid_on
                else QCoreApplication.translate(
                    "PropertiesPanel", "Enable ReID in Services to use Stable"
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
        if not reid_on and cur == "stable":
            self._mode_caption.setText(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "Stable needs the ReID feature (off in Services) — acting as "
                    "Responsive until it's turned on.",
                )
            )
            self._mode_caption.setVisible(True)
        else:
            self._mode_caption.clear()
            self._mode_caption.setVisible(False)

    def _schedule(self) -> None:
        if self._loading or not self._camera_id:
            return
        self._refresh_cost_chips()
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

    def _on_center_stage_toggled(self, on: bool) -> None:
        """Center Stage overrides the transport — grey the Advanced backend picker."""
        self._backend.setEnabled(not on)
        self._schedule()

    def _refresh_cost_chips(self) -> None:
        di = self._detect_interval.value()
        _restyle_chip(self._detect_chip, "heavy" if di <= 2 else "medium" if di <= 5 else "light")
        _restyle_chip(
            self._tracker_chip, "light" if self._tracker.currentText() == "bytetrack" else "medium"
        )

    def _push(self) -> None:
        if not self._camera_id or not self._cfg:
            return
        cfg = dict(self._cfg)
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
        cfg["ptz"]["backend"] = (
            "digital" if self._center_stage.isChecked() else self._backend.currentText()
        )
        cfg["ptz"]["address"] = self._ptz_address.text().strip() or None
        cfg["ptz"]["visca_transport"] = self._visca_transport.currentText()
        try:
            cfg["ptz"]["baud"] = int(str(self._ptz_baud.currentText()).strip())
        except (TypeError, ValueError):
            cfg["ptz"]["baud"] = 9600
        cfg["ptz"]["auto_zoom"] = self._auto_zoom.isChecked()
        cfg["ptz"]["vcam_out"] = self._vcam_out.isChecked()
        cfg["ptz"]["ndi_out"] = self._ndi_out.isChecked()
        cfg["ptz"]["zoom_framing"] = framing
        # Advanced PTZ internals are no longer normal-user controls. Preserve any
        # saved legacy values from ``_cfg``; do not rewrite speed/gain/dead-zone
        # fields during ordinary PropertiesPanel saves.
        self._cfg = cfg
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

    def _on_telemetry(self) -> None:
        """Per-tick UI refresh driven by ``telemetryUpdated``."""
        self._update_measured_fps()
        self._update_effective_detection()
        self._update_tracking_state_row()
        self._sync_track_state()

    def _update_tracking_state_row(self) -> None:
        """Echo the live tracking state + degradation reason (R-6, text form).

        Reuses the same record/telemetry lookup as
        ``_update_effective_detection`` — no new refresh path, just two more
        rows fed by the tick that's already firing.  Hidden when there's
        nothing to say (idle / no telemetry yet), same convention as the
        Detection section's effective-value rows.
        """
        if not self._camera_id:
            return
        rec = _safe(lambda: self._client.cameraModel.get_record(self._camera_id), None)
        status = _safe(lambda: rec.tracking_status_as_dict(), {}) if rec is not None else {}
        state = str(status.get("state", "") or "")
        if state and state != "idle":
            headline = str(status.get("headline", "") or "") or state.capitalize()
            self._set_caption(
                self._track_state,
                QCoreApplication.translate("PropertiesPanel", "State: {headline} ({state})").format(
                    headline=headline, state=state
                ),
            )
        else:
            self._set_caption(self._track_state, "")

        qs = _safe(lambda: rec.quality_state_as_dict(), {}) if rec is not None else {}
        configured = int(qs.get("configured_interval", 1) or 1)
        effective = int(qs.get("detect_interval", configured) or configured)
        if configured > 0 and effective > configured:
            multiplier = quality_multiplier(effective, configured)
            reason = str(qs.get("reason", "") or "") or QCoreApplication.translate(
                "PropertiesPanel", "Auto quality ladder engaged."
            )
            self._set_caption(
                self._track_reason,
                QCoreApplication.translate(
                    "PropertiesPanel", "Degraded ×{multiplier}: {reason}"
                ).format(multiplier=multiplier, reason=reason),
            )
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

    def _update_effective_detection(self) -> None:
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

        # Quality floor: when "auto", surface the level it's resolving to + why.
        active = str(getattr(qs, "active", "") or "") if qs is not None else ""
        reason = str(getattr(qs, "reason", "") or "") if qs is not None else ""
        if self._quality.currentText() == "auto" and active and active != "auto":
            self._quality_effective.setText(
                QCoreApplication.translate("PropertiesPanel", "auto → currently {active}").format(
                    active=active
                )
            )
            self._quality_effective.setToolTip(reason)
            self._quality_effective.setVisible(True)
        else:
            self._quality_effective.clear()
            self._quality_effective.setVisible(False)

        # Detect-every: surface the effective cadence when the engine overrides it.
        base = self._detect_interval.value()
        eff = int(getattr(qs, "detect_interval", base) or base) if qs is not None else base
        if eff and eff != base:
            self._detect_effective.setText(
                QCoreApplication.translate(
                    "PropertiesPanel",
                    "effective: every {count} frames (auto-adjusted under load)",
                ).format(count=eff)
                if eff != 1
                else QCoreApplication.translate(
                    "PropertiesPanel",
                    "effective: every frame (auto-adjusted under load)",
                )
            )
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
            if self._has_trusted_fps_cap():
                text += QCoreApplication.translate(
                    "PropertiesPanel",
                    " — source tops out near {fps:.0f}; lower the rate or this is the hardware ceiling",
                ).format(fps=m)
            else:
                text += QCoreApplication.translate(
                    "PropertiesPanel", " — source isn't reaching {fps:.0f} fps"
                ).format(fps=requested)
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
        if self._loading or not self._camera_id:
            return
        try:
            self._client.enableTracking(self._camera_id, bool(on))
        except Exception:  # noqa: BLE001
            log.debug("enableTracking failed", exc_info=True)

    def _apply_track_label(self, on: bool) -> None:
        """Make the on-state unmistakable: a red ■ Stop Tracking button."""
        self._track_btn.setText(
            QCoreApplication.translate("PropertiesPanel", "■  Stop Tracking")
            if on
            else QCoreApplication.translate("PropertiesPanel", "Track")
        )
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
