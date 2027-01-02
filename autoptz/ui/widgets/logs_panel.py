"""LogsPanel — filterable log console.

A ``QTableView`` (Time / Level / Logger / Message) over the shared
``LogListModel`` through a filtering proxy that separates logs by **Source**
category (logger-name prefixes — Cameras / Detection / Identity / PTZ / Engine),
a minimum **level**, and free **text**.  Capture level (INFO/DEBUG), Copy,
Export, Clear, and auto-scroll round it out.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from PySide6.QtCore import QT_TRANSLATE_NOOP, QAbstractTableModel, QCoreApplication, QModelIndex, Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from autoptz.ui import theme as T
from autoptz.ui.log_bridge import LogListModel
from autoptz.ui.widgets.common import on_theme_changed

log = logging.getLogger(__name__)

_LEVEL_RANK = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}

# Friendly source categories → logger-name prefixes.
_SOURCES: list[tuple[str, tuple[str, ...]]] = [
    (QT_TRANSLATE_NOOP("LogsPanel", "All sources"), ()),
    (QT_TRANSLATE_NOOP("LogsPanel", "Cameras"), ("autoptz.engine.camera_worker",)),
    (
        QT_TRANSLATE_NOOP("LogsPanel", "Detection / Tracking"),
        ("autoptz.engine.pipeline.detect", "autoptz.engine.pipeline.track"),
    ),
    (
        QT_TRANSLATE_NOOP("LogsPanel", "Identity / Faces"),
        (
            "autoptz.engine.pipeline.identify",
            "autoptz.engine.pipeline.reid",
            "autoptz.engine.identity",
        ),
    ),
    ("PTZ", ("autoptz.engine.ptz",)),
    (
        QT_TRANSLATE_NOOP("LogsPanel", "Engine / System"),
        (
            "autoptz.engine.supervisor",
            "autoptz.engine.runtime",
            "autoptz.engine.discovery",
            "autoptz.ui",
        ),
    ),
]


class LogTableModel(QAbstractTableModel):
    """4-column (Time/Level/Logger/Message) filtered mirror of a LogListModel.

    A ``QSortFilterProxyModel`` can't add columns the source lacks, so this model
    mirrors the source rows as tuples and presents them as a real table.  It
    tracks the source's leading-eviction ring buffer (remove row 0, append tail)
    incrementally so appends don't reset scroll/selection.
    """

    _HEADERS = [
        QT_TRANSLATE_NOOP("LogsPanel", "Time"),
        QT_TRANSLATE_NOOP("LogsPanel", "Level"),
        QT_TRANSLATE_NOOP("LogsPanel", "Logger"),
        QT_TRANSLATE_NOOP("LogsPanel", "Message"),
    ]

    def __init__(self, source: LogListModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._src = source
        self._raw: list[tuple[str, str, str, str]] = []  # mirrors ALL source rows
        self._view: list[tuple[str, str, str, str]] = []  # filtered subset (same objs)
        self._prefixes: tuple[str, ...] = ()
        self._min_rank = 0
        self._text = ""
        self._seed()
        source.rowsInserted.connect(self._on_inserted)
        source.rowsRemoved.connect(self._on_removed)
        source.modelReset.connect(self._on_reset)

    # ── filters ────────────────────────────────────────────────────────────────

    def set_source_prefixes(self, prefixes: tuple[str, ...]) -> None:
        self._prefixes = prefixes
        self._rebuild_view()

    def set_min_level(self, level: str) -> None:
        self._min_rank = _LEVEL_RANK.get(level, 0)
        self._rebuild_view()

    def set_text(self, text: str) -> None:
        self._text = text.lower().strip()
        self._rebuild_view()

    # ── QAbstractTableModel ──────────────────────────────────────────────────────

    def rowCount(self, parent: QModelIndex | None = None) -> int:  # type: ignore[override]
        if parent is not None and parent.isValid():
            return 0
        return len(self._view)

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # type: ignore[override]
        return 4

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return (
                QCoreApplication.translate("LogsPanel", self._HEADERS[section])
                if 0 <= section < 4
                else None
            )
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or index.row() >= len(self._view):
            return None
        row = self._view[index.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if role == Qt.ItemDataRole.DisplayRole and index.column() == 2:
                return row[2].removeprefix("autoptz.").removeprefix("engine.")
            if role == Qt.ItemDataRole.DisplayRole and index.column() == 3:
                return re.sub(r"camera_id=([0-9a-f]{8})-[0-9a-f-]{27}\b", r"[\1]", row[3])
            return row[index.column()]
        if role == Qt.ItemDataRole.ForegroundRole:
            # Warnings/errors always keep their level colour so they stand out.
            # For normal rows, tint the Message column per-camera so multi-camera
            # output is scannable; other columns use the level colour.
            level = row[1]
            if index.column() == 3 and level not in ("WARNING", "ERROR", "CRITICAL"):
                cam = _camera_color(row[3])
                if cam is not None:
                    return cam
            return QColor(_level_color(level))
        return None

    # ── source tracking ──────────────────────────────────────────────────────────

    def _read(self, r: int) -> tuple[str, str, str, str]:
        idx = self._src.index(r, 0)
        return (
            str(self._src.data(idx, LogListModel.TsRole) or ""),
            str(self._src.data(idx, LogListModel.LevelRole) or ""),
            str(self._src.data(idx, LogListModel.LoggerRole) or ""),
            str(self._src.data(idx, LogListModel.MessageRole) or ""),
        )

    def _passes(self, t: tuple[str, str, str, str]) -> bool:
        _ts, level, logger, message = t
        if self._prefixes and not any(logger.startswith(p) for p in self._prefixes):
            return False
        if _LEVEL_RANK.get(level, 0) < self._min_rank:
            return False
        if self._text and self._text not in logger.lower() and self._text not in message.lower():
            return False
        return True

    def _seed(self) -> None:
        self._raw = [self._read(r) for r in range(self._src.rowCount())]
        self._view = [t for t in self._raw if self._passes(t)]

    def _rebuild_view(self) -> None:
        self.beginResetModel()
        self._view = [t for t in self._raw if self._passes(t)]
        self.endResetModel()

    def _on_inserted(self, _parent: QModelIndex, first: int, last: int) -> None:
        for r in range(first, last + 1):
            t = self._read(r)
            self._raw.insert(r, t)
            if self._passes(t):
                row = len(self._view)
                self.beginInsertRows(QModelIndex(), row, row)
                self._view.append(t)
                self.endInsertRows()

    def _on_removed(self, _parent: QModelIndex, first: int, last: int) -> None:
        for r in range(last, first - 1, -1):
            if r >= len(self._raw):
                continue
            evicted = self._raw.pop(r)
            for vi, vt in enumerate(self._view):
                if vt is evicted:
                    self.beginRemoveRows(QModelIndex(), vi, vi)
                    self._view.pop(vi)
                    self.endRemoveRows()
                    break

    def _on_reset(self) -> None:
        self.beginResetModel()
        self._seed()
        self.endResetModel()


class LogItemDelegate(QStyledItemDelegate):
    """Paint each cell in its model ``ForegroundRole`` color.

    Qt's style-sheet engine treats ``QTableView::item { color: … }`` as an
    *override* of the model's per-row :data:`Qt.ForegroundRole`, so the moment the
    panel set a flat item color for theming, every log line rendered monochrome —
    the per-level (red/amber) and per-camera tints never reached the screen.

    Copying the role into the style option's palette here colors the text through
    the painter instead of the stylesheet, so it survives the view's stylesheet
    and shows whether or not the row is selected (``Text`` for normal rows,
    ``HighlightedText`` for the selected one).
    """

    def initStyleOption(self, option: QStyleOptionViewItem, index: QModelIndex) -> None:  # noqa: N802
        super().initStyleOption(option, index)
        color = index.data(Qt.ItemDataRole.ForegroundRole)
        if isinstance(color, QColor):
            option.palette.setColor(QPalette.ColorRole.Text, color)
            option.palette.setColor(QPalette.ColorRole.HighlightedText, color)


class LogsPanel(QWidget):
    """Filterable log console bound to the shared LogListModel."""

    def __init__(self, client: Any, log_model: LogListModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("logsPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._client = client
        self._autoscroll = True

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # toolbar
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self._source = QComboBox()
        for label, _ in _SOURCES:
            self._source.addItem(QCoreApplication.translate("LogsPanel", label))
        self._source.currentIndexChanged.connect(self._apply_source)
        bar.addWidget(QLabel(QCoreApplication.translate("LogsPanel", "Source:")))
        bar.addWidget(self._source)

        self._level = QComboBox()
        self._level.addItems(
            [
                QCoreApplication.translate("LogsPanel", "All"),
                "DEBUG",
                "INFO",
                "WARNING",
                "ERROR",
                "CRITICAL",
            ]
        )
        self._level.currentTextChanged.connect(
            lambda _t: self._proxy.set_min_level(
                "" if self._level.currentIndex() == 0 else self._level.currentText()
            )
        )
        bar.addWidget(QLabel(QCoreApplication.translate("LogsPanel", "Level:")))
        bar.addWidget(self._level)

        self._search = QLineEdit()
        self._search.setPlaceholderText(
            QCoreApplication.translate("LogsPanel", "Filter by camera ID, service or message")
        )
        self._search.textChanged.connect(lambda t: self._proxy.set_text(t))
        bar.addWidget(self._search, 1)

        bar.addWidget(QLabel(QCoreApplication.translate("LogsPanel", "Capture:")))
        self._capture = QComboBox()
        self._capture.addItems(["INFO", "DEBUG"])
        self._capture.currentTextChanged.connect(client.setLogLevel)
        bar.addWidget(self._capture)
        root.addLayout(bar)

        # actions
        actions = QHBoxLayout()
        self._autoscroll_btn = QPushButton(
            QCoreApplication.translate("LogsPanel", "Autoscroll: On")
        )
        self._autoscroll_btn.setCheckable(True)
        self._autoscroll_btn.setChecked(True)
        self._autoscroll_btn.toggled.connect(self._toggle_autoscroll)
        copy_btn = QPushButton(QCoreApplication.translate("LogsPanel", "Copy All"))
        copy_btn.setToolTip(
            QCoreApplication.translate(
                "LogsPanel",
                "Copy the whole log buffer. To copy just some lines, select rows in "
                "the table and press Ctrl/Cmd+C (or right-click → Copy Selected).",
            )
        )
        copy_btn.clicked.connect(client.copyLogsToClipboard)
        export_btn = QPushButton(QCoreApplication.translate("LogsPanel", "Export…"))
        export_btn.clicked.connect(self._export)
        clear_btn = QPushButton(QCoreApplication.translate("LogsPanel", "Clear"))
        clear_btn.clicked.connect(log_model.clear)
        actions.addWidget(self._autoscroll_btn)
        actions.addStretch(1)
        for b in (copy_btn, export_btn, clear_btn):
            actions.addWidget(b)
        root.addLayout(actions)

        # table
        self._proxy = LogTableModel(log_model, self)
        self._table = QTableView()
        self._table.setModel(self._proxy)
        self._table.setShowGrid(False)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        # Let the operator drag / shift-click / ctrl-click a range of log lines
        # and copy just those (Ctrl/Cmd+C or the context menu).
        self._table.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
        self._table.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        self._table.setWordWrap(False)
        copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self._table)
        copy_shortcut.activated.connect(self._copy_selection)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._show_table_menu)
        mono = self._table.font()
        mono.setFamily("Menlo")
        mono.setPixelSize(11)
        self._table.setFont(mono)
        # Per-row coloring goes through a delegate so the view stylesheet can't
        # clobber the model's ForegroundRole (see LogItemDelegate).
        self._table.setItemDelegate(LogItemDelegate(self._table))
        hh = self._table.horizontalHeader()
        # Draggable columns: Time / Level / Logger are independently resizable;
        # Message stretches to fill the remainder (and is resized by dragging the
        # divider to its left).  Sections are also reorderable.
        for col in range(4):
            hh.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        hh.setSectionsMovable(True)
        # First-run widths; any persisted widths below take precedence.
        for col, width in enumerate((96, 78, 200, 600)):
            hh.resizeSection(col, width)
        self._restore_column_widths()
        hh.sectionResized.connect(self._on_section_resized)
        root.addWidget(self._table, 1)

        self._proxy.rowsInserted.connect(self._on_rows)
        # Level colors are palette-derived (DEBUG=muted, default=text); repaint
        # the table when the appearance flips so rows aren't stuck dark-on-light.
        self._restyle()
        on_theme_changed(client, self._restyle)

    def _restyle(self) -> None:
        """Repaint the log table and force empty viewport areas onto the theme."""
        pal = T.CURRENT
        self.setStyleSheet(f"QWidget#logsPanel {{ background-color: {pal.surface}; }}")
        # NB: deliberately no ``QTableView::item { color }`` rule — pinning a flat
        # item foreground here overrides the model's per-row ForegroundRole and the
        # whole console renders monochrome.  Row colors come from LogItemDelegate;
        # cell/selection backgrounds come from the base view rule below (Qt's
        # default item painting, which honors selection-background-color).
        self._table.setStyleSheet(
            f"QTableView {{ background-color: {pal.surface};"
            f" border: 1px solid {pal.border}; gridline-color: {pal.border};"
            f" selection-background-color: {T.SELECTION};"
            f" outline: none; }}"
        )
        self._table.viewport().setStyleSheet(f"background-color: {pal.surface};")
        self._table.viewport().update()
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(T.CURRENT.surface))
        p.end()
        super().paintEvent(event)

    # ── filters / actions ────────────────────────────────────────────────────────

    def _apply_source(self, index: int) -> None:
        if 0 <= index < len(_SOURCES):
            self._proxy.set_source_prefixes(_SOURCES[index][1])

    def _toggle_autoscroll(self, on: bool) -> None:
        self._autoscroll = on
        self._autoscroll_btn.setText(
            QCoreApplication.translate("LogsPanel", "Autoscroll: On")
            if on
            else QCoreApplication.translate("LogsPanel", "Autoscroll: Off")
        )
        if on:
            self._table.scrollToBottom()

    # ── column-width persistence ─────────────────────────────────────────────────

    def _restore_column_widths(self) -> None:
        """Apply persisted Time/Level/Logger widths (Message stretches to fill)."""
        self._restoring_columns = True
        try:
            try:
                saved = self._client.getSetting("logs_columns", {}) or {}
            except Exception:  # noqa: BLE001 — bad/absent settings → keep defaults
                saved = {}
            if isinstance(saved, dict):
                hh = self._table.horizontalHeader()
                for key, width in saved.items():
                    try:
                        col, w = int(key), int(width)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= col < 3 and w > 0:
                        hh.resizeSection(col, w)
        finally:
            self._restoring_columns = False

    def _on_section_resized(self, index: int, _old: int, new: int) -> None:
        """Persist a user drag of a Time/Level/Logger column (Message is derived)."""
        if getattr(self, "_restoring_columns", False) or not (0 <= index < 3):
            return
        try:
            saved = self._client.getSetting("logs_columns", {}) or {}
            saved = dict(saved) if isinstance(saved, dict) else {}
            saved[str(index)] = int(new)
            self._client.setSetting("logs_columns", saved)
        except Exception:  # noqa: BLE001 — persistence is best-effort
            log.debug("persist log column width failed", exc_info=True)

    def _on_rows(self, *_args: Any) -> None:
        if self._autoscroll:
            self._table.scrollToBottom()

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            QCoreApplication.translate("LogsPanel", "Export Logs"),
            "autoptz-logs.txt",
            QCoreApplication.translate("LogsPanel", "Text files (*.txt)"),
        )
        if path:
            self._client.exportLogs(path)

    # ── selection copy ───────────────────────────────────────────────────────────

    def _selected_rows_text(self) -> str:
        """Tab-separated text for the currently selected log rows (time-ordered)."""
        sel = self._table.selectionModel()
        if sel is None or not sel.hasSelection():
            return ""
        cols = self._proxy.columnCount()
        lines = []
        for r in sorted({idx.row() for idx in sel.selectedIndexes()}):
            cells = [str(self._proxy.index(r, c).data() or "") for c in range(cols)]
            lines.append("\t".join(cells))
        return "\n".join(lines)

    def _copy_selection(self) -> None:
        """Copy the selected rows to the clipboard (falls back to the whole buffer)."""
        text = self._selected_rows_text()
        if text:
            QApplication.clipboard().setText(text)
        else:
            # Nothing selected → behave like Copy All for a friendlier Ctrl+C.
            self._client.copyLogsToClipboard()

    def _show_table_menu(self, pos: Any) -> None:
        menu = QMenu(self._table)
        has_sel = bool(self._selected_rows_text())
        act_copy = menu.addAction(QCoreApplication.translate("LogsPanel", "Copy Selected"))
        act_copy.setEnabled(has_sel)
        act_copy.triggered.connect(self._copy_selection)
        act_copy_all = menu.addAction(QCoreApplication.translate("LogsPanel", "Copy All"))
        act_copy_all.triggered.connect(self._client.copyLogsToClipboard)
        menu.addSeparator()
        act_select_all = menu.addAction(QCoreApplication.translate("LogsPanel", "Select All"))
        act_select_all.triggered.connect(self._table.selectAll)
        menu.exec(self._table.viewport().mapToGlobal(pos))


def _level_color(level: str) -> str:
    if level in ("ERROR", "CRITICAL"):
        return T.ERROR
    if level == "WARNING":
        return T.WARNING
    if level == "DEBUG":
        return T.CURRENT.muted
    return T.CURRENT.text


# Stable per-camera tint for the in-app Message column (mirrors the console's
# per-camera colouring). Distinct, mid-saturation hues that read on dark + light.
_CAM_RE = re.compile(r"camera_id=([0-9a-fA-F-]{6,})")
_CAMERA_HEX: tuple[str, ...] = (
    "#4aa3ff",
    "#ff9f43",
    "#ff6bd6",
    "#9ad24a",
    "#ffd23f",
    "#33d6c4",
    "#c678ff",
    "#7cd0ff",
    "#ff7a7a",
    "#b6e24a",
    "#5ad2a0",
    "#ffb84a",
    "#86a8ff",
    "#ff5fae",
)


def _camera_color(message: str) -> QColor | None:
    """Return a stable QColor for the camera_id in *message*, or None if absent."""
    m = _CAM_RE.search(message)
    if not m:
        return None
    cid = m.group(1)
    return QColor(_CAMERA_HEX[hash(cid) % len(_CAMERA_HEX)])
