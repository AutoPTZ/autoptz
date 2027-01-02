"""Small controls shared by camera setup and the performance inspector."""

from __future__ import annotations

from urllib.parse import urlsplit

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QWidget,
)

from autoptz.ui import theme as T
from autoptz.ui.widgets.common import HelpBadge


class ValueSlider(QSlider):
    """Click anywhere to set a value. Scrolling the sidebar never changes it."""

    def __init__(self, default=None):
        super().__init__(Qt.Orientation.Horizontal)
        self.default = default
        self.setMinimumHeight(T.fs(24))
        self.setMinimumWidth(T.fs(65))

    def wheelEvent(self, event):
        event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.default is not None:
            value = self.default() if callable(self.default) else self.default
            self.setValue(value)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            handle = self.style().subControlRect(
                QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self
            )
            if not handle.contains(event.position().toPoint()):
                self.setSliderPosition(
                    QStyle.sliderValueFromPosition(
                        self.minimum(),
                        self.maximum(),
                        round(event.position().x() - handle.width() / 2),
                        max(1, self.width() - handle.width()),
                        option.upsideDown,
                    )
                )
        super().mousePressEvent(event)


class ExactValue(QSpinBox):
    def wheelEvent(self, event):
        event.ignore()


def slider_field(name: str, value: QSpinBox, help_text: str, default=None) -> QWidget:
    """Bounded horizontal control and precise number, with the same units and range."""
    field = QWidget()
    layout = QHBoxLayout(field)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(T.fs(8))
    slider = ValueSlider(default)
    slider.setRange(value.minimum(), value.maximum())
    slider.setValue(value.value())
    slider.setPageStep(5)
    slider.setAccessibleName(name)
    value.setAccessibleName(name)
    value.setKeyboardTracking(False)
    value.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
    value.setAlignment(Qt.AlignmentFlag.AlignCenter)
    value.setFixedWidth(
        max(T.fs(61), value.fontMetrics().horizontalAdvance(value.specialValueText()) + T.fs(21))
    )
    value.setToolTip(help_text)
    slider.setToolTip(
        help_text
        + "\n"
        + QCoreApplication.translate("ValueSlider", "Double-click to reset to the default.")
    )
    slider.valueChanged.connect(value.setValue)
    value.valueChanged.connect(slider.setValue)
    layout.addWidget(slider, 1)
    layout.addWidget(value)
    layout.addWidget(HelpBadge(help_text))
    return field


class MotorAddress(QComboBox):
    """Editable control endpoint. Enumerate on open, never probe or move a camera."""

    def __init__(self):
        super().__init__()
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setCompleter(None)
        self.mode = ""
        self._saved = {}
        self._source = ""

    def load(self, mode: str, address: str, source: str):
        self._saved = {mode: address}
        self._source = source
        self.mode = mode
        self.setEditText(address)

    def switch(self, mode: str):
        if self.mode == mode:
            return
        self._saved[self.mode] = self.currentText().strip()
        self.mode = mode
        self.setEditText(self._saved.get(mode, ""))

    def options(self) -> list[str]:
        if self.mode == "visca_usb":
            try:
                from autoptz.engine.ptz.visca_serial import candidate_ports

                return candidate_ports()
            except ImportError:
                return []
        try:
            source = urlsplit(self._source)
            if (
                source.scheme.lower() in {"http", "https", "rtsp", "rtsps", "rtmp", "onvif"}
                and source.hostname
                and ":" not in source.hostname
            ):
                return [source.hostname]
        except ValueError:
            pass
        return []

    def showPopup(self):
        saved = self.currentText()
        options = self.options()
        self.blockSignals(True)
        self.clear()
        if options:
            self.addItems(list(dict.fromkeys(options)))
        else:
            self.addItem(
                "No serial ports found" if self.mode == "visca_usb" else "Enter a camera host"
            )
            self.model().item(0).setEnabled(False)
        self.setCurrentIndex(-1)
        self.setEditText(saved)
        self.blockSignals(False)
        super().showPopup()
