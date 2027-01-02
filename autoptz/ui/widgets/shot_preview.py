"""One clean monitor per inspector, sharing the existing wall image."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QDialog


class ShotPreview(QDialog):
    def __init__(self, parent, frames):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setMinimumSize(320, 180)
        self.resize(800, 450)
        self._frames = frames
        self._cid = ""
        self._image = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._sample)

    def present(self, cid: str, name: str):
        self.setWindowTitle(f"{name}  ·  Clean preview")
        self._cid = cid
        self._sample()
        self.showNormal()
        self.raise_()
        self._timer.start(50)

    def hideEvent(self, event):
        self._timer.stop()
        self._image = None
        self._cid = ""
        super().hideEvent(event)

    def _sample(self):
        if self.isMinimized():
            return
        image = self._frames.monitor_qimage(self._cid)
        if image is not self._image:
            self._image = image
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        image = self._image
        if image is None or image.isNull():
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for video")
            return
        size = image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        rect = QRect(0, 0, size.width(), size.height())
        rect.moveCenter(self.rect().center())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(rect, image)
