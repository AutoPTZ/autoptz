"""The Qt main thread owns the macOS activation request. Output threads only send frames."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QToolButton


def bundled_request():
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return None
    contents = Path(sys.executable).resolve().parents[1]
    if not (
        contents / "Library/SystemExtensions/com.autoptz.cameras.extension.systemextension"
    ).is_dir():
        return None
    try:
        lib = ctypes.CDLL(str(Path(sys._MEIPASS) / "libAutoPTZCamera.dylib"))
        request = lib.aptz_webcam_setup
        request.argtypes = [ctypes.c_int]
        request.restype = ctypes.c_char_p
        return lambda command: request(command).decode("utf-8", "replace")
    except (AttributeError, OSError):
        return None


class WebcamSetup(QToolButton):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setAutoRaise(True)
        self.request = bundled_request()
        self.state = "working" if self.request else "unavailable"
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(lambda: self.query(1 if self.state == "approval" else 0))
        self.clicked.connect(lambda: self.query(2))
        self.hide()
        self.active = False

    def query(self, command):
        if not self.request:
            return
        state = self.request(command)
        if state in ("working", "approval"):
            self.timer.start(2000 if state == "approval" else 500)
        else:
            self.timer.stop()
        if state != self.state:
            self.state = state
            self.changed.emit()

    def describe(self, active, sending):
        if sending and self.state != "update":
            self.state = "ready"
        if active and not self.active and self.request and not self.timer.isActive():
            QTimer.singleShot(0, self, lambda: self.query(1))
        self.active = active
        self.setVisible(
            active and self.state not in {"ready", "restart", "unavailable", "approval", "working"}
        )
        self.setText(
            {"missing": "Enable webcams…", "update": "Update webcams…"}.get(self.state, "Try again")
        )
        if not active:
            return ""
        return {
            "ready": "",
            "missing": "Enable webcams once for all your cameras.",
            "update": "Updating briefly interrupts all webcams. Reopen the receiving app afterward.",
            "working": "Waiting for macOS…",
            "approval": "Approve AutoPTZ in System Settings → Camera Extensions.",
            "restart": "Restart your Mac to finish setup.",
            "unavailable": "This build has no embedded webcam extension. Use Share in a browser.",
        }.get(self.state, self.state)
