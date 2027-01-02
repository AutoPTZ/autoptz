"""The Qt main thread owns the macOS activation request. Output threads only send frames."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox, QPushButton, QToolButton, QVBoxLayout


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
    removed = Signal()

    def __init__(self):
        super().__init__()
        self.setAutoRaise(True)
        self.request = bundled_request()
        self.state = "working" if self.request else "unavailable"
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.removing = False
        self.timer.timeout.connect(
            lambda: self.query(1 if self.state == "approval" and not self.removing else 0)
        )
        self.clicked.connect(lambda: self.query(2))
        self.hide()
        self.active = False

    def query(self, command):
        if not self.request:
            return
        if self.removing and command:
            return
        if command == 3:
            self.removing = True
        state = self.request(command)
        if self.removing and state not in ("working", "approval"):
            self.removing = False
            if state in ("removed", "removal-restart"):
                self.removed.emit()
                if state == "removed":
                    state = "missing"
        if state in ("working", "approval"):
            self.timer.start(2000 if state == "approval" else 500)
        else:
            self.timer.stop()
        if state != self.state:
            self.state = state
            self.changed.emit()

    def describe(self, active, sending):
        if (
            sending
            and active
            and not self.removing
            and self.state not in ("update", "removal-restart")
        ):
            self.state = "ready"
        if active and not self.active and self.request and not self.timer.isActive():
            QTimer.singleShot(0, self, lambda: self.query(1))
        self.active = active
        self.setVisible(
            active
            and self.state
            not in {"ready", "restart", "unavailable", "approval", "working", "removal-restart"}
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
            "removal-restart": "Restart your Mac to finish removal.",
            "unavailable": "This build has no embedded webcam extension. Use Share in a browser.",
        }.get(self.state, self.state)


class WebcamManager(QDialog):
    """Manage the system extension even after all camera sources are deleted."""

    def __init__(self, panel, parent):
        super().__init__(parent)
        self.panel = panel
        self.setup = panel._setup_webcams
        self.setWindowTitle(self.tr("Mac webcams"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        self.status = QLabel()
        self.status.setFixedWidth(360)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        help_text = QLabel(
            self.tr(
                "For one camera, turn off Create webcam in Outputs. Removing the extension affects all AutoPTZ webcams on this Mac."
            )
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        self.stop = QPushButton(self.tr("Turn off all webcam feeds…"))
        self.stop.setAutoDefault(False)
        self.stop.clicked.connect(self.confirm_stop)
        layout.addWidget(self.stop)
        self.remove = QPushButton(self.tr("Remove camera extension…"))
        self.remove.setAutoDefault(False)
        self.remove.clicked.connect(self.confirm_remove)
        layout.addWidget(self.remove)
        done = QPushButton(self.tr("Close"))
        done.clicked.connect(self.accept)
        layout.addWidget(done)
        self.setup.changed.connect(self.refresh)
        if not self.setup.timer.isActive() and self.setup.state != "removal-restart":
            self.setup.query(1)
        self.refresh()

    def refresh(self):
        state = self.setup.state
        self.status.setText(
            {
                "missing": self.tr("Not installed. Turn on Create webcam in Outputs to set it up."),
                "ready": self.tr("The AutoPTZ camera extension is enabled."),
                "update": self.tr("Installed. An update is available in Outputs."),
                "approval": self.tr("Approve the request in System Settings."),
                "working": self.tr("Waiting for macOS…"),
                "restart": self.tr("Restart your Mac to finish setup."),
                "removal-restart": self.tr("Restart your Mac to finish removal."),
                "unavailable": self.tr("Use the signed app in Applications to manage webcams."),
            }.get(state, state)
        )
        self.stop.setEnabled(
            not self.setup.removing
            and (
                self.panel._native_out.isChecked()
                or any(
                    self.panel._client.getCameraConfig(cid).get("ptz", {}).get("native_camera_out")
                    for cid in self.panel._client.cameraModel.camera_ids()
                )
            )
        )
        self.remove.setEnabled(state in ("ready", "update") and not self.setup.removing)

    def confirm_stop(self):
        if (
            QMessageBox.question(
                self,
                self.tr("Turn off webcam feeds?"),
                self.tr(
                    "Stop sending video to all AutoPTZ webcams in this profile? The extension will stay installed."
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.panel._disable_webcams()
            self.refresh()

    def confirm_remove(self):
        if (
            QMessageBox.question(
                self,
                self.tr("Remove AutoPTZ webcams?"),
                self.tr(
                    "All AutoPTZ webcam feeds will stop, including feeds in OBS and calls. Camera inputs and other outputs will stay in place."
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self.setup.query(3)
            self.refresh()
