"""Non-modal first session. Actions use the same handlers as the main window."""

from __future__ import annotations

import sys

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from autoptz.config.models import PTZConfig, TrackingConfig
from autoptz.engine.runtime.diagnostics import tracking_setup

from .model_manager import startup_missing_model_keys

GUIDE_KEY = "setup_guide_2_3"
# Intentionally exclude device settings, motor calibration, limits and routing.
_FRAMING = (
    "head_framing",
    "headroom",
    "framing_guide",
    "show_movement_zones",
    "shot_x",
    "shot_height",
    "digital_auto_zoom",
    "crop_zone_enabled",
    "crop_zone_w",
    "crop_zone_h",
    "safe_zone_enabled",
    "safe_zone_x",
    "safe_zone_y",
    "safe_zone_w",
    "safe_zone_h",
    "safe_zone_roundness",
    "zoom_framing",
    "auto_zoom",
)


def reset_tracking(client):
    defaults = PTZConfig().model_dump(mode="json")
    framing = {k: defaults[k] for k in _FRAMING}
    framing["digital_max_zoom"] = 2.0
    for cid in client.cameraModel.camera_ids():
        client.enableTracking(cid, False)
        client.updateCameraConfigPatch(
            cid, {"tracking": TrackingConfig().model_dump(mode="json"), "ptz": framing}
        )
    client.setSetting("experimental_features", {})


def webcam_help():
    if sys.platform == "win32":
        return QCoreApplication.translate(
            "SetupGuide",
            "Windows needs one installed Unity Capture device per shot. Pick a different device for each camera.",
        )
    if sys.platform == "darwin":
        return QCoreApplication.translate(
            "SetupGuide",
            "On Mac, turn on Create webcam and approve the camera extension if prompted. If this build lacks the extension, use a local link.",
        )
    return QCoreApplication.translate(
        "SetupGuide",
        "Linux needs v4l2loopback and v4l2loopback-ctl. Ask your administrator to load the driver before creating webcams.",
    )


class SetupGuide(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.client = window._client
        self.setWindowTitle("AutoPTZ · Prince Labs LLC")
        self.resize(465, 345)
        self.setMinimumWidth(375)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(13)
        self.progress = QLabel()
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        self.heading.setStyleSheet("font-size: 21px; font-weight: 600")
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.PlainText)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.docs = QLabel(
            '<a href="https://github.com/AutoPTZ/autoptz/blob/main/docs/installation.md#optional-body-matching">{}</a>'.format(
                QCoreApplication.translate("SetupGuide", "BoxMOT setup instructions")
            )
        )
        self.docs.setOpenExternalLinks(True)
        self.action = QPushButton()
        self.action.clicked.connect(self.perform)
        for widget in (self.progress, self.heading, self.body):
            layout.addWidget(widget)
        layout.addWidget(self.docs)
        layout.addWidget(self.action, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()
        bottom = QHBoxLayout()
        self.skip = QPushButton(QCoreApplication.translate("SetupGuide", "Skip guide"))
        self.skip.clicked.connect(self.reject)
        self.back = QPushButton(QCoreApplication.translate("SetupGuide", "Back"))
        self.back.clicked.connect(lambda: self.go(self.index - 1))
        self.next = QPushButton(QCoreApplication.translate("SetupGuide", "Next"))
        self.next.setDefault(True)
        self.next.clicked.connect(lambda: self.go(self.index + 1))
        bottom.addWidget(self.skip)
        bottom.addStretch()
        bottom.addWidget(self.back)
        bottom.addWidget(self.next)
        layout.addLayout(bottom)
        self.upgrade = bool(
            self.client.cameraModel.camera_ids()
            or self.client.getSetting("experimental_features", {})
        )
        self.missing = startup_missing_model_keys()
        self.steps = self.pages()
        self.go(0)

    def pages(self):
        pages = []
        if self.upgrade:
            pages.append(
                (
                    QCoreApplication.translate("SetupGuide", "Moving to AutoPTZ 2.3"),
                    QCoreApplication.translate(
                        "SetupGuide",
                        "We recommend resetting tracking and framing for this version. This stops tracking and clears experimental overrides. Camera names, addresses, passwords, motor connections, limits, saved people and outputs stay in place.\n\nChoose Next to keep all your settings.",
                    ),
                    QCoreApplication.translate("SetupGuide", "Reset tracking…"),
                    self.reset,
                )
            )
        missing = self.missing
        status = (
            QCoreApplication.translate("SetupGuide", "Download the Fast detector to find people.")
            if "detector_fast" in missing
            else QCoreApplication.translate(
                "SetupGuide", "Check that one person detector is installed."
            )
        )
        pages.extend(
            [
                (
                    QCoreApplication.translate("SetupGuide", "Find people"),
                    status
                    + QCoreApplication.translate(
                        "SetupGuide",
                        " Pose helps with body framing. Face recognition is optional. Start with one detector to save space.\n\nOpen Manage Models, select the missing files and choose Download. You can return here from Help → Setup guide.",
                    ),
                    QCoreApplication.translate("SetupGuide", "Manage Models…"),
                    self.models,
                ),
                (
                    QCoreApplication.translate("SetupGuide", "Connect a camera"),
                    QCoreApplication.translate(
                        "SetupGuide",
                        "Choose a local camera, an NDI source or a network address. Allow camera access for local video. Start the engine from Engine if your video is stopped.\n\nKeep this guide open while you use the camera wall.",
                    ),
                    QCoreApplication.translate("SetupGuide", "Add camera…"),
                    lambda: self.window._open_cameras_menu(self.action),
                ),
                (
                    QCoreApplication.translate("SetupGuide", "Choose the shot"),
                    QCoreApplication.translate(
                        "SetupGuide",
                        "Select a camera. PTZ moves a motor. Auto Crop follows digitally when no motor is found. Hybrid does both.\n\nChoose Frame on for the shot size. Maximum zoom caps how close the crop can get. It widens as you approach.",
                    ),
                    QCoreApplication.translate("SetupGuide", "Show Properties"),
                    lambda: self.inspect("properties"),
                ),
                (
                    QCoreApplication.translate("SetupGuide", "Follow one person"),
                    QCoreApplication.translate(
                        "SetupGuide",
                        "Choose a person on the camera wall and check Track. Keep the camera clear of obstacles. Test Stop before a live session.\n\nBasic tracking works without BoxMOT. BoxMOT helps recognize someone after a crossing. ",
                    )
                    + tracking_setup(),
                    QCoreApplication.translate("SetupGuide", "Show Services"),
                    lambda: self.inspect("services"),
                ),
                (
                    QCoreApplication.translate("SetupGuide", "Send the finished shot"),
                    QCoreApplication.translate(
                        "SetupGuide",
                        "Clean preview shows the picture without boxes. For Auto Crop or Hybrid, share this output. OBS is optional. A local link works in a browser on this computer.\n\n",
                    )
                    + webcam_help(),
                    QCoreApplication.translate("SetupGuide", "Show Outputs"),
                    lambda: self.inspect("outputs"),
                ),
                (
                    QCoreApplication.translate("SetupGuide", "Check before going live"),
                    QCoreApplication.translate(
                        "SetupGuide",
                        "In Camera Info, compare incoming frames and output frames. Add cameras one at a time. If delays grow, try a smaller detector or lower input resolution.\n\nTest a crossing, an approach and a stop. Check the picture in the receiving app.",
                    ),
                    QCoreApplication.translate("SetupGuide", "Show Camera Info"),
                    lambda: self.inspect("camera_info"),
                ),
            ]
        )
        return pages

    def go(self, index):
        pages = self.steps
        if index >= len(pages):
            self.accept()
            return
        self.action.setEnabled(True)
        self.index = index
        title, body, action, self.callback = pages[index]
        self.progress.setText(
            QCoreApplication.translate("SetupGuide", "SETUP   {} / {}").format(
                index + 1, len(pages)
            )
        )
        self.heading.setText(title)
        self.body.setText(body)
        self.docs.setVisible(index == len(pages) - 3)
        self.action.setText(action)
        self.back.setEnabled(index > 0)
        self.next.setText(
            QCoreApplication.translate("SetupGuide", "Finish")
            if index == len(pages) - 1
            else QCoreApplication.translate("SetupGuide", "Next")
        )

    def perform(self):
        self.callback()

    def models(self):
        self.window._open_model_manager(
            selected_keys=[k for k in startup_missing_model_keys() if k == "detector_fast"]
        )
        self.missing = startup_missing_model_keys()
        self.steps = self.pages()
        self.go(self.index)

    def inspect(self, key):
        if key != "services":
            ids = self.client.cameraModel.camera_ids()
            if not ids:
                self.window._open_cameras_menu(self.action)
                ids = self.client.cameraModel.camera_ids()
                if not ids:
                    return
            if self.window._wall.selected_camera_id not in ids:
                self.window._wall.select_camera_exclusive(ids[0])
        dock = self.window._docks["properties" if key == "outputs" else key]
        dock.show()
        dock.raise_()
        if key == "outputs":
            self.window._properties._show_outputs()

    def reset(self):
        if (
            QMessageBox.question(
                self,
                QCoreApplication.translate("SetupGuide", "Reset tracking?"),
                QCoreApplication.translate(
                    "SetupGuide",
                    "Stop tracking on every camera and restore tracking, framing and experiment defaults? Restart AutoPTZ afterward.",
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        panel = self.window._properties
        camera_id = panel._camera_id
        panel.set_camera("")
        reset_tracking(self.client)
        panel.set_camera(camera_id)
        self.body.setText(
            QCoreApplication.translate(
                "SetupGuide",
                "Tracking reset. Restart AutoPTZ to apply experimental defaults. Your cameras and outputs are still saved.",
            )
        )
        self.action.setEnabled(False)

    def done(self, result):
        self.client.setSetting(GUIDE_KEY, True)
        super().done(result)
