"""Non-modal first session. Actions use the same handlers as the main window."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from autoptz.config.models import PTZConfig, TrackingConfig

from .model_manager import MODEL_SETUP_REMINDER_KEY, startup_missing_model_keys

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


class SetupGuide(QDialog):
    """One screen. Only the detector and a video source are required."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.client = window._client
        self.setWindowTitle(self.tr("Setup guide"))
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        heading = QLabel(self.tr("Set up tracking"))
        heading.setStyleSheet("font-size: 20px; font-weight: 600")
        layout.addWidget(heading)

        def row(title, text, label, callback):
            line = QHBoxLayout()
            line.setSpacing(16)
            copy = QVBoxLayout()
            copy.setSpacing(3)
            name = QLabel(title)
            name.setStyleSheet("font-weight: 600")
            copy.addWidget(name)
            hint = QLabel(text)
            hint.setWordWrap(True)
            hint.setMinimumWidth(290)
            copy.addWidget(hint)
            line.addLayout(copy, 1)
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(callback)
            button.setMinimumWidth(100)
            line.addWidget(button)
            layout.addLayout(line)
            return hint, button

        self.body, self.model_button = row(
            self.tr("1   Person detection"), "", self.tr("Models…"), self.models
        )
        self.refresh_model()
        self.camera_hint, self.add = row(
            self.tr("2   Connect a camera"), "", self.tr("Add camera…"), self.add_camera
        )
        self.refresh_camera()
        model = self.client.cameraModel
        model.rowsInserted.connect(self.refresh_camera)
        model.rowsRemoved.connect(self.refresh_camera)
        model.modelReset.connect(self.refresh_camera)
        row(
            self.tr("3   Start tracking"),
            self.tr(
                "Select a person in the picture and turn on Track. Use Frame on to change the shot."
            ),
            self.tr("Framing"),
            lambda: self.inspect("properties"),
        )
        row(
            self.tr("Share the shot  ·  Optional"),
            self.tr("Send a webcam or local link to another app. OBS is optional."),
            self.tr("Outputs"),
            lambda: self.inspect("outputs"),
        )
        note = QLabel(self.tr("BoxMOT is optional. It helps keep track of people when they cross."))
        note.setWordWrap(True)
        layout.addWidget(note)
        self.upgrade = bool(
            self.client.cameraModel.camera_ids()
            or self.client.getSetting("experimental_features", {})
        )
        bottom = QHBoxLayout()
        self.action = QPushButton(self.tr("Reset tracking…"))
        self.action.setAutoDefault(False)
        self.action.setVisible(self.upgrade)
        self.action.clicked.connect(self.reset)
        bottom.addWidget(self.action)
        bottom.addStretch()
        self.finish = QPushButton(self.tr("Finish"))
        self.finish.setDefault(True)
        self.finish.clicked.connect(self.accept)
        bottom.addWidget(self.finish)
        layout.addLayout(bottom)
        layout.addWidget(QLabel(self.tr("Reopen anytime from Help → Setup guide.")))

    def refresh_model(self):
        missing = "detector_fast" in startup_missing_model_keys()
        self.body.setText(
            self.tr("Choose Fast in Models and click Download.")
            if missing
            else self.tr("No detector download needed.")
        )
        self.model_button.setText(self.tr("Get model…") if missing else self.tr("Models…"))

    def refresh_camera(self):
        ids = self.client.cameraModel.camera_ids()
        self.camera_hint.setText(
            self.tr("Camera added. Select it on the camera wall.")
            if ids
            else self.tr("Choose a USB camera, NDI source or network camera.")
        )

    def add_camera(self):
        self.window._open_cameras_menu(self.add)
        self.refresh_camera()

    def models(self):
        self.window._open_model_manager(
            selected_keys=[k for k in startup_missing_model_keys() if k == "detector_fast"]
        )
        self.refresh_model()

    def inspect(self, key):
        ids = self.client.cameraModel.camera_ids()
        if not ids:
            self.add_camera()
            ids = self.client.cameraModel.camera_ids()
            if not ids:
                return
        if self.window._wall.selected_camera_id not in ids:
            self.window._wall.select_camera_exclusive(ids[0])
        self.accept()
        dock = self.window._docks["properties"]
        dock.show()
        dock.raise_()
        if key == "outputs":
            self.window._properties._show_outputs()
        else:
            self.window._properties._show_framing()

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
        QMessageBox.information(
            self,
            self.tr("Tracking reset"),
            QCoreApplication.translate(
                "SetupGuide",
                "Tracking reset. Restart AutoPTZ to apply experimental defaults. Your cameras and outputs are still saved.",
            ),
        )
        self.action.setEnabled(False)

    def done(self, result):
        if not self.client.getSetting(GUIDE_KEY, False):
            self.client.setSetting(MODEL_SETUP_REMINDER_KEY, True)
            self.client.setSetting(GUIDE_KEY, True)
        super().done(result)
