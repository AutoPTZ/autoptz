"""Per-camera output toggles (Properties → PTZ): NDI output + virtual camera."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def qtapp():
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def _panel_with_camera(tmp_path: Path):
    from autoptz.config.store import ConfigStore
    from autoptz.ui.engine_client import EngineClient
    from autoptz.ui.frames import ShmFrameSource
    from autoptz.ui.widgets.properties_panel import PropertiesPanel

    client = EngineClient(store=ConfigStore(db_path=tmp_path / "cfg.db", debounce_s=0))
    cid = client.addCamera("usb://0", "Cam")
    panel = PropertiesPanel(client, frame_source=ShmFrameSource())
    return client, cid, panel


def test_ndi_and_vcam_toggles_default_off(qtapp, tmp_path) -> None:
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        panel.set_camera(cid)
        assert panel._ndi_out.isChecked() is False
        assert panel._vcam_out.isChecked() is False
    finally:
        panel.deleteLater()


def test_ndi_out_persists_via_push(qtapp, tmp_path) -> None:
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        panel.set_camera(cid)
        panel._ndi_out.setChecked(True)
        panel._push()
        ptz = client.getCameraConfig(cid)["ptz"]
        assert ptz["ndi_out"] is True
        assert ptz["vcam_out"] is False  # independent of NDI
    finally:
        panel.deleteLater()


def test_ndi_out_loads_saved_value(qtapp, tmp_path) -> None:
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        cfg = client.getCameraConfig(cid)
        cfg["ptz"]["ndi_out"] = True
        client.updateCameraConfig(cid, json.dumps(cfg))
        panel.set_camera(cid)
        assert panel._ndi_out.isChecked() is True
    finally:
        panel.deleteLater()


def test_auto_rate_keeps_named_output_and_center_stage_zoom(qtapp, tmp_path) -> None:
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        panel.set_camera(cid)
        panel._ndi_out.setChecked(True)
        panel._ndi_name.setText("Studio A")
        panel._center_stage.setChecked(True)
        panel._zoom_limit.setCurrentIndex(panel._zoom_limit.findData(1.5))
        panel._quality.setCurrentText("low")
        panel._detect_interval.setValue(3)
        panel._push()
        panel._auto_setup.click()
        cfg = client.getCameraConfig(cid)
        assert cfg["tracking"]["quality_floor"] == "auto"
        assert cfg["tracking"]["detect_interval"] == 1
        assert cfg["ptz"]["backend"] == "digital"
        assert cfg["ptz"]["digital_max_zoom"] == 1.5
        assert cfg["ptz"]["ndi_output_name"] == "Studio A"
        assert cfg["ptz"]["ndi_out"] and not cfg["ptz"]["vcam_out"]
    finally:
        panel.deleteLater()


def test_usb_motor_remembered_and_hybrid_framing(qtapp, tmp_path):
    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._backend.setCurrentIndex(panel._backend.findData("visca_usb"))
    panel._ptz_address.setText("/dev/cu.example")
    panel._ptz_baud.setCurrentText("115200")
    panel._center_stage.setChecked(True)
    panel._guide.setChecked(True)
    panel._guide_w.setValue(11)
    panel._shot_height.setValue(33)
    panel._shot_x.setValue(67)
    panel._push()
    panel.set_camera(cid)
    assert panel._backend.currentData() == "visca_usb"
    assert panel._guide.isChecked()
    panel._hybrid.setChecked(True)
    assert panel._backend.isEnabled()
    panel._guide_w.setValue(25)
    panel._push()
    cfg = client.getCameraConfig(cid)["ptz"]
    assert cfg["backend"] == "visca_usb" and cfg["hybrid_framing"]
    assert cfg["baud"] == 115200 and cfg["address"] == "/dev/cu.example"
    assert cfg["safe_zone_w"] == 0.25 and cfg["crop_zone_w"] == 0.11
    assert cfg["shot_height"] == 0.33
    assert cfg["shot_x"] == 0.67
    panel.deleteLater()


def test_obs_output_transfers_but_ndi_stays(qtapp, tmp_path):
    client, first, panel = _panel_with_camera(tmp_path)
    second = client.addCamera("usb://1", "Other")
    client.updateCameraConfigPatch(first, {"ptz": {"vcam_out": True, "ndi_out": True}})
    client.updateCameraConfigPatch(second, {"ptz": {"vcam_out": True}})
    assert not client.getCameraConfig(first)["ptz"]["vcam_out"]
    assert client.getCameraConfig(first)["ptz"]["ndi_out"]
    assert client.getCameraConfig(second)["ptz"]["vcam_out"]
    panel.deleteLater()


def test_sliders_switch_modes_without_merging_edits(qtapp, tmp_path):
    from PySide6.QtWidgets import QSlider

    from autoptz.engine.runtime.messages import PTZState, TelemetryMsg

    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._center_stage.setChecked(True)
    panel._center_stage.click()
    slider = panel._width_field.findChild(QSlider)
    slider.setValue(19)
    assert panel._guide_w.value() == 19
    assert panel._motor_section.isHidden() and panel._manual.isHidden()
    panel._zone.setChecked(False)
    assert panel._width_field.isHidden()
    panel._hybrid.setChecked(True)
    panel._guide_w.setValue(27)
    assert slider.value() == 27
    panel._refresh_connection(TelemetryMsg(camera_id=cid, seq=1, ptz=PTZState(backend="visca_usb")))
    assert not panel._manual.isHidden()
    panel._refresh_connection()
    assert panel._manual.isHidden()
    panel._push()
    cfg = client.getCameraConfig(cid)["ptz"]
    assert cfg["crop_zone_w"] == 0.19 and cfg["safe_zone_w"] == 0.27
    assert not cfg["crop_zone_enabled"] and cfg["safe_zone_enabled"]
    panel._center_stage.click()
    assert slider.value() == 19 and not panel._zone.isChecked()
    panel.deleteLater()


def test_motor_options_keep_network_and_serial_separate(qtapp, tmp_path, monkeypatch):
    from autoptz.engine.ptz import visca_serial

    monkeypatch.setattr(visca_serial, "candidate_ports", lambda: ["/dev/cu.example"])
    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._endpoint.load("visca_ip", "cam:5510", "rtsp://name:secret@cam:554/live")
    assert panel._endpoint.options() == ["cam"]
    panel._endpoint.switch("visca_usb")
    assert not panel._ptz_address.text()
    assert panel._endpoint.options() == ["/dev/cu.example"]
    panel._ptz_address.setText("/dev/cu.example")
    panel._endpoint.switch("visca_ip")
    assert panel._ptz_address.text() == "cam:5510"
    panel._endpoint.load("onvif", "", "onvif://operator:secret@studio:8000")
    assert panel._endpoint.options() == ["studio"]
    panel.deleteLater()


def test_multiple_browser_sources_independent_of_webcam(qtapp, tmp_path):
    client, first, panel = _panel_with_camera(tmp_path)
    second = client.addCamera("usb://1", "second")
    for cid in (first, second):
        panel.set_camera(cid)
        panel._browser_out.setChecked(True)
        panel._push()
    panel._vcam_out.setChecked(True)
    panel._push()
    a, b = [client.getCameraConfig(cid)["ptz"] for cid in (first, second)]
    assert a["browser_out"] and b["browser_out"] and b["vcam_out"]
    assert a["browser_key"] and b["browser_key"] and a["browser_key"] != b["browser_key"]
    panel.deleteLater()


def test_outputs_expand_without_scroll_animation(qtapp, tmp_path):
    from PySide6.QtTest import QTest

    from autoptz.ui.widgets.common import CollapsibleGroup

    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel.resize(380, 460)
    panel.show()
    QTest.qWait(50)
    group = next(g for g in panel.findChildren(CollapsibleGroup) if g._toggle.text() == "OUTPUTS")
    scroll = panel._scroll.verticalScrollBar()
    scroll.setValue(scroll.maximum())
    y = group.mapToGlobal(group.rect().topLeft()).y()
    for _ in range(4):
        group._toggle.click()
        QTest.qWait(40)
        assert group.mapToGlobal(group.rect().topLeft()).y() == y
    panel.close()
    panel.deleteLater()


def test_double_click_enrolls_the_painted_face_before_crop_moves(qtapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, QRectF, Qt
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QLabel

    from autoptz.engine.runtime.messages import BBox, FaceBox, TelemetryMsg, TrackInfo
    from autoptz.ui.widgets.camera_tile import CameraTile

    client, cid, panel = _panel_with_camera(tmp_path)
    tile = CameraTile(cid, client, frame_source=None)
    tile.resize(640, 360)
    tile._painted_rect = QRectF(0, 0, 640, 360)
    rec = client.cameraModel.get_record(cid)
    box = BBox(x1=330, y1=210, x2=810, y2=530)
    rec.telemetry = TelemetryMsg(
        camera_id=cid,
        seq=1,
        width=1280,
        height=720,
        digital_crop_rect=(320, 180, 640, 360),
        tracks=[TrackInfo(track_id=3, bbox=box, is_target=True), TrackInfo(track_id=7, bbox=box)],
        faces=[
            FaceBox(track_id=3, bbox=BBox(x1=610, y1=219, x2=768, y2=314)),
            FaceBox(track_id=7, bbox=BBox(x1=440, y1=225, x2=490, y2=275)),
        ],
    )
    tile._painted_telemetry = rec.telemetry
    image = QImage(640, 360, QImage.Format.Format_RGB32)
    image.fill(QColor("blue"))
    for x in range(120, 170):
        for y in range(45, 95):
            image.setPixelColor(x, y, QColor("red"))
    tile._painted_image = image
    previews = []

    def inspect(dlg):
        previews.extend(w.pixmap() for w in dlg.findChildren(QLabel) if not w.pixmap().isNull())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    pos = QPoint(145, 70)
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=pos)
    assert tile._press_crop[0] == 7
    rec.telemetry = TelemetryMsg(camera_id=cid, seq=2, width=1280, height=720)
    tile._painted_telemetry = rec.telemetry
    tile._painted_image = None
    QTest.mouseDClick(tile, Qt.MouseButton.LeftButton, pos=pos)
    assert len(previews) == 1
    crop = previews[0].toImage()
    assert crop.pixelColor(crop.width() // 2, crop.height() // 2) == QColor("red")
    tile.deleteLater()
    panel.deleteLater()


def test_slider_drag_previews_guide_without_sending_live_motor_changes(qtapp, tmp_path):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QSlider

    from autoptz.ui.widgets.common import CollapsibleGroup

    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._hybrid.click()
    panel._push()
    rec = client.cameraModel.get_record(cid)
    original = rec.camera_config.ptz.safe_zone_w
    panel.resize(370, 740)
    panel.show()
    for group in panel.findChildren(CollapsibleGroup):
        if group._toggle.text() == "FRAMING + PTZ":
            group._toggle.click()
    QTest.qWait(50)
    slider = panel._width_field.findChild(QSlider)
    assert slider.orientation() == Qt.Orientation.Horizontal
    panel._scroll.ensureWidgetVisible(slider)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
    QTest.mouseMove(slider, QPoint(3 * slider.width() // 4, slider.height() // 2))
    assert rec.guide_preview.framing_guide
    assert rec.guide_preview.show_movement_zones
    assert not rec.guide_preview.hold_crop
    assert 0.60 < rec.guide_preview.safe_zone_w < 0.77
    assert rec.camera_config.ptz.safe_zone_w == original
    QTest.mouseRelease(
        slider, Qt.MouseButton.LeftButton, pos=QPoint(3 * slider.width() // 4, slider.height() // 2)
    )
    assert rec.guide_preview is None
    assert rec.camera_config.ptz.safe_zone_w == slider.value() / 100
    assert not rec.camera_config.ptz.framing_guide
    assert not rec.camera_config.ptz.show_movement_zones
    panel._movement_zones.setChecked(True)
    panel._push()
    panel.set_camera(cid)
    assert panel._movement_zones.isChecked() and not panel._guide.isChecked()
    panel.close()
    panel.deleteLater()


def test_slider_exact_entry_and_keyboard(qtapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QSlider

    from autoptz.ui.widgets.camera_controls import ExactValue, slider_field

    percent = ExactValue()
    percent.setRange(5, 80)
    percent.setSuffix("%")
    widget = slider_field("Width", percent, "Width of the guide")
    slider = widget.findChild(QSlider)
    percent.selectAll()
    QTest.keyClicks(percent, "43")
    QTest.keyClick(percent, Qt.Key.Key_Return)
    assert slider.value() == percent.value() == 43
    QTest.keyClick(slider, Qt.Key.Key_Left)
    assert slider.value() == percent.value() == 42
    widget.deleteLater()


def test_fps_slider_rail_click_commits_on_release(qtapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from autoptz.ui.widgets.camera_controls import ValueSlider

    slider = ValueSlider()
    slider.setRange(1, 60)
    slider.setTracking(False)
    slider.resize(200, 30)
    slider.show()
    before = slider.value()
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
    assert slider.value() == before
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=slider.rect().center())
    assert 29 <= slider.value() <= 31
    slider.close()
    slider.deleteLater()


def test_visca_udp_transport_persists_via_push(qtapp, tmp_path):
    from autoptz.engine.runtime.messages import PTZState, TelemetryMsg
    from autoptz.ui.widgets.live_status import transport_label

    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._ptz_only.click()
    panel._backend.setCurrentIndex(panel._backend.findData("visca_ip"))
    assert not panel._protocol_row.isHidden()
    assert "start with TCP" in panel._motor_advice.text()
    panel._ptz_address.setText("192.0.2.20:52381")
    panel._visca_transport.setCurrentText("UDP")
    panel._push()
    assert "unconfirmed" in panel._motor_advice.text()
    assert client.getCameraConfig(cid)["ptz"]["visca_transport"] == "udp"
    panel.set_camera(cid)
    assert panel._visca_transport.currentData() == "udp"
    telemetry = TelemetryMsg(
        camera_id=cid, seq=1, ptz=PTZState(backend="visca_ip", network_transport="udp")
    )
    assert transport_label("auto", telemetry) == "Auto → VISCA IP · Traditional UDP"
    panel._refresh_connection(telemetry)
    assert "unverified" in panel._motor_state.text()
    panel._backend.setCurrentIndex(panel._backend.findData("visca_direct"))
    assert not panel._protocol_row.isHidden()
    assert panel._visca_transport.currentData() == "tcp"
    panel._visca_transport.setCurrentText("UDP")
    panel._push()
    panel.set_camera(cid)
    assert client.getCameraConfig(cid)["ptz"]["direct_transport"] == "udp"
    telemetry.ptz.backend = "visca_direct"
    assert "Direct UDP" in transport_label("visca_direct", telemetry)
    panel.deleteLater()


def test_camera_credentials_stay_out_of_names_preview_and_logs(qtapp, tmp_path):
    from autoptz.ui.log_bridge import LogListModel
    from autoptz.ui.widgets.camera_info_panel import _sanitize
    from autoptz.ui.widgets.dialogs.network_camera import NetworkCameraDialog

    client, _, panel = _panel_with_camera(tmp_path)
    dialog = NetworkCameraDialog(client)
    dialog._ip.setText("camera.local")
    dialog._user.setText("test")
    dialog._password.setText("fake@password#1")
    dialog._path.setText("/stream?token=private")
    uri = dialog._build_uri()
    assert "fake%40password%231" in uri
    assert "private" not in dialog._preview.text()
    assert "password" not in dialog._preview.text()
    cid = client.addCamera(uri, "")
    cfg = client.getCameraConfig(cid)
    assert cfg["source"]["address"] == uri
    assert cfg["name"] == client.get_camera(cid).display_name == "rtsp://camera.local:554/stream"
    panel.set_camera(cid)
    assert panel._address.toolTip() == cfg["name"]
    legacy = "rtsp://user:old@password@camera.local:554/stream?key=private"
    assert _sanitize(legacy) == cfg["name"]
    model = LogListModel()
    model.appendRow("INFO", "test", f"open {legacy} and {uri}", "12")
    text = model.dump_text()
    assert "password" not in text and "private" not in text
    assert text.count("camera.local") == 2
    panel.deleteLater()
    dialog.deleteLater()


def test_face_suggestions_and_deleted_callbacks(qtapp, tmp_path):
    from autoptz.config.models import IdentityRecord
    from autoptz.ui.widgets.people_panel import PeoplePanel

    client, _, panel = _panel_with_camera(tmp_path)
    people = PeoplePanel(client)
    people._suggest_faces.click()
    assert not client.features()["suggest_faces"] and client.features()["face_recognition"]
    rec = IdentityRecord(name="Example")
    client._on_identity_main(rec)
    client.deleteIdentity(rec.id)
    client._on_identity_main(rec)
    assert client.identityModel.rowCount() == 0
    panel.deleteLater()
    people.deleteLater()


def test_fixed_camera_defaults_and_tracking_dependencies(qtapp, tmp_path):
    client, _, panel = _panel_with_camera(tmp_path)
    cid = client.addCamera("usb://1", "Built-in", "fixed", "Built-in")
    panel.set_camera(cid)
    assert panel._center_stage.isChecked()
    assert panel._zoom_limit.currentData() == 1.5
    assert panel._motor_section.isHidden()
    client.setFeatureEnabled("tracking", False)
    assert not panel._track_btn.isEnabled()
    assert "Follow a person" in panel._track_state.toolTip()
    client.setFeatureEnabled("tracking", True)
    assert panel._track_btn.isEnabled()
    panel._ptz_only.click()
    panel._push()
    panel.set_camera(cid)
    assert panel._ptz_only.isChecked()
    panel.deleteLater()


def test_mac_setup_action_tracks_delivery(qtapp, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from autoptz.ui.widgets import properties_panel

    monkeypatch.setattr(properties_panel, "sys", SimpleNamespace(platform="darwin"))
    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._native_out.setChecked(True)
    panel._refresh_route(SimpleNamespace(native_camera_state="Sending", native_camera_fps=29.94))
    assert "29.9 fps" in panel._native_status.text()
    assert panel._setup_webcams.isHidden()
    panel._native_out.setChecked(False)
    assert panel._setup_webcams.isHidden() and panel._native_status.isHidden()
    panel._setup_webcams.request = lambda command: "working"
    panel._setup_webcams.state = "missing"
    panel._native_out.setChecked(True)
    assert not panel._setup_webcams.isHidden()
    panel._setup_webcams.click()
    assert panel._setup_webcams.isHidden()
    panel._setup_webcams.timer.stop()
    panel.deleteLater()


def test_hybrid_edits_both_zones_without_switching_modes(qtapp, tmp_path):
    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._center_stage.setChecked(True)
    panel._hybrid.setChecked(True)
    assert not panel._zone_editor.isHidden()
    panel._guide_w.setValue(27)
    panel._zone_editor.setCurrentIndex(1)
    panel._guide_w.setValue(9)
    assert "crop" in panel._zone.text().lower()
    panel._zone_editor.setCurrentIndex(0)
    assert panel._guide_w.value() == 27
    panel._push()
    cfg = client.getCameraConfig(cid)["ptz"]
    assert cfg["hybrid_framing"] and cfg["safe_zone_w"] == 0.27 and cfg["crop_zone_w"] == 0.09
    assert panel._zoom_limit.findData(1) == -1
    client.updateCameraConfigPatch(cid, {"ptz": {"digital_max_zoom": 1}})
    panel.set_camera(cid)
    assert panel._zone_editor.isHidden() and panel._zone_mode
    panel.deleteLater()


def test_pose_reason_preserves_choice(qtapp, tmp_path, monkeypatch):
    client, cid, panel = _panel_with_camera(tmp_path)
    monkeypatch.setattr(client, "features", lambda: {"pose": False})
    panel.set_camera(cid)
    assert panel._ignore_arms.isChecked() and not panel._ignore_arms.isEnabled()
    assert "Body framing" in panel._pose_hint.text()
    monkeypatch.setattr(client, "features", lambda: {"pose": True})
    panel._update_effective_detection()
    assert panel._ignore_arms.isEnabled() and panel._ignore_arms.isChecked()
    panel.deleteLater()


def test_portuguese_hybrid_saves_protocol_ids(qtapp, tmp_path):
    from PySide6.QtCore import QTranslator

    from autoptz.ui import i18n

    translator = QTranslator()
    assert translator.load(str(i18n.catalogue_path("pt_BR")))
    qtapp.installTranslator(translator)
    try:
        client, cid, panel = _panel_with_camera(tmp_path)
        panel.set_camera(cid)
        assert panel._hybrid.text() == "Híbrido"
        panel._backend.setCurrentIndex(panel._backend.findData("visca_direct"))
        panel._visca_transport.setCurrentText("UDP")
        panel._hybrid.click()
        panel._push()
        panel.set_camera(cid)
        assert panel._backend.currentData() == "visca_direct"
        assert panel._visca_transport.currentData() == "udp"
        assert client.getCameraConfig(cid)["ptz"]["hybrid_framing"]
        panel.deleteLater()
    finally:
        qtapp.removeTranslator(translator)


def test_first_probe_selects_crop_once_and_keeps_explicit_choices(qtapp, tmp_path):
    from autoptz.engine.runtime.messages import PTZState, TelemetryMsg

    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)

    def report(state):
        client._on_telemetry_main(TelemetryMsg(camera_id=cid, seq=1, ptz=state))

    report(PTZState())
    assert client.getCameraConfig(cid)["ptz"]["discover_framing"]
    report(PTZState(discovery_failed=True))
    assert panel._center_stage.isChecked()
    assert client.getCameraConfig(cid)["ptz"]["backend"] == "digital"
    panel._ptz_only.click()
    panel._push()
    report(PTZState(discovery_failed=True))
    assert client.getCameraConfig(cid)["ptz"]["backend"] == "auto"
    cid = client.addCamera("ndi://Studio", "NDI")
    report(PTZState(backend="ndi"))
    assert not client.getCameraConfig(cid)["ptz"]["discover_framing"]
    report(PTZState(discovery_failed=True))
    assert client.getCameraConfig(cid)["ptz"]["backend"] == "auto"
    panel.deleteLater()


def test_reset_preserves_connections_and_outputs(qtapp, tmp_path):
    from autoptz.ui.widgets.dialogs.setup_guide import reset_tracking

    client, cid, panel = _panel_with_camera(tmp_path)
    client.setSetting("experimental_features", {"test": "1"})
    client.updateCameraConfigPatch(
        cid,
        {
            "source": {"username": "camera", "password": "secret"},
            "tracking": {"detect_interval": 9},
            "ptz": {
                "address": "192.0.2.1",
                "backend": "visca_ip",
                "visca_transport": "udp",
                "ndi_out": True,
                "soft_limits": {"pan_min": -0.3},
                "shot_x": 0.25,
            },
        },
    )
    before = client.getCameraConfig(cid)
    reset_tracking(client)
    after = client.getCameraConfig(cid)
    assert after["source"] == before["source"]
    for key in ("address", "backend", "visca_transport", "ndi_out", "soft_limits"):
        assert after["ptz"][key] == before["ptz"][key]
    assert after["ptz"]["shot_x"] == 0.5 and after["tracking"]["detect_interval"] == 1
    assert client.getSetting("experimental_features") == {}
    panel.deleteLater()


def test_current_zoom_accounts_for_sensor_aspect():
    from types import SimpleNamespace

    from autoptz.ui.widgets.live_status import crop_zoom

    assert crop_zoom(None) == "—"
    tel = SimpleNamespace(width=640, height=480, digital_crop_rect=(0, 60, 640, 360))
    assert crop_zoom(tel) == "1.00×"
    tel.digital_crop_rect = (160, 150, 320, 180)
    assert crop_zoom(tel) == "2.00×"


def test_double_click_resets_current_zone_and_fps_cap(qtapp, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from autoptz.ui.widgets.camera_controls import ValueSlider

    client, cid, panel = _panel_with_camera(tmp_path)
    panel.set_camera(cid)
    panel._center_stage.setChecked(True)
    panel._hybrid.setChecked(True)

    def reset(widget):
        QTest.mouseDClick(widget, Qt.MouseButton.LeftButton, pos=widget.rect().center())

    for index, expected in [(0, (15, 22)), (1, (8, 8))]:
        panel._zone_editor.setCurrentIndex(index)
        panel._guide_w.setValue(33)
        panel._guide_h.setValue(41)
        reset(panel._width_field.findChild(ValueSlider))
        reset(panel._zone_height_field.findChild(ValueSlider))
        assert (panel._guide_w.value(), panel._guide_h.value()) == expected
    panel._headroom.setValue(29)
    reset(panel._head_field.findChild(ValueSlider))
    assert panel._headroom.value() == 11
    panel._fps.setMaximum(24)
    panel._fps.setValue(10)
    reset(panel._fps)
    assert panel._fps.value() == 24
    panel._push()
    ptz = client.getCameraConfig(cid)["ptz"]
    assert ptz["safe_zone_h"] == 0.22 and ptz["crop_zone_w"] == 0.08
    panel.deleteLater()


def test_mac_webcam_removal_changes_outputs_only_after_success(qtapp, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtWidgets import QMessageBox

    from autoptz.ui.widgets import properties_panel
    from autoptz.ui.widgets.webcam_setup import WebcamManager

    monkeypatch.setattr(properties_panel, "sys", SimpleNamespace(platform="darwin"))
    client, cid, panel = _panel_with_camera(tmp_path)
    other = client.addCamera("usb://4", "Other")
    for camera in (cid, other):
        client.updateCameraConfigPatch(
            camera, {"ptz": {"native_camera_out": True, "ndi_out": True}}
        )
    panel.set_camera(cid)
    setup = panel._setup_webcams
    calls = []

    def request(command):
        calls.append(command)
        return {1: "ready", 3: "working", 0: "removed"}[command]

    setup.request = request
    manager = WebcamManager(panel, panel)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Cancel)
    manager.remove.click()
    assert calls == [1]
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    manager.stop.click()
    assert calls == [1]
    assert not manager.stop.isEnabled()
    for camera in (cid, other):
        assert not client.getCameraConfig(camera)["ptz"]["native_camera_out"]
        client.updateCameraConfigPatch(camera, {"ptz": {"native_camera_out": True}})
    panel.set_camera(cid)
    manager.remove.click()
    assert calls == [1, 3] and not manager.remove.isEnabled()
    assert client.getCameraConfig(cid)["ptz"]["native_camera_out"]
    setup.query(0)
    assert not panel._native_out.isChecked()
    for camera in (cid, other):
        ptz = client.getCameraConfig(camera)["ptz"]
        assert not ptz["native_camera_out"] and ptz["ndi_out"]
    assert setup.state == "missing"
    panel.deleteLater()
