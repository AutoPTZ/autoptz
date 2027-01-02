"""Output contracts independent of an installed camera extension."""

import sys
import threading
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from autoptz.config.models import CameraConfig, PTZConfig
from autoptz.engine.pipeline import mac_camera, native_camera
from autoptz.engine.pipeline.digital_framer import DigitalFramer
from autoptz.ui.widgets.live_status import motor_advice, native_status


def test_native_contract_and_advice():
    assert not PTZConfig().native_camera_out
    assert PTZConfig.model_validate({"native_camera_slot": 3}).native_camera_out
    assert not PTZConfig.model_validate({"native_camera_slot": 0}).native_camera_out
    assert native_status(None) == "Waiting for video"
    assert "Ethernet" not in motor_advice("visca_usb", "ndi")
    assert "limits" in motor_advice("visca_direct", "ndi")
    assert "serial" in motor_advice("auto", "usb")
    assert "NDI" in motor_advice("auto", "ndi")
    assert "unconfirmed" in motor_advice("visca_ip", "rtsp", True)


def test_native_uses_one_handle_and_backs_off(monkeypatch):
    events = []
    lib = SimpleNamespace(
        aptz_open_source=lambda uid, label, err: events.append((uid, label)) or 37,
        aptz_send=lambda handle, data, stride: events.append((handle, stride)) or 0,
        aptz_close=lambda handle: events.append(handle),
    )
    monkeypatch.setattr(mac_camera, "_bridge", lambda: lib)
    clock = [50.0]
    monkeypatch.setattr(mac_camera, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sink = mac_camera.MacCameraSink("abc", "Lobby")
    frame = np.zeros((720, 1280, 3), np.uint8)
    sink.send_bgr(frame)
    sink.send_bgr(frame)
    assert sink.state == "Waiting for a reader"
    assert events == [(sink._uid, sink._name), (37, 3840)]
    clock[0] += 1
    lib.aptz_send = lambda *a: 1
    sink.send_bgr(frame)
    assert sink.state == "Waiting for a reader"
    clock[0] += 0.04
    sink.send_bgr(frame)
    assert sink.state == "Sending"
    assert sink.writes.total == 2
    sink.close()
    sink.close()
    assert events == [(sink._uid, sink._name), (37, 3840), 37]


def test_native_letterboxes_without_stretching():
    image = native_camera._fit(np.full((480, 640, 3), 120, np.uint8))
    assert image.shape == (720, 1280, 3)
    assert not image[:, :160].any() and not image[:, 1120:].any()
    assert np.all(image[:, 160:1120] == 120)


def test_native_send_and_shutdown_run_off_capture(monkeypatch):
    from autoptz.engine import camera_worker

    entered, go = threading.Event(), threading.Event()
    closed = []
    seen = []

    class Sink:
        retry_at = 0

        def __init__(self, camera_id, name, device):
            self.settings = (name, device)

        def send_bgr(self, image):
            seen.append(threading.current_thread())
            entered.set()
            go.wait(2)

        def close(self):
            closed.append(threading.current_thread())

    monkeypatch.setattr(native_camera, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(mac_camera, "MacCameraSink", Sink)
    config = CameraConfig(name="Cam", ptz={"native_camera_out": True})
    worker = camera_worker.CameraWorker("cam", config, lambda m: None)
    try:
        frame = np.zeros((36, 64, 3), np.uint8)
        worker._push_frame(frame)
        assert entered.wait(1)
        worker.config = CameraConfig(name="Cam")
        worker._push_frame(frame)
        assert not closed
    finally:
        go.set()
        worker.stop()
    assert seen[0] != threading.current_thread() and closed[0] is seen[0]
    assert not worker._output_senders


def test_native_webcam_per_source_and_switch_persists(tmp_path):
    from PySide6.QtWidgets import QApplication

    from tests.test_properties_output import _panel_with_camera

    app = QApplication.instance() or QApplication([])
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        other = client.addCamera("usb://1", "B")
        panel.set_camera(cid)
        panel._hybrid.click()
        panel._push()
        assert panel._route.text() == "Preview only"
        panel._native_out.setChecked(True)
        panel._push()
        assert client.getCameraConfig(cid)["ptz"]["native_camera_out"]
        panel.set_camera(other)
        assert not panel._native_out.isChecked()
        panel._native_out.setChecked(True)
        panel._push()
        panel.set_camera(cid)
        assert panel._native_out.isChecked()
        for i in range(12):
            camera = client.addCamera(f"usb://{i + 2}", f"Camera {i}")
            client.updateCameraConfigPatch(camera, {"ptz": {"native_camera_out": True}})
        assert all(
            client.getCameraConfig(c)["ptz"]["native_camera_out"]
            for c in client.cameraModel.camera_ids()
        )
        panel._native_out.setChecked(False)
        panel._push()
        assert client.getCameraConfig(other)["ptz"]["native_camera_out"]
        assert not client.getCameraConfig(cid)["ptz"]["native_camera_out"]
        panel._route_button.click()
        app.processEvents()
        assert panel._outputs_group._expanded
    finally:
        panel.deleteLater()


def test_monitor_shares_wall_frame_and_expires(tmp_path):
    from PySide6.QtWidgets import QApplication

    from autoptz.engine.runtime.shm import ShmWriter
    from tests.test_properties_output import _panel_with_camera

    app = QApplication.instance() or QApplication([])
    client, cid, panel = _panel_with_camera(tmp_path)
    frames = panel._frames
    try:
        panel.set_camera(cid)
        with ShmWriter("ap" + uuid4().hex[:12], 36, 64) as writer:
            frames.attach(cid, writer.name, 36, 64)
            writer.push(np.full((36, 64, 3), 35, np.uint8))
            panel._preview_button.click()
            app.processEvents()
            assert frames.has_new_frame(cid)
            assert frames.latest_qimage(cid) is panel._preview._image
            assert not frames.has_new_frame(cid)
            writer.push(np.zeros((36, 64, 3), np.uint8), ts_ns=1)
            assert frames.monitor_qimage(cid) is None
            panel.set_camera("")
            assert not panel._preview._timer.isActive()
    finally:
        frames.detach_all()
        panel.deleteLater()


def test_zoom_does_not_introduce_vertical_motion_during_pan():
    f = DigitalFramer(out_aspect=16 / 9, deadzone=0)
    f._crop = (100, 175, 800, 450)
    f._step((440, 220, 640, 360))
    assert abs(f._crop[1] + f._crop[3] / 2 - 400) < 1e-8
    assert DigitalFramer().full_frame(640, 480) == (0, 60, 640, 360)


def test_lead_follows_time_across_preview_and_output_rates():
    def end(fps):
        f = DigitalFramer(lead=0.8, smooth=1, deadzone=0)
        for i in range(fps + 1):
            x = 560 + 300 * i / fps
            f.begin_frame(i / fps)
            f.frame_for((x, 150, x + 200, 450), 1920, 1080)
        return f._crop[0]

    assert abs(end(20) - end(30)) < 0.01


def test_source_identity_and_names():
    ids = {native_camera.source_uid(str(i)) for i in range(100)}
    assert len(ids) == 100
    assert all(uid.startswith("13B61FD0-") for uid in ids)
    a = native_camera.webcam_label("1", "Lobby")
    b = native_camera.webcam_label("2", "Lobby")
    assert a != b and native_camera.webcam_label("1", "Lobby") == a
    assert a[-6:] == native_camera.webcam_label("1", "Renamed")[-6:]
    assert "secret" not in native_camera.webcam_label("1", "rtsp://a:secret@camera.local/")
    assert len(native_camera._linux_name(native_camera.webcam_label("2", "🎙" * 40)).encode()) <= 31


def _drivers(monkeypatch, platform):
    events = []

    def camera(**kwargs):
        device = kwargs["device"]
        events.append((kwargs["backend"], device))
        return SimpleNamespace(
            send=lambda frame: events.append((device, frame.shape)),
            close=lambda: events.append(("closed", device)),
        )

    monkeypatch.setattr(native_camera, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setitem(
        sys.modules,
        "pyvirtualcam",
        SimpleNamespace(Camera=camera, PixelFormat=SimpleNamespace(BGR=1)),
    )
    return events


def test_linux_per_source_loopback_and_remove_only_own_device(monkeypatch):
    events = _drivers(monkeypatch, "linux")
    devices = {}

    def loop(*args):
        events.append(args)
        if args[0] == "add":
            device = f"/dev/video{len(devices) + 3}"
            devices[device] = args[2]
            return device
        devices.pop(args[1])

    monkeypatch.setattr(native_camera, "_loopback", loop)
    monkeypatch.setattr(native_camera, "_linux_label", devices.__getitem__)
    a, b = [native_camera.output_for(i, "Door", "") for i in ("one", "two")]
    try:
        for sink in (a, b):
            sink.send_bgr(np.zeros((720, 1280, 3), np.uint8))
            assert sink.state == "Sending"
        assert len(set(devices.values())) == 2
        assert ("v4l2loopback", "/dev/video3") in events
        devices["/dev/video4"] = "reused elsewhere"
    finally:
        a.close()
        b.close()
        b.close()
    assert devices == {"/dev/video4": "reused elsewhere"}
    assert events.count(("delete", "/dev/video3")) == 1


def test_windows_requires_independent_named_filters(monkeypatch):
    events = _drivers(monkeypatch, "win32")
    a, b, duplicate, missing = [
        native_camera.output_for(str(i), "Lobby", device)
        for i, device in enumerate(["Cam A", "Cam B", "cam a", ""])
    ]
    try:
        for sink in (a, b, duplicate, missing):
            sink.send_bgr(np.zeros((720, 1280, 3), np.uint8))
        assert ("unitycapture", "Cam A") in events and ("unitycapture", "Cam B") in events
        assert duplicate.state == "Device already in use"
        assert "name" in missing.state
        assert not any(e[0] == "obs" for e in events)
    finally:
        for sink in (a, b, duplicate, missing):
            sink.close()
    assert not native_camera._claimed


def test_windows_picker_uses_free_device_and_retains_choice(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from autoptz.ui.widgets import properties_panel
    from tests.test_properties_output import _panel_with_camera

    def query(key, path):
        return {"10}": "Door", "12}": "Stage"}.get(path[-3:], "")

    monkeypatch.setitem(
        sys.modules, "winreg", SimpleNamespace(HKEY_CLASSES_ROOT=0, QueryValue=query)
    )
    assert native_camera.unity_devices() == ["Door", "Stage"]
    monkeypatch.setattr(properties_panel, "sys", SimpleNamespace(platform="win32"))
    app = QApplication.instance() or QApplication([])
    client, cid, panel = _panel_with_camera(tmp_path)
    try:
        other = client.addCamera("usb://1", "B")
        for camera, device in ((cid, "Door"), (other, "Stage")):
            panel.set_camera(camera)
            panel._native_out.setChecked(True)
            panel._push()
            assert client.getCameraConfig(camera)["ptz"]["unity_device"] == device
        assert panel._unity.count() == 1
        panel._unity.setEditText("door")
        panel._push()
        assert client.getCameraConfig(other)["ptz"]["unity_device"] == ""
        panel.set_camera(cid)
        assert panel._unity.currentText() == "Door"
    finally:
        panel.close()
        app.processEvents()


def test_mac_activity_only_while_delivering(monkeypatch):
    events = []
    info = SimpleNamespace(
        beginActivityWithOptions_reason_=lambda options, reason: events.append(options) or 42,
        endActivity_=lambda token: events.append(("end", token)),
    )
    monkeypatch.setitem(
        sys.modules,
        "Foundation",
        SimpleNamespace(
            NSProcessInfo=SimpleNamespace(processInfo=lambda: info),
            NSActivityUserInitiatedAllowingIdleSystemSleep=1,
            NSActivityLatencyCritical=2,
        ),
    )
    sink = mac_camera.MacCameraSink("test", "Room")
    sink._handle = 1
    responses = iter([1, 1, 1, 0])
    sink._lib = SimpleNamespace(aptz_send=lambda *args: next(responses), aptz_close=lambda h: None)
    frame = np.zeros((720, 1280, 3), np.uint8)
    sink.send_bgr(frame)
    assert not events
    sink.send_bgr(frame)
    sink.send_bgr(frame)
    assert events == [3]
    sink._last -= 1
    sink.send_bgr(frame)
    sink.close()
    assert events == [3, ("end", 42)]


def test_write_rate_counts_intervals_and_discards_idle_time(monkeypatch):
    from autoptz.engine.pipeline import output_sender

    clock = [10.0]
    monkeypatch.setattr(output_sender, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    rate = output_sender.WriteRate()
    for index in range(31):
        clock[0] = 10 + index / 30
        rate.record()
    assert rate.fps == 30
    clock[0] = 13
    assert rate.fps == 0
    rate.record()
    assert rate.fps == 0
    assert rate.total == 32
