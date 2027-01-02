"""Contracts that protect shared inference, tracking and output cadence."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from autoptz.config.models import CameraConfig
from autoptz.engine.camera_worker import CameraWorker, _advance_gate, _push_due
from autoptz.engine.pipeline.detect import _letterbox
from autoptz.engine.pipeline.pool import _LockedFace
from autoptz.engine.pipeline.reid import BodyReID
from autoptz.engine.pipeline.transcode_cache import TranscodeCache
from autoptz.engine.runtime.messages import BBox, TelemetryMsg, TrackInfo
from autoptz.ui.telemetry_recorder import TelemetryRecorder
from autoptz.ui.widgets.live_status import transport_label


def worker() -> CameraWorker:
    return CameraWorker("one", CameraConfig(name="One"), lambda _: None)


def test_optimized_input_is_pixel_identical_and_contiguous():
    frame = np.random.default_rng(42).integers(256, size=(70, 123, 3), dtype=np.uint8)
    img, scale = _letterbox(frame, 64)
    canvas = np.full((64, 64, 3), 114, np.uint8)
    canvas[14:50] = cv2.resize(frame, (64, 36))
    expected = (canvas[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    assert img.flags.c_contiguous and scale.pad_y == 14
    np.testing.assert_array_equal(img, expected)


def test_output_tracks_30fps_with_jitter_and_caps_fast_inputs():
    for fps in (30, 60, 120):
        last = 0.0
        sent = 0
        for tick in range(fps * 10):
            now = 10 + tick / fps + (0.0008 if tick % 2 else -0.0008)
            if _push_due(now, last, 1 / 30):
                last = _advance_gate(now, last, 1 / 30)
                sent += 1
        assert 299 <= sent <= 301
    assert _advance_gate(40, 10, 1 / 30) == 40


def test_shared_face_uses_latest_pair_without_blocking_target_changes():
    camera = worker()
    waiting, entered, finish = threading.Event(), threading.Event(), threading.Event()
    seen, commits = [], []

    def detect(frame):
        seen.append(int(frame[0, 0, 0]))
        entered.set()
        finish.wait(2)
        return [object()]

    lock = threading.Lock()

    class Gate(_LockedFace):
        def inference_turn(self):
            waiting.set()
            return super().inference_turn()

    camera._face = SimpleNamespace(
        recognizer=Gate(SimpleNamespace(available=True, detect=detect), lock)
    )
    camera._commit_faces = lambda *args: commits.append(args[-1])
    frame = np.zeros((10, 10, 3), np.uint8)
    tracks = [TrackInfo(track_id=1, bbox=BBox(x1=0, y1=0, x2=8, y2=8))]
    thread = threading.Thread(target=camera._maybe_identify, args=(frame, tracks, time.monotonic()))
    camera._appearance_thread = thread
    with lock:
        thread.start()
        assert waiting.wait(1)
        camera._publish_appearance_input(frame + 1, tracks, time.monotonic(), 12)
    try:
        assert entered.wait(1)
        assert camera._appearance_lock.acquire(timeout=0.1)
        camera._appearance_lock.release()
    finally:
        finish.set()
        thread.join(2)
    assert seen == [1] and commits == [12]


def test_reid_shares_network_without_target_state():
    shared = BodyReID(_backend=object())
    a, b = (shared.new_matcher(0.7, 0.45) for _ in range(2))
    a.set_target(np.array([1.0, 0.0]))
    assert a.locked and not b.locked and not shared.locked
    assert a._backend is b._backend and a._embed_lock is b._embed_lock


def test_ndi_send_cannot_stall_local_output_or_close_mid_write():
    camera = worker()
    camera.config = CameraConfig(name="One", ptz={"vcam_out": True, "ndi_out": True})
    frame = np.zeros((4, 4, 3), np.uint8)
    entered, release, closed, local = (threading.Event() for _ in range(4))
    camera._ndi = SimpleNamespace(
        send_bgr=lambda f: (entered.set(), release.wait(2)), close=closed.set
    )
    camera._active_ndi_name = camera._ndi_output_name()
    camera._vcam = SimpleNamespace(send_bgr=lambda f: local.set(), close=lambda: None)
    try:
        camera._push_frame(frame)
        assert entered.wait(1) and local.wait(1)
        local.clear()
        camera.config = CameraConfig(name="One", ptz={"vcam_out": True})
        camera._last_vcam_push_t = 0.0
        camera._push_frame(frame)
        assert local.wait(1) and not closed.is_set()
    finally:
        release.set()
        camera.stop()
    assert closed.is_set() and not camera._output_senders


def test_network_ptz_status_never_uses_position_query():
    camera = worker()
    calls = []
    camera._ptz_backend = SimpleNamespace(
        transport="visca_ip", position_requires_io=True, get_position=lambda: calls.append(1)
    )
    status = camera._ptz_state()
    assert not calls and status.backend == "visca_ip"
    assert (
        transport_label("auto", SimpleNamespace(ptz=status)) == "Auto → VISCA IP · Traditional TCP"
    )


def test_transcode_eviction_skips_builds_and_telemetry_cap_preserves_old_data(tmp_path):
    cache = TranscodeCache(tmp_path)
    old, active, building = [tmp_path / n for n in ("old.mp4", "active.mp4", "new.tmp.mp4")]
    for path in old, active, building:
        path.write_bytes(b"012345")
    cache.cleanup(max_total_bytes=5, protect=active)
    assert active.exists() and building.exists() and not old.exists()
    out = tmp_path / "capture.jsonl"
    out.write_bytes(b"keep\n")
    recorder = TelemetryRecorder(str(out), max_bytes=10)
    recorder(TelemetryMsg(camera_id="camera", seq=1))
    recorder.close()
    assert out.read_bytes() == b"keep\n"


def test_download_only_releases_own_new_archive(monkeypatch, tmp_path):
    from autoptz.engine.runtime.models import ModelManager

    model = ModelManager(cache_dir=tmp_path)
    pack = tmp_path / "insightface" / "models" / "buffalo_l"
    archive = pack.with_suffix(".zip")

    def fake_ensure(**_):
        pack.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            archive.write_bytes(b"download")
        for name in ("det_10g.onnx", "w600k_r50.onnx"):
            (pack / name).write_bytes(b"model")

    monkeypatch.delenv("AUTOPTZ_FACE_MODEL", raising=False)
    monkeypatch.setattr("autoptz.engine.pipeline.identify.ensure_face_model", fake_ensure)
    assert model.ensure_face_pack()[0]["state"] == "downloaded"
    assert not archive.exists()
    archive.write_bytes(b"already present")
    model.ensure_face_pack()
    assert archive.read_bytes() == b"already present"


def test_digital_headroom_and_zoom_limit():
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    camera = worker()
    camera.config = CameraConfig(name="One", ptz={"digital_max_zoom": 1.5})
    camera._ptz_backend = DigitalPTZBackend()
    camera._target_track_id = 1
    camera._tracking_enabled = True
    camera._last_tracks = [
        TrackInfo(
            track_id=1,
            bbox=BBox(x1=450, y1=100, x2=750, y2=600),
            aim_x=600,
            aim_y=405,
            is_target=True,
        )
    ]
    camera._framed_output(np.zeros((720, 1280, 3), np.uint8))
    _, y, _, h = camera._last_digital_crop_rect
    assert y <= 100 and h >= 480


def test_hybrid_keeps_full_sensor_for_tracking_and_holds_motor_inside_zone():
    from autoptz.engine.composition import motor_error, placement
    from autoptz.engine.ptz.controller import PTZController
    from autoptz.engine.ptz.virtual import VirtualPTZBackend

    camera = worker()
    camera.config = CameraConfig(
        name="One",
        ptz={
            "backend": "visca_usb",
            "hybrid_framing": True,
            "digital_auto_zoom": False,
            "digital_max_zoom": 1.5,
        },
    )
    cfg = camera.config.ptz
    camera._ptz_backend = VirtualPTZBackend()
    camera._target_track_id = 1
    camera._tracking_enabled = True
    camera._last_tracks = [
        TrackInfo(
            track_id=1,
            bbox=BBox(x1=510, y1=250, x2=770, y2=550),
            aim_x=640,
            aim_y=302,
            is_target=True,
        )
    ]
    frame = np.zeros((720, 1280, 3), np.uint8)
    camera._framed_output(frame)
    x, y, w, h = camera._last_digital_crop_rect
    assert h == 480 and abs(x + w / 2 - 640) <= 1
    _, dy = placement(cfg, "upper_body")
    assert abs((302 - y) / h - dy) < 0.003
    err = motor_error((0, 1 - 2 * 302 / 720), cfg, "upper_body", h / 720, 250 / 720, 0.1)
    assert abs(err[1]) < 0.003
    ctrl = PTZController(camera._ptz_backend, cfg)
    for i in range(12):
        assert ctrl.step((0.02 * (-1) ** i, err[1]), (0, 0), 0.4, True, t=1 + i / 30) == (0, 0, 0)
    for i in range(24):
        command = ctrl.step((0.55, 0), (0, 0), 0.4, True, t=2 + i / 30)
    assert command[0] > 0 and command[2] == 0
    assert ctrl.step((0, 0), (0, 0), 0, False, t=3) == (0, 0, 0)


def test_missing_pose_does_not_retry_twice_or_reset_good_torso():
    cam = worker()
    calls = []
    cam._pose = SimpleNamespace(available=True, estimate=lambda *_: calls.append(1))
    cam._pose_probed = True
    frame = np.zeros((200, 200, 3), np.uint8)
    t = TrackInfo(track_id=1, bbox=BBox(x1=50, y1=10, x2=120, y2=190), is_target=True)
    cam._pose_aim(t, frame, 2.0)
    cam._last_good_kps_track_id = 1
    cam._pose_aim(t, frame, 2.0)
    cam._pose_aim(t, frame, 2.03)
    assert len(calls) == 1 and cam._last_good_kps_track_id == 1
    cam._pose_aim(t.model_copy(update={"track_id": 2}), frame, 2.04)
    assert len(calls) == 2 and cam._last_good_kps_track_id is None


def test_direct_visca_keeps_saved_camera_and_uses_raw_port(monkeypatch):
    from autoptz.engine.ptz import factory, visca_ip

    calls = []
    monkeypatch.setattr(
        visca_ip, "DirectViscaBackend", lambda *a, transport: calls.append((*a, transport))
    )
    cfg = CameraConfig(name="A", ptz={"backend": "visca_direct", "address": "camera.local"})
    factory.build_backend(cfg.ptz)
    assert calls == [("camera.local", 5678, "tcp")]


def test_bytetrack_releases_expired_objects_without_losing_pending_subtractions():
    from autoptz.engine.pipeline.track import Tracker

    impl = SimpleNamespace(
        removed_stracks=[SimpleNamespace(id=i) for i in range(200)],
        lost_stracks=[SimpleNamespace(id=196), SimpleNamespace(id=6)],
        update=lambda *_: np.empty((0, 8)),
    )
    tracker = Tracker("bytetrack", _impl=impl)
    tracker.update([], np.zeros((40, 40, 3), np.uint8))
    assert [t.id for t in impl.removed_stracks] == [6, 196]


def test_crop_response_is_independent_of_preview_rate():
    from autoptz.engine.pipeline.digital_framer import DigitalFramer

    shots = []
    for hz in (20, 30, 60):
        f = DigitalFramer(deadzone=0, size_deadband=0)
        f.begin_frame(0)
        f.frame_for((225, 300, 375, 500), 1280, 720)
        for i in range(1, hz // 5 + 1):
            f.begin_frame(i / hz)
            rect = f.frame_for((725, 250, 900, 590), 1280, 720)
        shots.append(rect)
    np.testing.assert_allclose(shots[0], shots[1], atol=1)
    np.testing.assert_allclose(shots[1], shots[2], atol=1)


def test_saved_headroom_matches_motor_and_digital_output():
    from autoptz.engine.composition import motor_error
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    cam = worker()
    cam.config = CameraConfig(
        name="A",
        ptz={
            "backend": "digital",
            "head_framing": True,
            "headroom": 0.12,
            "digital_max_zoom": 1.5,
            "digital_auto_zoom": False,
        },
    )
    cam._tracking_enabled = True
    cam._target_track_id = 3
    cam._ptz_backend = DigitalPTZBackend()
    cam._last_tracks = [
        TrackInfo(
            track_id=3,
            bbox=BBox(x1=520, y1=160, x2=760, y2=605),
            aim_x=640,
            aim_y=347,
            is_target=True,
        )
    ]
    cam._framed_output(np.zeros((720, 1280, 3), np.uint8))
    _, top, _, height = cam._last_digital_crop_rect
    assert abs((160 - top) / height - 0.12) < 0.002
    cfg = cam.config.ptz.model_copy(update={"backend": "visca_direct"})
    assert abs(motor_error((0.1, 0.15), cfg, "upper_body", 1, 0.12, 0.1)[1]) < 1e-6
    assert motor_error((0.1, 0.15), cfg, "upper_body", 1, 0.06, 0.1)[1] > 0


def test_hybrid_motion_replay_holds_composition_through_motor_delay():
    from tools.bench.framing_replay import replay

    for delay in (0.08, 0.18, 0.3):
        raw = replay(False, delay)
        hybrid = replay(True, delay)
        assert hybrid["clipped"] == 0
        assert hybrid["p95_offset_pct"] < raw["p95_offset_pct"]
        assert hybrid["travel_deg"] <= raw["travel_deg"] + 0.01


def test_usb_serial_loopback_move_and_stop():
    import os
    import select

    import pytest

    if not hasattr(os, "openpty"):
        pytest.skip("Requires a pseudo-terminal")
    pytest.importorskip("serial")
    from autoptz.config.models import PTZConfig
    from autoptz.engine.ptz.base import (
        visca_pantilt_cmd,
        visca_stop_cmd,
        visca_zoom_cmd,
        visca_zoom_stop_cmd,
    )
    from autoptz.engine.ptz.factory import build_backend

    master, slave = os.openpty()
    try:
        backend = build_backend(
            PTZConfig(backend="visca_usb", address=os.ttyname(slave), baud=115200)
        )
        assert backend is not None
        try:
            backend.move_velocity(0.3, -0.2, 0.1)
            backend.stop()
            want = (
                visca_pantilt_cmd(0.3, -0.2)
                + visca_zoom_cmd(0.1)
                + visca_stop_cmd()
                + visca_zoom_stop_cmd()
            )
            data = b""
            while len(data) < len(want) and select.select([master], [], [], 0.5)[0]:
                data += os.read(master, 128)
            assert data == want
        finally:
            backend.close()
    finally:
        os.close(master)
        os.close(slave)


def test_browser_sink_separate_local_frames_and_no_idle_encoding():
    import secrets
    from urllib.request import urlopen

    from autoptz.engine.pipeline.obs_browser import BrowserSink, browser_url

    sinks = [BrowserSink(secrets.token_hex(16), 96, 64) for _ in range(2)]
    streams = []
    try:
        assert sinks[0].port != sinks[1].port
        for sink in sinks:
            assert sink.server.server_address[0] == "127.0.0.1"
            sink.send_bgr(None)
            assert sink.jpeg is None
            base = browser_url(sink.key, sink.port)
            with urlopen(base, timeout=2) as page:
                assert b'<img src="video"' in page.read()
            streams.append(urlopen(base + "video", timeout=2))
        for sink, stream, value in zip(sinks, streams, (30, 200), strict=True):
            deadline = time.monotonic() + 1
            while not sink.viewers and time.monotonic() < deadline:
                time.sleep(0.01)
            sink.send_bgr(np.full((64, 96, 3), value, np.uint8))
            assert stream.readline().strip() == b"--frame"
            assert b"image/jpeg" in stream.readline()
            size = int(stream.readline().split(b":")[1])
            assert not stream.readline().strip()
            actual = cv2.imdecode(np.frombuffer(stream.read(size), np.uint8), cv2.IMREAD_COLOR)
            assert abs(actual.mean() - value) < 2
    finally:
        for stream in streams:
            stream.close()
        for sink in sinks:
            sink.close()
            assert not sink.thread.is_alive()


def test_direct_is_a_raw_tcp_preset_even_after_using_udp(monkeypatch):
    from autoptz.engine.ptz import factory, visca_ip

    monkeypatch.setattr(visca_ip.ViscaIPBackend, "_open", lambda self: None)
    cfg = CameraConfig(
        name="Test",
        ptz={"backend": "visca_direct", "address": "camera.local:6000", "visca_transport": "udp"},
    )
    direct = factory.build_backend(cfg.ptz)
    assert direct.network_transport == "tcp" and direct._port == 6000
    assert direct._mode == "raw" and not direct.caps.query_position
    assert "IP" in transport_label("visca_direct", None)
    regular = factory.build_backend(cfg.ptz.model_copy(update={"backend": "visca_ip"}))
    assert regular.network_transport == "udp" and regular.caps.query_position


def test_four_times_is_a_ceiling_when_subject_approaches():
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    cam = worker()
    cam.config = CameraConfig(name="A", ptz={"backend": "digital", "digital_max_zoom": 4})
    cam._ptz_backend = DigitalPTZBackend()
    cam._tracking_enabled = True
    cam._target_track_id = 1
    frame = np.zeros((720, 1280, 3), np.uint8)
    for tick in range(120):
        top, bottom = (300, 360) if tick < 20 else (8, 718)
        cam._last_tracks = [
            TrackInfo(
                track_id=1,
                bbox=BBox(x1=470, y1=top, x2=810, y2=bottom),
                aim_x=640,
                aim_y=top + 25,
                is_target=True,
            )
        ]
        cam._framed_output(frame, now=tick / 30)
        _, y, _, h = cam._last_digital_crop_rect
        assert y <= top and h >= 180
        if tick == 19:
            assert h < 300
        if tick >= 20:
            assert y + h >= 363
    assert h >= 690


def test_desk_shots_size_from_visible_landmarks_not_estimated_legs():
    from autoptz.engine.pipeline.framing import Keypoint
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    frame = np.zeros((1080, 1920, 3), np.uint8)
    heights = []
    for shot in ("face", "head_shoulders", "upper_body", "full_body"):
        cam = worker()
        cam.config = CameraConfig(
            name="Desk",
            tracking={"framing": shot},
            ptz={
                "backend": "digital",
                "digital_max_zoom": 6,
                "head_framing": True,
                "headroom": 0.11,
            },
        )
        cam._ptz_backend = DigitalPTZBackend()
        cam._tracking_enabled = True
        cam._target_track_id = 1
        cam._last_tracks = [
            TrackInfo(
                track_id=1,
                bbox=BBox(x1=420, y1=110, x2=1500, y2=1080),
                aim_x=960,
                aim_y=550,
                is_target=True,
            )
        ]
        pose = [Keypoint(0, 0, 0)] * 17
        pose[0] = Keypoint(960, 340, 0.9)
        pose[5:7] = [Keypoint(610, 540, 0.9), Keypoint(1310, 540, 0.9)]
        cam._note_good_kps(pose, 1, time.monotonic())
        cam._framed_output(frame)
        _, y, _, h = cam._last_digital_crop_rect
        assert y <= 110 and y + h >= 540
        heights.append(h)
    assert heights[0] < heights[1] < heights[2] < heights[3] == 1080


def test_full_body_uses_visible_extent_even_when_legs_are_off_camera():
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    cam = worker()
    cam.config = CameraConfig(
        name="USB",
        tracking={"framing": "full_body"},
        ptz={"backend": "digital", "head_framing": True, "headroom": 0.11, "digital_max_zoom": 6},
    )
    cam._ptz_backend = DigitalPTZBackend()
    cam._tracking_enabled = True
    cam._target_track_id = 1
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cam._torso_stable_box = lambda tid: (600, 580, 1100, 1800)
    for top, bottom in [(598, 1075), (150, 1070), (10, 1078)]:
        cam._last_tracks = [
            TrackInfo(
                track_id=1,
                bbox=BBox(x1=600, y1=top, x2=1100, y2=bottom),
                aim_x=850,
                aim_y=800,
                is_target=True,
            )
        ]
        cam._framed_output(frame)
        _, y, _, height = cam._last_digital_crop_rect
        assert y <= top and y + height >= bottom
        if top == 598:
            assert 1.7 < 1080 / height < 2.1


def test_full_body_does_not_punch_in_on_bottom_edge_fragment():
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    cam = worker()
    cam.config = CameraConfig(
        name="USB",
        tracking={"framing": "full_body"},
        ptz={"backend": "digital", "digital_max_zoom": 4},
    )
    cam._ptz_backend = DigitalPTZBackend()
    cam._tracking_enabled = True
    cam._target_track_id = 1
    cam._last_tracks = [
        TrackInfo(track_id=1, bbox=BBox(x1=600, y1=858, x2=1100, y2=1079), is_target=True)
    ]
    cam._framed_output(np.zeros((1080, 1920, 3), np.uint8))
    assert cam._last_digital_crop_rect == (0, 0, 1920, 1080)


def test_seated_full_body_ignores_raised_hands_without_visible_hips():
    from autoptz.engine.pipeline.framing import Keypoint
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    cam = worker()
    cam.config = CameraConfig(
        name="USB",
        tracking={"framing": "full_body"},
        ptz={"backend": "digital", "head_framing": True, "headroom": 0.11, "digital_max_zoom": 4},
    )
    cam._ptz_backend = DigitalPTZBackend()
    cam._tracking_enabled = True
    cam._target_track_id = 1
    frame = np.zeros((1080, 1920, 3), np.uint8)
    pose = [Keypoint(0, 0, 0)] * 17
    pose[0] = Keypoint(960, 745, 0.95)
    pose[5:7] = [Keypoint(866, 820, 0.95), Keypoint(1054, 820, 0.95)]
    cam._ensure_pose = lambda: SimpleNamespace(available=True, estimate=lambda *_: pose)
    crops = []
    for tick in range(90):
        raised = 20 <= tick < 60
        top = 400 if raised else 674
        left = 210 if raised else 800
        pose[9] = Keypoint(left, top if raised else 960, 0.9)
        track = TrackInfo(
            track_id=1,
            bbox=BBox(x1=left, y1=top, x2=1120, y2=1074),
            aim_x=(left + 1120) / 2,
            aim_y=(top + 1074) / 2,
            is_target=True,
        )
        cam._last_tracks = [track]
        cam._pose_aim(track, frame, time.monotonic(), tracks=[track])
        cam._framed_output(frame, now=tick / 30)
        crops.append(cam._last_digital_crop_rect)
    assert crops[0][3] < 600
    assert np.ptp(crops, axis=0).max() <= 3
