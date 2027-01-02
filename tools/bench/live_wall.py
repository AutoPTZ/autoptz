"""Exercise the actual Qt wall with isolated, local, looping demo cameras."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QMainWindow, QPushButton

from autoptz.benchmark.runner import _add_synthetic_camera
from autoptz.config.store import ConfigStore
from autoptz.engine.runtime.diagnostics import system_metrics
from autoptz.engine.supervisor import Supervisor
from autoptz.ui.engine_client import EngineClient
from autoptz.ui.frames import ShmFrameSource
from autoptz.ui.log_bridge import LogListModel, QtLogHandler
from autoptz.ui.mark_session import CLIP_LIBRARY
from autoptz.ui.theme import ThemeController
from autoptz.ui.widgets.camera_tile import CameraTile
from autoptz.ui.widgets.common import CollapsibleGroup
from autoptz.ui.widgets.main_window import MainWindow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, default=4)
    parser.add_argument(
        "--seconds", type=int, default=0, help="Close after this many seconds. Default stays open"
    )
    parser.add_argument(
        "--repeat-face",
        action="store_true",
        help="Use the same portrait clip on all synthetic tiles for load comparisons",
    )
    parser.add_argument("--cpu-only", action="store_true", help="Force ONNX Runtime CPU inference")
    parser.add_argument(
        "--essentials",
        action="store_true",
        help="Keep pose, disable face recognition and body matching",
    )
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument(
        "--guides",
        action="store_true",
        help="Compare Hybrid, Auto Crop and PTZ guides on one clip. No motor connection.",
    )
    parser.add_argument(
        "--minimized",
        action="store_true",
        help="Minimize the demo after startup for background tests",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Show Auto Crop and simulated Hybrid side by side on one recorded walk",
    )
    parser.add_argument(
        "--motor-delay",
        type=int,
        default=180,
        help="Simulated command delay in milliseconds for --compare",
    )
    parser.add_argument("--cycle", action="store_true", help="Restart the engine every 30 seconds")
    parser.add_argument(
        "--usb",
        action="append",
        default=[],
        metavar="NAME",
        help="Use this exact camera name in place of a clip. Repeat for more cameras.",
    )
    parser.add_argument(
        "--obs", action="store_true", help="Send the first tile to the local virtual camera"
    )
    parser.add_argument(
        "--webcams",
        action="store_true",
        help="Request a system webcam per tile. Local apps with camera access can read them.",
    )
    parser.add_argument("--preview", action="store_true", help="Open the first camera's clean shot")
    parser.add_argument(
        "--distant",
        action="store_true",
        help="Use confirmed lower-confidence BoT-SORT tracks on recorded crowd clips",
    )
    args = parser.parse_args(argv)
    if len(set(args.usb)) != len(args.usb) or len(args.usb) > args.cameras:
        parser.error("Choose distinct cameras, up to the requested tile count")
    if args.guides:
        if args.usb or args.compare or args.webcams or args.obs or args.distant:
            parser.error("--guides uses local clips and preview only")
        args.cameras = 3
    if args.compare:
        if args.usb or not 0 <= args.motor_delay <= 2000:
            parser.error("Comparison uses recorded video only and a motor delay of 0–2000 ms")
        args.cameras = 1
    if args.cameras < 1 or args.seconds < 0:
        parser.error("Choose at least one camera and a nonnegative duration")
    return args


def configure_timeout(window: QMainWindow, seconds: int) -> None:
    """Timed benchmarks stay cancellable when someone starts using the demo."""
    if not seconds:
        return
    button = QPushButton()
    window.statusBar().insertPermanentWidget(0, button)
    timer = QTimer(button)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setSingleShot(True)
    timer.timeout.connect(window.close)
    countdown = QTimer(button)

    def refresh():
        left = max(0, (timer.remainingTime() + 999) // 1000)
        button.setText(f"Closes in {left}s  ·  Keep open")

    def keep_open():
        timer.stop()
        countdown.stop()
        window.statusBar().removeWidget(button)
        button.deleteLater()

    button.clicked.connect(keep_open)
    countdown.timeout.connect(refresh)
    timer.start(seconds * 1000)
    countdown.start(1000)
    refresh()
    button.show()


def main() -> None:
    args = parse_args()
    devices = {}
    if args.usb:
        from autoptz.engine.discovery.usb import enumerate_cameras

        cameras = enumerate_cameras()
        for name in args.usb:
            matches = [c for c in cameras if c["name"] == name]
            if len(matches) != 1 or (args.obs and name == "OBS Virtual Camera"):
                raise SystemExit(f"Camera missing, ambiguous or feeding itself: {name}")
            devices[name] = matches[0]
    app = QApplication([])
    app.setApplicationName("AutoPTZ")
    with tempfile.TemporaryDirectory(prefix="autoptz-wall-") as tmp:
        store = ConfigStore(db_path=Path(tmp) / "demo.db", debounce_s=0)
        if args.cpu_only:
            store.set_setting("hardware", {"force_ep": "CPUExecutionProvider", "precision": "fp32"})
        client = EngineClient(store=store)
        if args.essentials:
            for key in ("face_recognition", "reid"):
                client.setFeatureEnabled(key, False)
        frames = ShmFrameSource()
        logs = LogListModel()
        handler = QtLogHandler(logs)
        handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)
        client.set_log_bridge(logs, handler)
        client.set_supervisor_factory(lambda c: Supervisor(c, store=store))
        client.providerAttachRequested.connect(
            lambda cid, shm, w, h: frames.attach(cid, shm, h, w), Qt.ConnectionType.QueuedConnection
        )
        client.providerDetachRequested.connect(frames.detach, Qt.ConnectionType.QueuedConnection)
        ids = []
        assets = Path(__file__).resolve().parents[2] / "autoptz" / "assets"
        if args.compare:
            from tools.bench.framing_comparison import compare

            path = Path(tmp) / "comparison.mp4"
            print(json.dumps(compare(path, args.motor_delay)), flush=True)
            cid = _add_synthetic_camera(
                client, 0, width=1280, height=720, address=str(path), native_fps=30
            )
            client.updateCameraConfigPatch(
                cid,
                {
                    "name": "Framing replay · simulated PTZ",
                    "ptz": {"backend": "digital", "vcam_out": args.obs, "digital_max_zoom": 1.0},
                },
            )
            ids.append(cid)
        for i in range(len(ids), args.cameras):
            if i < len(args.usb):
                cam = devices[args.usb[i]]
                cid = client.addCamera(
                    f"usb://{cam['index']}",
                    cam["name"],
                    cam["unique_id"] or "",
                    cam["source_label"],
                )
                client.updateCameraConfigPatch(
                    cid,
                    {
                        "ptz": {
                            "backend": "digital",
                            "vcam_out": args.obs and i == 0,
                            "digital_max_zoom": 1.5,
                            "framing_guide": True,
                        }
                    },
                )
                ids.append(cid)
                continue
            scene = ("faces", "crowd", "pedestrians", "cinematic_60")[(i - len(args.usb)) % 4]
            if args.guides or args.repeat_face:
                scene = "faces"
            clip = CLIP_LIBRARY[scene]
            if not (assets / clip.filename).is_file():
                raise SystemExit(f"Missing demo clip: {clip.filename}")
            cid = _add_synthetic_camera(
                client,
                i,
                width=1280,
                height=720,
                address=str(assets / clip.filename),
                native_fps=30,
            )
            if args.guides:
                client.updateCameraConfigPatch(
                    cid,
                    {
                        "name": ("Hybrid · motor preview", "Auto Crop", "PTZ · motor preview")[i],
                        "ptz": {
                            "backend": "digital" if i == 1 else "auto",
                            "hybrid_framing": i == 0,
                            "framing_guide": True,
                            "head_framing": True,
                            "headroom": 0.18,
                            "shot_x": 0.34,
                            "digital_max_zoom": 1.5,
                        },
                    },
                )
                ids.append(cid)
                continue
            client.updateCameraConfigPatch(
                cid,
                {
                    "tracking": {"distant_people": args.distant and scene == "crowd"},
                    "name": f"{i + 1:02}  {clip.label.split(' —')[0]}",
                    "ptz": {
                        "backend": "digital"
                        if scene == "faces" or (i == 0 and args.obs)
                        else "auto",
                        "vcam_out": args.obs and i == 0,
                        "digital_max_zoom": 1.5,
                    },
                },
            )
            ids.append(cid)
        if args.webcams:
            for cid in ids:
                client.updateCameraConfigPatch(cid, {"ptz": {"native_camera_out": True}})
        theme = ThemeController(app, client)
        window = MainWindow(client, logs, frames, theme, source_discovery_enabled=False)
        window.setWindowTitle("AutoPTZ  ·  Local demo  ·  Temporary settings")
        window.resize(1720, 855)
        window._docks["logs"].hide()
        window.show()
        if args.minimized:
            QTimer.singleShot(6000, window.showMinimized)
        signal.signal(signal.SIGTERM, lambda *_: window.close())
        window._wall.select_camera_exclusive(ids[0])
        window._on_camera_info_requested(ids[0])
        if args.compare or args.guides:
            for key in client.overlays():
                client.setOverlay(key, False)
        else:
            for group in window._properties.findChildren(CollapsibleGroup):
                section = "OUTPUTS" if args.webcams else "FRAMING + PTZ"
                if group._toggle.text() == section and not group._expanded:
                    group._toggle.click()
            client.setOverlay("pose", True)
        if args.guides:
            panel = window._properties
            for group in panel.findChildren(CollapsibleGroup):
                if (
                    group._toggle.text() in ("FRAMING ADJUSTMENTS", "FRAMING + PTZ")
                    and not group._expanded
                ):
                    group._toggle.click()
            QTimer.singleShot(
                500, window, lambda: panel._scroll.ensureWidgetVisible(panel._x_field)
            )
        client.startEngine()
        if args.preview:
            QTimer.singleShot(1500, window._properties._show_preview)
        start = time.monotonic()
        chosen: set[str] = set()
        timer = QTimer()

        def tick() -> None:
            if client._supervisor and client._supervisor.is_running:
                client._supervisor.tick()

        timer.timeout.connect(tick)
        timer.start(16)

        def sample() -> None:
            rows = []
            writes = {}
            for cid in ids:
                rec = client.cameraModel.get_record(cid)
                if rec is None:  # Camera removed during the interactive demo.
                    continue
                tel = rec.telemetry
                if tel is None or not client.engineRunning:
                    continue
                if args.webcams:
                    writes[cid] = tel.native_camera_writes
                if not args.compare and tel.streaming and cid not in chosen and tel.tracks:
                    target = max(tel.tracks, key=lambda t: t.bbox.y2 - t.bbox.y1)
                    client.setTarget(cid, target.track_id)
                    client.enableTracking(cid, True)
                    chosen.add(cid)
                rows.append(
                    [
                        round(tel.fps, 1),
                        round(tel.tracking_fps, 1),
                        round(tel.detector_fps, 1),
                        round(tel.tracking_age_ms, 1),
                        len(tel.tracks),
                        sum(t.is_target for t in tel.tracks),
                        round(tel.face_ms, 1),
                        tel.ptz.backend,
                        tel.quality_state.detector_model,
                        round(tel.face_wait_ms, 1),
                        round(tel.face_fps, 1),
                        round(tel.virtual_camera_fps, 1),
                        tel.virtual_camera_state,
                        tel.frames_dropped_est,
                        next((t.track_id for t in tel.tracks if t.is_target), None),
                        tel.width,
                        tel.height,
                        tel.ep,
                        round(tel.pose_ms, 2),
                        next((t.aim_source for t in tel.tracks if t.is_target), ""),
                    ]
                )
            print(
                json.dumps(
                    {
                        "sec": round(time.monotonic() - start, 1),
                        "pid": os.getpid(),
                        "minimized": window.isMinimized(),
                        "webcam_writes": writes,
                        "running": client.engineRunning,
                        "mem": system_metrics()["app_rss_mb"],
                        "cameras": rows,
                        "temporary_bytes": sum(
                            p.stat().st_size for p in Path(tmp).glob("demo.db*") if p.is_file()
                        ),
                        "webcams": [
                            rec.telemetry.native_camera_state
                            for cid in ids
                            if args.webcams
                            and (rec := client.cameraModel.get_record(cid))
                            and rec.telemetry
                        ],
                        "overlays": [
                            round(t.overlay_ms, 3) for t in window.findChildren(CameraTile)
                        ],
                    }
                ),
                flush=True,
            )

        sampler = QTimer()
        sampler.timeout.connect(sample)
        sampler.start(2000)

        def restart() -> None:
            client.stopEngine()
            chosen.clear()
            sample()
            QTimer.singleShot(1500, client.startEngine)

        cycle = QTimer()
        if args.cycle:
            cycle.timeout.connect(restart)
            cycle.start(30000)
        if args.snapshot:
            snapshot_ms = 24000 if not args.seconds else min(24000, args.seconds * 800)

            def snapshot():
                window.grab().save(str(args.snapshot))
                shot = window._properties._preview
                if shot and shot.isVisible():
                    shot.grab().save(str(args.snapshot.with_stem(args.snapshot.stem + "-clean")))

            QTimer.singleShot(snapshot_ms, snapshot)
        configure_timeout(window, args.seconds)
        try:
            app.exec()
        finally:
            timer.stop()
            sampler.stop()
            cycle.stop()
            client.stopEngine()
            frames.detach_all()
            logging.getLogger().removeHandler(handler)
            store.close()


if __name__ == "__main__":
    main()
