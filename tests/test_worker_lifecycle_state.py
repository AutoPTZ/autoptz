from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from autoptz.config.models import CameraConfig
from autoptz.engine.camera_worker import CameraWorker
from autoptz.engine.pipeline.inference_scheduler import InferenceResult
from autoptz.engine.worker.lifecycle import WorkerState


def _worker() -> CameraWorker:
    return CameraWorker(
        "lifecycle-cam",
        CameraConfig(name="Cam", tracking={"min_detection_size_frac": 0.0}),
        lambda _msg: None,
    )


def test_stop_timeout_retains_live_thread_and_blocks_restart() -> None:
    worker = _worker()
    release = threading.Event()
    thread = threading.Thread(target=lambda: release.wait(2.0), name="blocked-capture")
    thread.start()
    worker._thread = thread

    worker.stop(timeout=0.01)

    assert worker.state is WorkerState.FAILED
    assert worker._thread is thread
    assert thread.is_alive()
    with pytest.raises(RuntimeError, match="live failed thread"):
        worker.start()

    release.set()
    thread.join(timeout=1.0)
    worker.stop(timeout=0.1)
    assert worker.state is WorkerState.STOPPED


def test_scheduled_detection_uses_original_frame_then_predicts_current() -> None:
    worker = _worker()
    detector_calls: list[int] = []
    tracker_calls: list[tuple[list[int], int, float | None]] = []

    class Tracker:
        def update(self, detections, frame, *, fps, timestamp=None):  # noqa: ANN001
            tracker_calls.append((list(detections), int(frame[0, 0, 0]), timestamp))
            return []

    result = InferenceResult(
        camera_id=worker.camera_id,
        frame_id=4,
        capture_ts=10.0,
        submitted_ts=10.01,
        started_ts=10.02,
        completed_ts=10.03,
        frame=np.full((4, 4, 3), 4, dtype=np.uint8),
        detections=[4],
    )
    submissions: list[tuple[int, float]] = []
    client = SimpleNamespace(
        poll=lambda: result,
        submit=lambda frame_id, capture_ts, frame: submissions.append((frame_id, capture_ts))
        or True,
    )
    worker._detect = SimpleNamespace(
        detector=SimpleNamespace(detect=lambda frame: detector_calls.append(1)),
        tracker=Tracker(),
    )
    worker._pooled_detector = True
    worker._inference_client = client
    worker._current_inference_frame_id = 5
    worker._current_inference_capture_ts = 10.1

    tracks = worker._maybe_track(np.full((4, 4, 3), 5, dtype=np.uint8))

    assert tracks == []
    assert detector_calls == []
    assert submissions == [(5, 10.1)]
    assert tracker_calls == [([4], 4, 10.0), ([], 5, 10.1)]


def test_output_sender_close_reports_blocked_native_send() -> None:
    from autoptz.engine.pipeline.output_sender import OutputSender

    entered = threading.Event()
    release = threading.Event()

    class Sink:
        def send_bgr(self, _frame) -> None:  # noqa: ANN001
            entered.set()
            release.wait(2.0)

        def close(self) -> None:
            pass

    sender = OutputSender("blocked-output")
    sender.submit(np.zeros((2, 2, 3), dtype=np.uint8), [Sink()])
    assert entered.wait(1.0)
    assert sender.close(timeout=0.01) is False
    assert sender.health()["alive"] is True
    release.set()
    deadline = time.monotonic() + 1.0
    while sender.health()["alive"] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sender.close(timeout=0.1) is True
