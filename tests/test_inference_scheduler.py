from __future__ import annotations

import threading
import time

import numpy as np

from autoptz.engine.pipeline.inference_scheduler import InferenceScheduler


def _frame(value: int) -> np.ndarray:
    return np.full((8, 8, 3), value, dtype=np.uint8)


class _Detector:
    def __init__(self, gate: threading.Event | None = None) -> None:
        self.gate = gate
        self.values: list[int] = []

    def detect(self, frame):  # noqa: ANN001, ANN201
        if self.gate is not None:
            self.gate.wait(timeout=1.0)
        value = int(frame[0, 0, 0])
        self.values.append(value)
        return [value]


def _wait_result(client, frame_id: int, timeout: float = 1.0):  # noqa: ANN001, ANN201
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = client.poll()
        if result is not None and result.frame_id == frame_id:
            return result
        time.sleep(0.005)
    raise AssertionError(f"no result for frame {frame_id}")


def test_result_preserves_frame_identity_and_capture_timestamp() -> None:
    detector = _Detector()
    scheduler = InferenceScheduler(lambda: detector, max_queue_age_s=10.0)
    client = scheduler.client("a")
    try:
        capture_ts = time.monotonic()
        assert client.submit(7, capture_ts, _frame(42))
        result = _wait_result(client, 7)
        assert result.capture_ts == capture_ts
        assert result.submitted_ts >= capture_ts
        assert result.detections == [42]
        assert int(result.frame[0, 0, 0]) == 42
    finally:
        scheduler.close()


def test_latest_pending_frame_replaces_intermediate_frames() -> None:
    gate = threading.Event()
    detector = _Detector(gate)
    scheduler = InferenceScheduler(lambda: detector, max_queue_age_s=10.0)
    client = scheduler.client("a")
    try:
        now = time.monotonic()
        client.submit(1, now, _frame(1))
        time.sleep(0.02)  # frame 1 is executing and held at the gate
        client.submit(2, now, _frame(2))
        client.submit(3, now, _frame(3))
        gate.set()
        result = _wait_result(client, 3)
        assert result.detections == [3]
        assert detector.values == [1, 3]
        health = client.health()
        assert health.submitted == 3
        assert health.replacements == 1
        assert health.completed == 2
    finally:
        gate.set()
        scheduler.close()


def test_round_robin_prevents_one_camera_from_starving_another() -> None:
    detector = _Detector()
    scheduler = InferenceScheduler(lambda: detector, max_queue_age_s=10.0)
    a = scheduler.client("a")
    b = scheduler.client("b")
    try:
        now = time.monotonic()
        a.submit(1, now, _frame(1))
        b.submit(1, now, _frame(2))
        assert _wait_result(a, 1).detections == [1]
        assert _wait_result(b, 1).detections == [2]
    finally:
        scheduler.close()


def test_expired_request_is_discarded_before_detector() -> None:
    detector = _Detector()
    scheduler = InferenceScheduler(lambda: detector, max_queue_age_s=0.05)
    client = scheduler.client("a")
    try:
        client.submit(1, time.monotonic() - 1.0, _frame(1))
        time.sleep(0.05)
        assert client.poll() is None
        assert detector.values == []
        assert client.health().expired == 1
    finally:
        scheduler.close()


def test_client_close_drops_pending_state() -> None:
    gate = threading.Event()
    scheduler = InferenceScheduler(lambda: _Detector(gate), max_queue_age_s=10.0)
    client = scheduler.client("a")
    try:
        client.submit(1, time.monotonic(), _frame(1))
        client.close()
        assert client.health().queue_depth == 0
        assert client.health().submitted == 0
    finally:
        gate.set()
        scheduler.close()
