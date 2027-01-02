"""Bounded, fair, latest-wins inference scheduling across camera streams."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceRequest:
    camera_id: str
    frame_id: int
    capture_ts: float
    submitted_ts: float
    frame: NDArray[np.uint8]


@dataclass(frozen=True)
class InferenceResult:
    camera_id: str
    frame_id: int
    capture_ts: float
    submitted_ts: float
    started_ts: float
    completed_ts: float
    frame: NDArray[np.uint8]
    detections: list[Any]
    error: str | None = None

    @property
    def queue_ms(self) -> float:
        return max(0.0, (self.started_ts - self.submitted_ts) * 1000.0)

    @property
    def capture_age_ms(self) -> float:
        return max(0.0, (self.completed_ts - self.capture_ts) * 1000.0)

    @property
    def inference_ms(self) -> float:
        return max(0.0, (self.completed_ts - self.started_ts) * 1000.0)


@dataclass(frozen=True)
class InferenceHealth:
    queue_depth: int = 0
    submitted: int = 0
    replacements: int = 0
    expired: int = 0
    failed: int = 0
    completed: int = 0
    last_progress_t: float = 0.0
    last_error: str = ""
    alive: bool = False


class InferenceClient(Protocol):
    """Production camera-scoped scheduler interface."""

    def submit(self, frame_id: int, capture_ts: float, frame: NDArray[np.uint8]) -> bool: ...

    def poll(self) -> InferenceResult | None: ...

    def health(self) -> InferenceHealth: ...

    def close(self) -> None: ...


class InferenceScheduler:
    """One detector owner with one replacement slot per camera.

    The scheduler never permits an unbounded FIFO. While a camera is executing,
    repeated submissions replace its single pending request. Cameras with pending
    work are served round-robin.
    """

    def __init__(
        self,
        detector_provider: Callable[[], Any | None],
        *,
        max_queue_age_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._detector_provider = detector_provider
        self._max_queue_age_s = max(0.0, float(max_queue_age_s))
        self._clock = clock
        self._condition = threading.Condition()
        self._pending: dict[str, InferenceRequest] = {}
        self._ready: deque[str] = deque()
        self._results: dict[str, InferenceResult] = {}
        self._last_submitted: dict[str, int] = {}
        self._last_polled: dict[str, int] = {}
        self._stats: dict[str, dict[str, int]] = {}
        self._last_progress_t: dict[str, float] = {}
        self._last_error: dict[str, str] = {}
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="inference-scheduler", daemon=True)
        self._thread.start()

    def client(self, camera_id: str) -> InferenceSchedulerClient:
        return InferenceSchedulerClient(self, camera_id)

    def submit(
        self,
        camera_id: str,
        frame_id: int,
        capture_ts: float,
        frame: NDArray[np.uint8],
    ) -> bool:
        """Submit a frame, replacing this camera's queued frame when necessary."""
        with self._condition:
            if self._stopping or frame_id <= self._last_submitted.get(camera_id, -1):
                return False
            # cyndilib and several capture APIs expose views backed by reusable
            # native buffers. Own the pixels until inference completes.
            owned = frame.copy(order="C")
            request = InferenceRequest(
                camera_id=camera_id,
                frame_id=int(frame_id),
                capture_ts=float(capture_ts),
                submitted_ts=self._clock(),
                frame=owned,
            )
            stats = self._camera_stats(camera_id)
            stats["submitted"] += 1
            if camera_id not in self._pending:
                self._ready.append(camera_id)
            else:
                stats["replacements"] += 1
            self._pending[camera_id] = request
            self._last_submitted[camera_id] = int(frame_id)
            self._condition.notify()
            return True

    def poll(self, camera_id: str) -> InferenceResult | None:
        with self._condition:
            result = self._results.get(camera_id)
            if result is None or result.frame_id <= self._last_polled.get(camera_id, -1):
                return None
            self._last_polled[camera_id] = result.frame_id
            self._results.pop(camera_id, None)
            return result

    def health(self, camera_id: str) -> InferenceHealth:
        with self._condition:
            stats = dict(self._camera_stats(camera_id))
            return InferenceHealth(
                queue_depth=int(camera_id in self._pending),
                submitted=stats["submitted"],
                replacements=stats["replacements"],
                expired=stats["expired"],
                failed=stats["failed"],
                completed=stats["completed"],
                last_progress_t=self._last_progress_t.get(camera_id, 0.0),
                last_error=self._last_error.get(camera_id, ""),
                alive=self._thread.is_alive() and not self._stopping,
            )

    def remove(self, camera_id: str) -> None:
        with self._condition:
            self._pending.pop(camera_id, None)
            self._results.pop(camera_id, None)
            self._last_submitted.pop(camera_id, None)
            self._last_polled.pop(camera_id, None)
            self._stats.pop(camera_id, None)
            self._last_progress_t.pop(camera_id, None)
            self._last_error.pop(camera_id, None)
            self._ready = deque(cid for cid in self._ready if cid != camera_id)

    def _camera_stats(self, camera_id: str) -> dict[str, int]:
        return self._stats.setdefault(
            camera_id,
            {
                "submitted": 0,
                "replacements": 0,
                "expired": 0,
                "failed": 0,
                "completed": 0,
            },
        )

    def close(self, timeout_s: float = 3.0) -> bool:
        with self._condition:
            self._stopping = True
            self._pending.clear()
            self._results.clear()
            self._ready.clear()
            self._condition.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=max(0.0, timeout_s))
        return not self._thread.is_alive()

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._ready and not self._stopping:
                    self._condition.wait(timeout=0.2)
                if self._stopping:
                    return
                camera_id = self._ready.popleft()
                request = self._pending.pop(camera_id, None)
                owner = self._stats.get(camera_id)
            if request is None:
                continue

            started = self._clock()
            if self._max_queue_age_s and started - request.capture_ts > self._max_queue_age_s:
                # Stale work is less useful than no work in a feedback loop. It is
                # intentionally discarded before consuming accelerator time.
                with self._condition:
                    if owner is not None:
                        owner["expired"] += 1
                del request
                continue
            detector = None
            detections: list[Any] = []
            error: str | None = None
            try:
                detector = self._detector_provider()
                if detector is not None:
                    detections = list(detector.detect(request.frame) or [])
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                log.warning("scheduled inference failed for %s", camera_id, exc_info=True)
            result = InferenceResult(
                camera_id=camera_id,
                frame_id=request.frame_id,
                capture_ts=request.capture_ts,
                submitted_ts=request.submitted_ts,
                started_ts=started,
                completed_ts=self._clock(),
                frame=request.frame,
                detections=detections,
                error=error,
            )
            with self._condition:
                if self._stopping or self._stats.get(camera_id) is not owner:
                    del result, request, detector
                    continue
                stats = self._camera_stats(camera_id)
                stats["completed"] += 1
                self._last_progress_t[camera_id] = result.completed_ts
                if error:
                    stats["failed"] += 1
                    self._last_error[camera_id] = error
                else:
                    self._last_error[camera_id] = ""
                previous = self._results.get(camera_id)
                if previous is None or result.frame_id > previous.frame_id:
                    self._results[camera_id] = result
            del previous, result, request, detector, detections


class InferenceSchedulerClient:
    """Camera-scoped view of :class:`InferenceScheduler`."""

    def __init__(self, scheduler: InferenceScheduler, camera_id: str) -> None:
        self._scheduler = scheduler
        self.camera_id = camera_id

    def submit(self, frame_id: int, capture_ts: float, frame: NDArray[np.uint8]) -> bool:
        return self._scheduler.submit(self.camera_id, frame_id, capture_ts, frame)

    def poll(self) -> InferenceResult | None:
        return self._scheduler.poll(self.camera_id)

    def health(self) -> InferenceHealth:
        return self._scheduler.health(self.camera_id)

    def close(self) -> None:
        self._scheduler.remove(self.camera_id)
