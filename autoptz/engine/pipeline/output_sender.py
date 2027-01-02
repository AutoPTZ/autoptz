"""Latest-frame output pump — sends vcam/NDI frames OFF the capture thread.

The capture loop's only job is keeping frame cadence; the output sinks
(virtual camera, NDI sender) cost real milliseconds per frame (BGR→RGBA
conversion, resize, SDK hand-off), and paying them inline showed up as random
frame drops whenever the machine was busy. The pump owns a single "latest
frame" slot: the capture thread just parks the newest frame (cheap) and the
pump thread converts + sends at its own pace. If the pump is still busy when
the next frame arrives, the older pending frame is REPLACED — outputs always
show the newest frame and the capture thread never waits.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


class WriteRate:
    """Count accepted frames on the sender thread. Readers sample without waiting."""

    def __init__(self) -> None:
        self.total = 0
        self._start = self._last = 0.0
        self._baseline = 0
        self._fps = 0.0

    def record(self) -> None:
        now = time.monotonic()
        self.total += 1
        if self.total == 1 or now - self._last >= 1.5:
            self._fps = 0.0
            self._baseline, self._start = self.total, now
        elif now - self._start >= 1:
            self._fps = (self.total - self._baseline) / (now - self._start)
            self._baseline, self._start = self.total, now
        self._last = now

    @property
    def fps(self) -> float:
        return self._fps if time.monotonic() - self._last < 1.5 else 0.0


class VideoSink(Protocol):
    """Read-only consumer of a shared BGR image."""

    def send_bgr(self, frame: NDArray[np.uint8]) -> None: ...
    def close(self) -> None: ...


class OutputSender:
    """Background sender for the per-camera output sinks (vcam / NDI)."""

    def __init__(self, name: str = "output", *, on_close: Callable[[], None] | None = None) -> None:
        self._on_close = on_close
        self._cond = threading.Condition()
        self._pending: tuple[NDArray[np.uint8], list[VideoSink]] | None = None
        self._stop = False
        self._replaced = 0
        self._sent = 0
        self._thread = threading.Thread(target=self._run, name=f"{name}-output-sender", daemon=True)
        self._thread.start()

    def submit(self, frame: NDArray[np.uint8], sinks: list[VideoSink]) -> None:
        """Park *frame* for delivery to *sinks* (each needs ``send_bgr``).

        Drop-oldest: an undelivered previous frame is replaced, never queued —
        the slot holds at most one frame so memory and latency stay bounded and
        the capture thread returns immediately.
        """
        if not sinks:
            return
        with self._cond:
            if self._stop:
                return
            if self._pending is not None:
                self._replaced += 1
            self._pending = (frame, list(sinks))
            self._cond.notify()

    @property
    def closing(self) -> bool:
        return self._stop

    def health(self) -> dict[str, int | bool]:
        with self._cond:
            return {
                "alive": self._thread.is_alive(),
                "sent": self._sent,
                "replaced": self._replaced,
            }

    def close(self, timeout: float = 2.0) -> bool:
        """Stop the pump thread (idempotent). Sinks are closed by their owner."""
        with self._cond:
            self._stop = True
            self._pending = None
            self._cond.notify_all()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    # ── internals ────────────────────────────────────────────────────────────

    def _run(self) -> None:
        try:
            self._send_loop()
        finally:
            if self._on_close is not None:
                try:
                    self._on_close()
                except Exception:
                    log.warning("Output close failed", exc_info=True)

    def _send_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                frame, sinks = self._pending  # type: ignore[misc]
                self._pending = None
            for sink in sinks:
                try:
                    sink.send_bgr(frame)
                    self._sent += 1
                except Exception:  # noqa: BLE001 — output must never kill the pump
                    log.debug("output sink send failed", exc_info=True)
            # A sleeping pump must not retain the last image or disconnected sinks.
            del frame, sinks, sink


class OutputRouter:
    """Capture-thread owner of independently paced output threads per camera."""

    def __init__(self, camera_id: str) -> None:
        self._prefix = camera_id[:8]
        self._senders: dict[str, OutputSender] = {}

    def __bool__(self) -> bool:
        return bool(self._senders)

    def closing(self, name: str) -> bool:
        sender = self._senders.get(name)
        return sender is not None and sender.closing

    def publish(
        self,
        framed: NDArray[np.uint8],
        original: NDArray[np.uint8],
        sinks: list[tuple[str, VideoSink]],
    ) -> None:
        if not sinks:
            return
        # Capture can reuse its buffer. Copy passthrough once for all readers.
        safe = framed.copy(order="C") if np.shares_memory(framed, original) else framed
        for name, sink in sinks:
            if name not in self._senders:
                self._senders[name] = OutputSender(
                    name=f"{self._prefix}-{name}",
                    on_close=sink.close if name == "native" else None,
                )
            self._senders[name].submit(safe, [sink])

    def release(self, name: str, sink: VideoSink | None, timeout: float) -> bool:
        sender = self._senders.get(name)
        if sender is not None:
            if not sender.close(timeout=timeout):
                return False
            del self._senders[name]
            if name == "native":
                # Native devices must close on their owning thread.
                return True
        if sink is not None:
            try:
                sink.close()
            except Exception:
                log.warning("%s could not close %s", self._prefix, name, exc_info=True)
        return True
