"""Virtual-camera output sink (optional pyvirtualcam). No-op when unavailable."""

from __future__ import annotations

import logging
import sys
import threading
import time

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)

_PVC_AVAILABLE: bool | None = None
# Camera workers process configuration changes independently. During a handoff
# the previous worker may still be sending a frame when its successor starts.
_DEVICE = threading.Lock()


def pick_interpolation(src_size: tuple[int, int], dst_size: tuple[int, int]) -> int:
    """Choose the best ``cv2`` interpolation for a resize from *src* to *dst*.

    Both sizes are ``(width, height)``. The Center-Stage crop is almost always
    *upscaled* to the output (a window of the frame blown up), which looks soft
    under ``INTER_LINEAR`` — so:

    * **Up** (dst larger in either dimension) → ``INTER_CUBIC`` (sharper).
    * **Down** (dst smaller in both dimensions) → ``INTER_AREA`` (best for shrink).
    * **~1:1** → ``INTER_LINEAR`` (cheap, no quality loss when not scaling).
    """
    import cv2

    sw, sh = src_size
    dw, dh = dst_size
    if dw == sw and dh == sh:
        return int(cv2.INTER_LINEAR)
    # If we are growing in *either* dimension, favour upscale sharpness.
    if dw > sw or dh > sh:
        return int(cv2.INTER_CUBIC)
    return int(cv2.INTER_AREA)


def _probe_pyvirtualcam() -> bool:
    global _PVC_AVAILABLE
    if _PVC_AVAILABLE is None:
        try:
            import pyvirtualcam  # noqa: F401

            _PVC_AVAILABLE = True
        except Exception:  # noqa: BLE001
            _PVC_AVAILABLE = False
    return bool(_PVC_AVAILABLE)


class VirtualCamSink:
    def __init__(self, width: int, height: int, fps: float = 30.0) -> None:
        self.width = int(width)
        self.height = int(height)
        self._cam = None
        self.available = False
        self._last_sent = self._start = time.monotonic()
        self._frames = 0
        self._fps = 0.0
        self._owns_device = False
        if not _probe_pyvirtualcam() or not _DEVICE.acquire(blocking=False):
            return
        try:
            import pyvirtualcam

            self._cam = pyvirtualcam.Camera(
                width=self.width,
                height=self.height,
                fps=max(1.0, fps),
                fmt=pyvirtualcam.PixelFormat.BGR,
                backend="v4l2loopback" if sys.platform.startswith("linux") else "obs",
            )
            self._owns_device = True
            self.available = True
        except Exception:  # noqa: BLE001 — no virtual-cam driver installed, etc.
            _DEVICE.release()
            log.info(
                "Shared webcam driver unavailable. Local preview remains available.", exc_info=True
            )
            self._cam = None
            self.available = False

    def send_bgr(self, frame: NDArray[np.uint8]) -> None:
        if self._cam is None:
            return
        try:
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                import cv2

                interp = pick_interpolation(
                    (int(frame.shape[1]), int(frame.shape[0])), (self.width, self.height)
                )
                frame = cv2.resize(frame, (self.width, self.height), interpolation=interp)
            self._cam.send(frame)
            self._frames += 1
            self._last_sent = time.monotonic()
            elapsed = self._last_sent - self._start
            if elapsed >= 1.0:
                self._fps = self._frames / elapsed
                self._frames = 0
                self._start = self._last_sent
        except Exception:  # noqa: BLE001 — never let output break the pipeline
            log.debug("virtual camera send failed", exc_info=True)

    @property
    def sent_fps(self) -> float:
        """Successful API writes, independent of the receiving app's frame rate."""
        return self._fps if time.monotonic() - self._last_sent < 1.5 else 0.0

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            finally:
                self._cam = None
                self.available = False
                if self._owns_device:
                    self._owns_device = False
                    _DEVICE.release()
