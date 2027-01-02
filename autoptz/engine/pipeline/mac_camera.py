"""Local CMIO producer. All bridge calls belong to the camera's output thread."""

from __future__ import annotations

import ctypes as ct
import sys
import time
from pathlib import Path

import numpy as np

from autoptz.engine.pipeline.native_camera import _fit, source_uid, webcam_label
from autoptz.engine.pipeline.output_sender import WriteRate


def _bridge():
    if sys.platform != "darwin":
        raise OSError("Requires macOS")
    root = Path(
        getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3] / "build/native-camera")
    )
    lib = ct.CDLL(str(root / "libAutoPTZCamera.dylib"))
    lib.aptz_open_source.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_int)]
    lib.aptz_open_source.restype = ct.c_void_p
    lib.aptz_send.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    lib.aptz_send.restype = ct.c_int
    lib.aptz_close.argtypes = [ct.c_void_p]
    lib.aptz_close.restype = None
    return lib


class MacCameraSink:
    def __init__(self, camera_id: str, name: str, device: str = "") -> None:
        self.settings = (name, device)
        self.writes = WriteRate()
        self.label = webcam_label(camera_id, name)
        self._uid = source_uid(camera_id).encode()
        self._name = self.label.removeprefix("AutoPTZ ").encode()
        self.state = "Connecting"
        self.retry_at = 0.0
        self._lib = None
        self._handle = None
        self._last = 0.0
        self._activity = None
        self._activity_supported = True

    def _start_activity(self) -> None:
        """Request steady delivery while minimized. Still allow system sleep."""
        if self._activity is not None or not self._activity_supported:
            return
        try:
            from Foundation import (
                NSActivityLatencyCritical,
                NSActivityUserInitiatedAllowingIdleSystemSleep,
                NSProcessInfo,
            )

            info = NSProcessInfo.processInfo()
            token = info.beginActivityWithOptions_reason_(
                NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical,
                "Delivering realtime webcam video",
            )
            self._activity = (info, token)
        except (ImportError, AttributeError):
            self._activity_supported = False

    def _end_activity(self) -> None:
        self._last = 0.0
        if self._activity is not None:
            info, token = self._activity
            self._activity = None
            info.endActivity_(token)

    def send_bgr(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        if now < self.retry_at:
            return
        if self._lib is None:
            try:
                self._lib = _bridge()
            except (OSError, AttributeError):
                self.state = "Camera plug-in missing"
                self.retry_at = now + 5
                return
        if not self._handle:
            error = ct.c_int()
            self._handle = self._lib.aptz_open_source(self._uid, self._name, ct.byref(error))
            if not self._handle:
                self.state = {-1: "Waiting for webcam setup", -3: "Waiting for macOS"}.get(
                    error.value, "Busy or unavailable"
                )
                self.retry_at = now + 3
                return
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected uint8 BGR")
        picture = _fit(frame)
        result = self._lib.aptz_send(self._handle, picture.ctypes.data, picture.strides[0])
        if result < 0:
            self.close()
            self.state = "Disconnected"
            self.retry_at = now + 2
        elif result:
            # One buffer fits even when no app is consuming the stream.
            if self._last and now - self._last <= 0.4:
                self._start_activity()
                self.state = "Sending"
            else:
                self._end_activity()
                self.state = "Waiting for a reader"
            self.writes.record()
            self._last = now
        elif now - self._last > 0.4:
            self._end_activity()
            self.state = "Waiting for a reader"
            self.retry_at = now + 0.1

    def close(self) -> None:
        self._end_activity()
        if self._handle:
            self._lib.aptz_close(self._handle)
            self._handle = None
