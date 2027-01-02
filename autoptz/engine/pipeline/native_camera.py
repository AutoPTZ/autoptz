"""Per-source webcams. Device operations run only on the output sender thread."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np

from autoptz.engine.pipeline.output_sender import WriteRate

log = logging.getLogger(__name__)


def _fit(frame: np.ndarray) -> np.ndarray:
    """Keep the whole shot, adding black bars for non-16:9 sources."""
    h, w = frame.shape[:2]
    if (h, w) == (720, 1280):
        return np.ascontiguousarray(frame)
    import cv2

    scale = min(1280 / w, 720 / h)
    x, y = max(1, round(w * scale)), max(1, round(h * scale))
    if (x, y) == (1280, 720):
        return cv2.resize(frame, (x, y))
    out = np.zeros((720, 1280, 3), np.uint8)
    left, top = (1280 - x) // 2, (720 - y) // 2
    cv2.resize(frame, (x, y), dst=out[top : top + y, left : left + x])
    return out


def source_uid(camera_id: str) -> str:
    """Stable even across renames or capture-device reordering."""
    key = uuid5(NAMESPACE_URL, "com.autoptz.cameras/" + camera_id)
    return "13B61FD0" + str(key)[8:].upper()


def webcam_label(camera_id: str, camera_name: str) -> str:
    # Camera names can default to RTSP URLs. Never publish an endpoint.
    title = " ".join(camera_name.split())
    if "://" in title or "@" in title or not title:
        title = "Camera"
    short = source_uid(camera_id)[-6:]
    return f"AutoPTZ {title[:40]} · {short}"


def unity_devices() -> list[str]:
    """Read the same DirectShow registrations that pyvirtualcam 0.15 can open."""
    try:
        import winreg
    except ImportError:
        return []

    # Unity Capture reserves the second CLSID for its property page.
    # See pyvirtualcam/native_windows_unity_capture/virtual_output.h.
    base = 0x10 if sys.maxsize > 2**32 else 0x20
    names = []
    for index in range(ord("z") - ord("0")):
        suffix = base + index + int(index > 0)
        path = rf"CLSID\{{5C2CD55C-92AD-4999-8666-912BD3E700{suffix:02X}}}"
        try:
            name = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, path).strip()
        except OSError:
            continue
        if name and name not in names:
            names.append(name)
    return names


def output_for(camera_id: str, name: str, device: str):
    if sys.platform == "darwin":
        from autoptz.engine.pipeline.mac_camera import MacCameraSink

        return MacCameraSink(camera_id, name, device)
    return DriverCameraSink(camera_id, name, device)


def _loopback(*args: str) -> str:
    return subprocess.run(
        ["v4l2loopback-ctl", *args], capture_output=True, text=True, timeout=3, check=True
    ).stdout.strip()


def _linux_label(device: str) -> str:
    return (
        (Path("/sys/devices/virtual/video4linux") / Path(device).name / "name").read_text().strip()
    )


def _linux_name(label: str) -> str:
    # v4l2loopback reserves 32 bytes including the terminating null.
    prefix, short = label.rsplit(" · ", 1)
    return prefix.encode()[:24].decode(errors="ignore").rstrip() + "-" + short


def _create_loopback(label: str) -> str:
    device = _loopback("add", "-n", label, "-x", "1")
    if not re.fullmatch(r"/dev/video[0-9]+", device):
        raise OSError("Unexpected v4l2loopback response")
    return device


# A Windows filter name maps to a specific, preinstalled Unity Capture device.
_claimed: set[str] = set()
_lock = threading.Lock()


class DriverCameraSink:
    def __init__(self, camera_id: str, name: str, device: str):
        self.settings = (name, device)
        self.writes = WriteRate()
        self._linux = sys.platform.startswith("linux")
        label = webcam_label(camera_id, name)
        self.label = _linux_name(label) if self._linux else device.strip()
        self._created = ""
        self._claim = ""
        self._camera = None
        self.state = "Connecting"
        self.retry_at = 0.0

    def _open(self):
        import pyvirtualcam

        if self._linux:
            if self._created:
                try:
                    if _linux_label(self._created) != self.label:
                        self._created = ""
                except FileNotFoundError:
                    self._created = ""
            if not self._created:
                self._created = _create_loopback(self.label)
                if _linux_label(self._created) != self.label:
                    self._created = ""
                    raise OSError("Loopback name mismatch")
            device, backend = self._created, "v4l2loopback"
        elif sys.platform == "win32":
            if not self.label:
                self.state = "Enter the Unity Capture device name"
                return
            device, backend = self.label, "unitycapture"
        else:
            self.state = "No webcam driver on this platform"
            return
        with _lock:
            if device.casefold() in _claimed:
                self.state = "Device already in use"
                return
            self._claim = device.casefold()
            _claimed.add(self._claim)
        self._camera = pyvirtualcam.Camera(
            width=1280,
            height=720,
            fps=30,
            fmt=pyvirtualcam.PixelFormat.BGR,
            backend=backend,
            device=device,
        )

    def send_bgr(self, frame: np.ndarray) -> None:
        if self._camera is None:
            try:
                self._open()
            except ImportError:
                self.state = "Install pyvirtualcam"
            except (FileNotFoundError, subprocess.SubprocessError, PermissionError):
                self.state = (
                    "Check v4l2loopback and device access"
                    if self._linux
                    else "Check Unity Capture access"
                )
            except Exception:
                self.state = (
                    "Loopback unavailable" if self._linux else "Check the Unity Capture device name"
                )
            if self._camera is None:
                self._release_driver()
                self.retry_at = time.monotonic() + 5
                return
        try:
            self._camera.send(_fit(frame))
            self.writes.record()
            self.state = "Sending"
        except Exception:
            self.state = "Disconnected"
            self._release_driver()
            self.retry_at = time.monotonic() + 3

    def _release_driver(self):
        camera, self._camera = self._camera, None
        try:
            if camera is not None:
                camera.close()
        finally:
            if self._claim:
                with _lock:
                    _claimed.discard(self._claim)
                self._claim = ""

    def close(self):
        try:
            self._release_driver()
        finally:
            device, self._created = self._created, ""
            if device:
                try:
                    # Never remove a pre-existing device or a reused index.
                    if _linux_label(device) == self.label:
                        _loopback("delete", device)
                except (OSError, subprocess.SubprocessError):
                    log.warning("Loopback %s is still in use or unavailable", device)
