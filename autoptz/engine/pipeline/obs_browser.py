"""One opt-in, loopback-only OBS Browser Source per camera."""

from __future__ import annotations

import functools
import logging
import socket
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import TCPServer, ThreadingMixIn
from typing import Any

log = logging.getLogger(__name__)

_PAGE = b"""<!doctype html><meta name="referrer" content="no-referrer">
<style>body{margin:0;background:black}img{width:100vw;height:100vh;object-fit:contain}</style>
<img src="video" onerror="setTimeout(()=>this.src='video',1000)">"""


def preferred_port(key: str) -> int:
    return 18000 + zlib.crc32(key.encode()) % 25000


def browser_url(key: str, port: int) -> str:
    return f"http://127.0.0.1:{port}/{key}/"


@functools.lru_cache(maxsize=1)
def _offline_frame() -> bytes:
    import cv2
    import numpy as np

    image = np.full((360, 640, 3), 20, dtype=np.uint8)
    cv2.putText(
        image,
        "Waiting for camera",
        (146, 191),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    return cv2.imencode(".jpg", image)[1].tobytes()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_: Any) -> None:
        pass  # Do not log the private link.

    def do_GET(self) -> None:  # noqa: N802
        sink = self.server.sink
        root = f"/{sink.key}/"
        if self.headers.get("Host") != f"127.0.0.1:{sink.port}" or self.path not in (
            root,
            root + "video",
        ):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        if self.path == root:
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(_PAGE)
            return
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        with sink.condition:
            sink.viewers += 1
        last = None
        try:
            while True:
                with sink.condition:
                    updated = sink.condition.wait_for(
                        lambda prior=last: sink.closed or sink.jpeg is not prior, 2
                    )
                    if sink.closed:
                        return
                    last = sink.jpeg
                # Keep OBS attached across source outages without displaying
                # a frozen person indefinitely. Encode the slate just once.
                payload = last if updated and last else _offline_frame()
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                    % len(payload)
                )
                self.wfile.write(payload)
                self.wfile.write(b"\r\n")
        except OSError:
            return
        finally:
            with sink.condition:
                sink.viewers -= 1
                if not sink.viewers:
                    sink.jpeg = None


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True

    def __init__(self, sink: BrowserSink, port: int):
        self.sink = sink
        self.slots = threading.BoundedSemaphore(6)
        super().__init__(("127.0.0.1", port), _Handler)

    def server_bind(self):
        # HTTPServer's default reverse DNS lookup would block capture.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def process_request(self, request, client_address):
        request.settimeout(2)
        request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
        if self.slots.acquire(False):
            super().process_request(request, client_address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class BrowserSink:
    """Keep one JPEG regardless of viewer count. Encode only with a reader."""

    def __init__(self, key: str, width: int, height: int):
        self.key, self.width, self.height = key, width, height
        self.condition = threading.Condition()
        self.viewers = 0
        self.jpeg: bytes | None = None
        self.closed = False
        try:
            self.server = _Server(self, preferred_port(key))
        except OSError:
            self.server = _Server(self, 0)
            log.warning("Local camera port busy. Copy the updated link from Outputs.")
        self.port = self.server.server_port
        self.server.timeout = 0.15
        self.thread = threading.Thread(target=self._serve, daemon=True, name="obs-browser")
        self.thread.start()

    def _serve(self) -> None:
        with self.server:
            while not self.closed:
                self.server.handle_request()

    def send_bgr(self, frame: Any) -> None:
        if self.closed or not self.viewers:
            return
        import cv2

        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        with self.condition:
            if ok and self.viewers and not self.closed:
                self.jpeg = encoded.tobytes()
                self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.closed = True
            self.jpeg = None
            self.condition.notify_all()
        # Wake the listener without waiting out its polling interval.
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=0.02):
                pass
        except OSError:
            pass
        self.thread.join(timeout=0.03)
