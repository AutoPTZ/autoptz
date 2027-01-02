"""VISCA over IP backend (TCP or UDP).

Supports two wire formats:
  ``"sony"`` — 8-byte header per Sony/Panasonic VISCA-over-IP spec (port 52381).
  ``"raw"``  — plain VISCA bytes over TCP or one command per UDP datagram.

Preset memory, zoom, and pan/tilt all use standard VISCA serial commands wrapped
in the chosen transport framing.  Position inquiry (InqPanTiltPos) is issued on
get_position() for cameras that answer it; others return None.

Auto-reconnect: on any OSError the socket is closed and a ReconnectPolicy gate
is consulted; if the backoff interval has elapsed a single reconnect attempt is
made and the command is retried once.  Neither move_velocity nor stop ever raise
into the caller.

Safety (halt-on-reconnect): when a reconnect succeeds, a stop is always sent
FIRST before retrying any command.  This ensures a camera that was mid-pan on
disconnect halts rather than continuing a stale continuous-move.  Sending a
stop to an already-stopped camera is a safe no-op.
"""

from __future__ import annotations

import logging
import select
import socket
import struct
import threading
import time

from autoptz.engine.ptz.base import (
    PTZBackend,
    PTZCaps,
    PTZState,
    visca_home_cmd,
    visca_menu_cmd,
    visca_pantilt_cmd,
    visca_preset_recall_cmd,
    visca_preset_set_cmd,
    visca_stop_cmd,
    visca_zoom_cmd,
    visca_zoom_stop_cmd,
)
from autoptz.engine.ptz.reconnect import ReconnectPolicy

log = logging.getLogger(__name__)

# Sony VISCA-over-IP payload type for VISCA commands
_SONY_TYPE_CMD = 0x0100
# PanTiltPosInq: 81 09 06 12 FF
_INQ_PANTILT = bytes([0x81, 0x09, 0x06, 0x12, 0xFF])
# ZoomPosInq:   81 09 04 47 FF
_INQ_ZOOM = bytes([0x81, 0x09, 0x04, 0x47, 0xFF])


class ViscaIPBackend(PTZBackend):
    """VISCA-over-IP PTZ backend.

    Args:
        host:    Camera IP address or hostname.
        port:    Network port (default 52381 for Sony; PTZOptics uses 5678).
        mode:    ``"sony"`` or ``"raw"`` framing (default ``"raw"``).
        transport: ``"tcp"`` (default) or ``"udp"``.
        timeout: Socket connection/recv timeout in seconds.
    """

    transport = "visca_ip"
    position_requires_io = True

    def __init__(
        self,
        host: str,
        port: int = 52381,
        mode: str = "raw",
        timeout: float = 2.0,
        *,
        transport: str = "tcp",
    ) -> None:
        super().__init__()
        if mode not in ("sony", "raw"):
            raise ValueError(f"mode must be 'sony' or 'raw', got {mode!r}")
        if transport not in ("tcp", "udp"):
            raise ValueError(f"transport must be 'tcp' or 'udp', got {transport!r}")
        self._mode = mode
        self.network_transport = transport
        self._host = host
        self._port = port
        self._timeout = timeout
        self._lock = threading.RLock()
        self._seq = 0  # VISCA-over-IP sequence counter (Sony mode)
        self._policy = ReconnectPolicy()
        self._connected: bool = False

        self.caps = PTZCaps(
            continuous_pan_tilt=True,
            continuous_zoom=True,
            native_presets=True,
            query_position=True,  # best-effort; cameras that don't answer return None
        )
        self._sock: socket.socket | None = None
        self._open()

    # ── connection management ─────────────────────────────────────────────────

    def _open(self) -> None:
        """Open (or reopen) the selected transport socket."""
        if self.network_transport == "udp":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            # A connected UDP socket keeps send/receive scoped to this camera
            # while preserving datagram boundaries. No handshake is performed.
            try:
                self._sock.connect((self._host, self._port))
            except OSError:
                self._close_sock()
                raise
        else:
            self._sock = socket.create_connection((self._host, self._port), timeout=self._timeout)
            try:
                self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except (AttributeError, OSError):
                log.debug("TCP_NODELAY unavailable")
        self._sock.settimeout(self._timeout)
        self._connected = True
        log.info(
            "ViscaIP socket opened for %s://%s:%d (%s mode)",
            self.network_transport,
            self._host,
            self._port,
            self._mode,
        )

    def _close_sock(self) -> None:
        """Close the current socket without raising."""
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    @property
    def connected(self) -> bool:
        """Local socket state. UDP has no handshake to confirm a responding peer."""
        return self._connected

    # ── framing ───────────────────────────────────────────────────────────────

    def _frame(self, payload: bytes) -> bytes:
        if self._mode == "sony":
            self._seq = (self._seq + 1) & 0xFFFFFFFF
            header = struct.pack(">HHI", _SONY_TYPE_CMD, len(payload), self._seq)
            return header + payload
        return payload  # raw: send plain VISCA bytes

    def _discard_replies(self, sock: socket.socket) -> None:
        """Only called under the command lock, with no inquiry outstanding."""
        if self._mode != "raw" or not hasattr(sock, "fileno"):
            return
        # Bound the work even if a camera sends unsolicited responses.
        for _ in range(4):
            if not select.select([sock], [], [], 0)[0]:
                return
            if not sock.recv(4096) and self.network_transport == "tcp":
                raise ConnectionResetError("VISCA peer closed")

    def _read_raw(self, sock: socket.socket, size: int) -> bytes | None:
        # Never let a missing position response block Stop for the 2 s
        # connection timeout. ACKs cannot extend this deadline.
        deadline = time.monotonic() + min(self._timeout, 0.08)
        partial = b""
        while (remaining := deadline - time.monotonic()) > 0:
            if not select.select([sock], [], [], remaining)[0]:
                return None
            chunk = sock.recv(4096)
            if not chunk:
                if self.network_transport == "tcp":
                    raise ConnectionResetError("VISCA peer closed")
                continue
            *messages, tail = (partial + chunk).split(b"\xff")
            for msg in messages:
                if (
                    len(msg) == size - 1
                    and msg.startswith(b"\x90\x50")
                    and all(n < 16 for n in msg[2:])
                ):
                    return msg + b"\xff"
            # Datagram boundaries are meaningful. TCP can split a reply anywhere.
            partial = tail if self.network_transport == "tcp" and len(tail) < size else b""
        return None

    def _send(self, visca_cmd: bytes) -> None:
        with self._lock:
            # Fast path: socket is open and healthy.
            if self._sock is not None:
                try:
                    self._discard_replies(self._sock)
                    self._sock.sendall(self._frame(visca_cmd))
                    return
                except OSError as _exc:
                    log.debug("ViscaIP send failed (will reconnect): %s", _exc)
                # Transport error on the existing socket — close it.
                self._close_sock()

            # Socket is None (either from a previous failure or just closed above).
            # Check whether the policy allows a reconnect attempt right now.
            now = time.monotonic()
            if not self._policy.should_attempt(now):
                return  # still in backoff window; swallow silently

            # Attempt exactly one reconnect.
            try:
                self._open()
                self._policy.record_success()
            except OSError as exc:
                log.warning("ViscaIP reconnect to %s:%d failed: %s", self._host, self._port, exc)
                self._policy.record_failure(time.monotonic())
                return

            # Safety halt-on-reconnect: always send a stop immediately after
            # reconnect so a camera that was mid-pan on disconnect halts before
            # we retry any new command.  Sending a stop to an already-stopped
            # camera is a safe no-op.
            try:
                self._sock.sendall(self._frame(visca_stop_cmd()))  # type: ignore[union-attr]
                self._sock.sendall(self._frame(visca_zoom_stop_cmd()))  # type: ignore[union-attr]
            except OSError:
                pass  # best-effort; the retry below will handle further errors

            # Retry the command once on the fresh socket.
            try:
                self._sock.sendall(self._frame(visca_cmd))  # type: ignore[union-attr]
            except OSError as exc:
                log.warning("ViscaIP retry send failed: %s", exc)
                self._close_sock()
                self._policy.record_failure(time.monotonic())

    def _query(self, visca_inq: bytes, response_len: int) -> bytes | None:
        """Send inquiry and read fixed-length response; returns None on error."""
        with self._lock:
            try:
                if self._sock is None:
                    return None
                self._discard_replies(self._sock)
                self._sock.sendall(self._frame(visca_inq))
                if self._mode == "sony":
                    if self.network_transport == "udp":
                        datagram = self._sock.recv(65535)
                        if len(datagram) < 8:
                            return None
                        _ptype, plen, _seq = struct.unpack(">HHI", datagram[:8])
                        payload = datagram[8:]
                        return payload[:plen] if len(payload) >= plen else None
                    # Sony: 8-byte header before payload
                    hdr = self._sock.recv(8)
                    if len(hdr) < 8:
                        return None
                    _ptype, plen, _seq = struct.unpack(">HHI", hdr)
                    return self._sock.recv(plen)
                else:
                    return self._read_raw(self._sock, response_len)
            except OSError:
                self._close_sock()
                self._policy.record_failure(time.monotonic())
                return None

    # ── PTZBackend interface ──────────────────────────────────────────────────

    def move_velocity(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        self._send(visca_pantilt_cmd(pan, tilt))
        self._send(visca_zoom_cmd(zoom))

    def stop(self) -> None:
        self._send(visca_stop_cmd())
        self._send(visca_zoom_stop_cmd())

    def get_position(self) -> PTZState | None:
        return self.position_for_limits(True, True)

    def position_for_limits(self, axes: bool, zoom: bool) -> PTZState | None:
        if not self.caps.query_position:
            return None
        if not axes:
            z = self._zoom_position()
            return PTZState(zoom=z) if z is not None else None
        # Pan/tilt inquiry returns: 90 50 0w 0w 0w 0w 0x 0x 0x 0x FF (11 bytes)
        resp = self._query(_INQ_PANTILT, 11)
        if resp is None or len(resp) < 11 or resp[0] != 0x90:
            return None
        try:
            # nibble-packed signed 16-bit values
            pan_raw = (resp[2] << 12) | (resp[3] << 8) | (resp[4] << 4) | resp[5]
            tilt_raw = (resp[6] << 12) | (resp[7] << 8) | (resp[8] << 4) | resp[9]
            # convert to signed
            if pan_raw > 0x7FFF:
                pan_raw -= 0x10000
            if tilt_raw > 0x7FFF:
                tilt_raw -= 0x10000
            # normalize to [-1, 1] assuming ±0x8700 pan range, ±0x4B00 tilt
            pan_n = _clamp(pan_raw / 0x8700, -1.0, 1.0)
            tilt_n = _clamp(tilt_raw / 0x4B00, -1.0, 1.0)
        except Exception:
            return None

        zoom_n = self._zoom_position() if zoom else 0.0
        if zoom_n is None:
            return None
        return PTZState(pan=pan_n, tilt=tilt_n, zoom=zoom_n)

    def _zoom_position(self) -> float | None:
        reply = self._query(_INQ_ZOOM, 7)
        if reply is None or len(reply) != 7 or reply[:2] != b"\x90\x50":
            return None
        raw = (reply[2] << 12) | (reply[3] << 8) | (reply[4] << 4) | reply[5]
        return _clamp(raw / 0x4000, 0.0, 1.0)

    def goto_preset(self, idx: int) -> None:
        self._send(visca_preset_recall_cmd(idx))

    def save_preset(self, idx: int) -> None:
        self._send(visca_preset_set_cmd(idx))

    def home(self) -> None:
        """Drive pan/tilt to the camera's optical home position."""
        self._send(visca_home_cmd())

    def osd_menu(self) -> None:
        """Toggle the camera's on-screen-display menu (no-op if unsupported)."""
        self._send(visca_menu_cmd())

    def close(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
        self._close_sock()
        log.info("ViscaIP closed")


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class DirectViscaBackend(ViscaIPBackend):
    """Raw IP control for continuous tracking without position polling.

    Compare encoded speed steps, not floating point input. Send changes
    immediately, refresh unchanged TCP channels on the next update after
    150 ms and never drop a moving UDP update. No timer or command queue.
    """

    transport = "visca_direct"

    def __init__(self, host: str, port: int = 5678, *, transport: str = "tcp") -> None:
        self._sent: dict[int, tuple[bytes, float]] = {}
        super().__init__(host, port, mode="raw", timeout=0.12, transport=transport)
        self.caps = PTZCaps(
            continuous_pan_tilt=True,
            continuous_zoom=True,
            native_presets=True,
            query_position=False,
        )

    def get_position(self) -> None:
        return None

    def _close_sock(self) -> None:
        self._sent.clear()
        super()._close_sock()

    def _send(self, visca_cmd: bytes) -> None:
        # Home, OSD and presets invalidate both channel estimates.
        with self._lock:
            self._sent.clear()
            super()._send(visca_cmd)

    def stop(self) -> None:
        with self._lock:
            self._sent.clear()
            # UDP has no delivery acknowledgement. Repeat both halt packets.
            for _ in range(2 if self.network_transport == "udp" else 1):
                super()._send(visca_stop_cmd())
                super()._send(visca_zoom_stop_cmd())

    def move_velocity(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        commands = (visca_pantilt_cmd(pan, tilt), visca_zoom_cmd(zoom))
        stops = (visca_stop_cmd(), visca_zoom_stop_cmd())
        if commands == stops:
            self.stop()
            return
        with self._lock:
            now = time.monotonic()
            udp = self.network_transport == "udp"
            for channel, cmd in enumerate(commands):
                previous, at = self._sent.get(channel, (b"", 0.0))
                idle = cmd == stops[channel]
                if cmd == previous and now - at < 0.15 and (idle or not udp):
                    continue
                super()._send(cmd)
                if udp and idle and previous != cmd:
                    super()._send(cmd)
                if self._sock is not None:
                    self._sent[channel] = (cmd, now)
