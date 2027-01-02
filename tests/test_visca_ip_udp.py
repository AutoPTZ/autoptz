"""UDP transport coverage for VISCA-over-IP cameras."""

from __future__ import annotations

import socket
import struct

import pytest

import autoptz.engine.ptz.visca_ip as visca_ip_mod
from autoptz.engine.ptz.base import visca_stop_cmd
from autoptz.engine.ptz.visca_ip import ViscaIPBackend


class FakeDatagramSocket:
    def __init__(self, responses: list[bytes] | None = None) -> None:
        self.peer: tuple[str, int] | None = None
        self.sent: list[bytes] = []
        self.closed = False
        self.responses = list(responses or [])

    def settimeout(self, timeout: float) -> None:
        pass

    def connect(self, peer: tuple[str, int]) -> None:
        self.peer = peer

    def sendall(self, data: bytes) -> None:
        self.sent.append(data)

    def recv(self, size: int) -> bytes:
        return self.responses.pop(0)

    def close(self) -> None:
        self.closed = True


def test_udp_opens_datagram_socket_and_sends_visca(monkeypatch: pytest.MonkeyPatch) -> None:
    sock = FakeDatagramSocket()
    calls: list[tuple[int, int]] = []

    def fake_socket(family: int, kind: int) -> FakeDatagramSocket:
        calls.append((family, kind))
        return sock

    monkeypatch.setattr(visca_ip_mod.socket, "socket", fake_socket)

    backend = ViscaIPBackend("192.0.2.20", port=52381, transport="udp")
    backend.stop()

    assert calls == [(socket.AF_INET, socket.SOCK_DGRAM)]
    assert sock.peer == ("192.0.2.20", 52381)
    assert sock.sent[0] == visca_stop_cmd()


def test_tcp_remains_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[tuple[str, int], float | None]] = []
    sock = FakeDatagramSocket()

    def fake_create_connection(
        peer: tuple[str, int], timeout: float | None = None
    ) -> FakeDatagramSocket:
        seen.append((peer, timeout))
        return sock

    monkeypatch.setattr(visca_ip_mod.socket, "create_connection", fake_create_connection)

    ViscaIPBackend("192.0.2.21", port=5678)

    assert seen == [(("192.0.2.21", 5678), 2.0)]


def test_sony_udp_query_reads_header_and_payload_from_one_datagram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = bytes([0x90, 0x50, 0x00, 0x01, 0x02, 0x03, 0xFF])
    response = struct.pack(">HHI", 0x0111, len(payload), 7) + payload
    sock = FakeDatagramSocket([response])
    monkeypatch.setattr(visca_ip_mod.socket, "socket", lambda *args: sock)

    backend = ViscaIPBackend("192.0.2.20", mode="sony", transport="udp")

    assert backend._query(bytes([0x81, 0x09, 0x04, 0x47, 0xFF]), len(payload)) == payload


def test_rejects_unknown_transport() -> None:
    with pytest.raises(ValueError, match="transport"):
        ViscaIPBackend("192.0.2.22", transport="sctp")


def test_udp_peer_receives_separate_motion_and_stop_packets():
    from autoptz.engine.ptz.base import visca_pantilt_cmd, visca_zoom_cmd, visca_zoom_stop_cmd

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        peer.settimeout(1.0)
        backend = ViscaIPBackend(*peer.getsockname(), transport="udp")
        try:
            backend.move_velocity(0.1, 0.2, 0.3)
            backend.stop()
            for cmd in (
                visca_pantilt_cmd(0.1, 0.2),
                visca_zoom_cmd(0.3),
                visca_stop_cmd(),
                visca_zoom_stop_cmd(),
            ):
                assert peer.recv(64) == cmd
        finally:
            backend.close()


@pytest.mark.parametrize(
    ("backend", "field"), [("visca_ip", "visca_transport"), ("visca_direct", "direct_transport")]
)
def test_switching_visca_transport_live_rebuilds_once(monkeypatch, backend, field):
    from autoptz.config.models import CameraConfig, PTZConfig
    from autoptz.engine.camera_worker import CameraWorker

    config = CameraConfig(name="studio", ptz=PTZConfig(backend=backend, address="127.0.0.1"))
    worker = CameraWorker(config.id, config, lambda _msg: None)
    calls = []
    monkeypatch.setattr(
        worker, "_rebuild_ptz_backend", lambda: calls.append(getattr(worker.config.ptz, field))
    )
    udp = config.model_copy(update={"ptz": config.ptz.model_copy(update={field: "udp"})})
    worker._apply_command("update_config", udp)
    worker._apply_command("update_config", udp)
    worker._apply_command("update_config", config)
    assert calls == ["udp", "tcp"]


def test_tcp_inquiry_skips_ack_and_handles_fragmented_reply():
    from concurrent.futures import ThreadPoolExecutor

    with socket.socket() as server, ThreadPoolExecutor(1) as pool:
        server.bind(("127.0.0.1", 0))
        server.listen()
        backend = ViscaIPBackend(*server.getsockname())
        peer, _ = server.accept()
        with peer:
            peer.settimeout(1)
            future = pool.submit(backend.get_position)
            assert peer.recv(64) == visca_ip_mod._INQ_PANTILT
            peer.sendall(bytes.fromhex("90 41 FF 90 51 FF 90 50 00 01 02"))
            peer.sendall(bytes.fromhex("03 00 02 03 04 FF"))
            assert peer.recv(64) == visca_ip_mod._INQ_ZOOM
            peer.sendall(bytes.fromhex("90 51 FF 90 50 02 00 00 00 FF"))
            pos = future.result(timeout=1)
            assert pos is not None
            assert pos.pan == pytest.approx(0x123 / 0x8700)
            assert pos.tilt == pytest.approx(0x234 / 0x4B00)
            assert pos.zoom == pytest.approx(0.5)
            backend.close()


def test_missing_feedback_does_not_disconnect_or_swallow_stop():
    import time

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        peer.settimeout(1)
        backend = ViscaIPBackend(*peer.getsockname(), transport="udp")
        start = time.monotonic()
        assert backend.get_position() is None
        backend.stop()
        assert time.monotonic() - start < 0.4
        assert backend.connected
        assert peer.recv(64) == visca_ip_mod._INQ_PANTILT
        assert peer.recv(64) == visca_stop_cmd()
        backend.close()


def test_direct_udp_repeats_halt_and_retains_motion_datagrams():
    from autoptz.engine.ptz.base import visca_pantilt_cmd, visca_zoom_cmd, visca_zoom_stop_cmd

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.1", 0))
        peer.settimeout(1)
        motor = visca_ip_mod.DirectViscaBackend(*peer.getsockname(), transport="udp")
        try:
            for _ in range(2):
                motor.move_velocity(0.3, 0.1, 0.2)
                assert peer.recv(64) == visca_pantilt_cmd(0.3, 0.1)
                assert peer.recv(64) == visca_zoom_cmd(0.2)
            motor.move_velocity(0.4, 0.1, 0)
            assert peer.recv(64) == visca_pantilt_cmd(0.4, 0.1)
            assert [peer.recv(64) for _ in range(2)] == [visca_zoom_stop_cmd()] * 2
            motor.move_velocity(0, 0, 0)
            assert [peer.recv(64) for _ in range(4)] == [
                visca_stop_cmd(),
                visca_zoom_stop_cmd(),
            ] * 2
        finally:
            motor.close()


def test_direct_tcp_skips_identical_steps_and_keeps_stops(monkeypatch):
    from autoptz.engine.ptz.base import visca_pantilt_cmd, visca_zoom_stop_cmd

    now = [1.0]
    monkeypatch.setattr(visca_ip_mod, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        motor = visca_ip_mod.DirectViscaBackend(*server.getsockname())
        with server.accept()[0] as peer:
            peer.settimeout(1)
            motor.move_velocity(0.32, 0)
            motor.move_velocity(0.321, 0)
            motor.move_velocity(0.4, 0)
            now[0] += 0.2
            motor.move_velocity(0.4, 0)
            motor.stop()
            motor.close()
            received = bytearray()
            while data := peer.recv(1024):
                received.extend(data)
            expected = visca_pantilt_cmd(0.32, 0) + visca_zoom_stop_cmd()
            expected += visca_pantilt_cmd(0.4, 0) * 2 + visca_zoom_stop_cmd()
            expected += (visca_stop_cmd() + visca_zoom_stop_cmd()) * 2
            assert received == expected
