"""Operator-facing labels for runtime decisions shared by both inspectors."""

from __future__ import annotations

from typing import Any

_TRANSPORT = {
    "digital": "Auto Crop",
    "visca_usb": "VISCA serial",
    "ndi": "NDI PTZ",
    "onvif": "ONVIF",
    "auto": "Auto",
}


def transport_label(configured: str, telemetry: Any, network: str = "tcp") -> str:
    def describe(mode: str, protocol: str) -> str:
        if mode in ("visca_ip", "visca_direct"):
            profile = "Direct" if mode == "visca_direct" else "Traditional"
            return f"VISCA IP · {profile} {'UDP' if protocol == 'udp' else 'TCP'}"
        return _TRANSPORT.get(mode, mode)

    requested = describe(configured, network)
    if telemetry is None:
        return f"{requested} · waiting for video"
    current = str(getattr(getattr(telemetry, "ptz", None), "backend", "") or "")
    if not current or current == "auto":
        return f"{requested} · no active control"
    name = describe(current, getattr(telemetry.ptz, "network_transport", ""))
    label = name if configured == current else f"{requested} → {name}"
    if getattr(telemetry.ptz, "limits_waiting", False):
        return label + " · paused for position feedback"
    return label


def cadence(interval: int) -> str:
    return "Every frame" if interval <= 1 else f"Every {interval} frames"


def motor_advice(mode: str, source: str, udp: bool = False) -> str:
    """Recommend a compatible motor connection without claiming measured latency."""
    if mode == "visca_direct":
        return (
            "Raw UDP only. Repeats Stop because delivery is unconfirmed. Test Stop before tracking. "
            if udp
            else "For continuous tracking. Skips repeated speed commands to reduce traffic. "
        ) + "Match the camera port (default 5678). No position feedback or travel limits."
    if mode == "visca_ip":
        if udp:
            return (
                "Use only if the camera accepts raw VISCA over UDP. Set its port and test Stop. "
                "Packet delivery is unconfirmed."
            )
        return (
            "Traditional raw TCP. Use for travel limits or if Direct misses moves. Match the camera’s port "
            "(default 52381). Supports position checks."
        )
    if mode == "visca_usb":
        return "Use a VISCA serial adapter for direct control without a network. Match the camera’s baud rate."
    if mode == "ndi":
        return "Start here for NDI video with PTZ control. If movement lags, try VISCA over TCP when supported."
    if mode == "onvif":
        return "Use when the camera supports ONVIF PTZ. Check its control port and credentials."
    if source == "ndi":
        return "Auto tries NDI PTZ first. For a separate motor connection, select VISCA or ONVIF."
    if source == "usb":
        return "Leave the address blank to find a serial adapter. A USB video cable alone may have no motor control."
    return (
        "Auto tries ONVIF then VISCA TCP at the supplied address. Select VISCA IP · Traditional "
        "to use TCP directly or choose UDP."
    )


def native_status(tel: Any) -> str:
    return getattr(tel, "native_camera_state", "") or "Waiting for video"
