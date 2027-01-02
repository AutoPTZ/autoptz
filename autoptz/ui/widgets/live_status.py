"""Operator-facing labels for runtime decisions shared by both inspectors."""

from __future__ import annotations

from typing import Any

_TRANSPORT = {
    "digital": "Auto Crop",
    "visca_direct": "VISCA IP · Direct TCP",
    "visca_ip": "VISCA over TCP",
    "visca_usb": "VISCA serial",
    "ndi": "NDI PTZ",
    "onvif": "ONVIF",
    "auto": "Auto",
}


def transport_label(configured: str, telemetry: Any, network: str = "tcp") -> str:
    requested = _TRANSPORT.get(configured, configured)
    if configured == "visca_ip" and network == "udp":
        requested = "VISCA over UDP"
    if telemetry is None:
        return f"{requested} · waiting for video"
    current = str(getattr(getattr(telemetry, "ptz", None), "backend", "") or "")
    if not current or current == "auto":
        return f"{requested} · no active control"
    name = _TRANSPORT.get(current, current)
    if current == "visca_ip" and getattr(telemetry.ptz, "network_transport", "") == "udp":
        name = "VISCA over UDP"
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
            "Direct uses the same IP commands as standard TCP. Port 5678 by default. Shorter timeout, "
            "no position checks or travel limits. Try standard TCP first. Direct does not guarantee faster movement."
        )
    if mode == "visca_ip":
        if udp:
            return (
                "Use only if the camera accepts raw VISCA over UDP. Set its port and test Stop. "
                "Packet delivery is unconfirmed."
            )
        return (
            "Start here for cameras that accept raw VISCA over TCP. Match the camera’s port "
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
        "Auto tries ONVIF then VISCA TCP at the supplied address. Select VISCA over IP "
        "to use TCP directly or choose UDP."
    )


def native_status(tel: Any) -> str:
    return getattr(tel, "native_camera_state", "") or "Waiting for video"
