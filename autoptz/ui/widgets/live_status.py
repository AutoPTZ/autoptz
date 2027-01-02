"""Operator-facing labels for runtime decisions shared by both inspectors."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QCoreApplication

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
        if udp:
            return QCoreApplication.translate(
                "Motor",
                "Only for raw UDP cameras. Stop is repeated but can still be lost. Test Stop before tracking. No travel limits.",
            )
        return QCoreApplication.translate(
            "Motor",
            "Try Direct TCP for continuous tracking. It skips repeated speeds. Choose Traditional for travel limits or missed moves.",
        )
    if mode == "visca_ip":
        if udp:
            return QCoreApplication.translate(
                "Motor",
                "Use raw UDP only if required or tested faster. Delivery is unconfirmed. Test Stop and position feedback first.",
            )
        return QCoreApplication.translate(
            "Motor",
            "Use Traditional TCP for position feedback, travel limits or compatibility. If both transports work, start with TCP.",
        )
    if mode == "visca_usb":
        return QCoreApplication.translate(
            "Motor", "Use a VISCA serial adapter without a network. Match the camera’s baud rate."
        )
    if mode == "ndi":
        if source != "ndi":
            return QCoreApplication.translate(
                "Motor", "NDI PTZ needs an NDI video source. Choose VISCA or ONVIF for this input."
            )
        return QCoreApplication.translate(
            "Motor",
            "Keep NDI PTZ if motion and Stop respond promptly. If they lag, keep NDI video and try Direct TCP on a compatible camera.",
        )
    if mode == "onvif":
        return QCoreApplication.translate(
            "Motor", "Use ONVIF if your camera supports ONVIF PTZ. Check its port and credentials."
        )
    if source == "ndi":
        return QCoreApplication.translate(
            "Motor",
            "Auto tries NDI PTZ first. Keep it if responsive. If movement lags, try VISCA IP Direct over TCP. For travel limits, use Traditional with position feedback.",
        )
    if source == "usb":
        return QCoreApplication.translate(
            "Motor",
            "Leave the address blank to find a serial adapter. A USB video cable alone may have no motor control.",
        )
    return QCoreApplication.translate(
        "Motor",
        "Auto tries ONVIF then Traditional TCP at this address. It checks compatibility, not speed. For continuous tracking, try Direct TCP if supported.",
    )


def native_status(tel: Any) -> str:
    return getattr(tel, "native_camera_state", "") or "Waiting for video"


def crop_zoom(tel: Any) -> str:
    """Zoom relative to the widest shot at this output aspect ratio."""
    rect = getattr(tel, "digital_crop_rect", None)
    if not rect or min(tel.width, tel.height, rect[2], rect[3]) <= 0:
        return "—"
    scale = min(tel.width / rect[2], tel.height / rect[3])
    return f"{max(1.0, scale):.2f}×"
