"""Build a concrete :class:`PTZBackend` from a :class:`PTZConfig`.

The single entry point :func:`build_backend` maps the config's ``backend`` field
to a backend instance:

  ``visca_usb`` → :class:`ViscaUSBBackend` (serial port from ``address``)
  ``visca_ip``  → :class:`ViscaIPBackend`  (``host[:port]`` from ``address``)
  ``ndi``       → :class:`NDIPTZBackend`   (requires an NDI ``receiver``)
  ``onvif``     → :class:`ONVIFBackend`    (``host[:port]`` + creds)
  ``auto``      → probe: NDI source → NDI PTZ; else ONVIF / VISCA-IP by address.

It **never raises**.  A missing optional dependency, an unparseable address, or
an unreachable device is logged and yields ``None`` (manual PTZ then no-ops and
auto control is simply disabled).  ``None``/``""``/``auto`` with nothing probable
also returns ``None``.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from autoptz.config.models import PTZConfig
    from autoptz.engine.ptz.base import PTZBackend

log = logging.getLogger(__name__)

# Default ports per transport.
_DEFAULT_VISCA_IP_PORT = 52381
_DEFAULT_ONVIF_PORT = 80


def build_backend(
    ptz: PTZConfig,
    *,
    ndi_source: Any | None = None,
    ndi_name: str | None = None,
    is_usb: bool = False,
) -> PTZBackend | None:
    """Construct the PTZ backend described by *ptz*, or ``None``.

    Args:
        ptz:        The camera's :class:`PTZConfig`.
        ndi_source: An already-connected NDI receiver (``cyndilib.Receiver``) to
                    share for NDI PTZ.
        ndi_name:   NDI source name; when given (and no ``ndi_source``), the NDI
                    backend opens its own low-bandwidth PTZ receiver to it.  This
                    is what makes NDI cameras controllable without threading the
                    video receiver through (the video adapter keeps its own).
        is_usb:     True when the camera's *video* source is a USB/UVC device.
                    Only then does ``auto`` probe serial ports for a companion
                    VISCA control port — so a network camera's ``auto`` never
                    grabs an unrelated USB-serial device.

    Returns:
        A :class:`PTZBackend` instance, or ``None`` when unconfigured / the
        device or optional dependency is unavailable.  Never raises.
    """
    if ptz is None:  # pragma: no cover - defensive
        return None

    backend = (ptz.backend or "").strip().lower()

    try:
        if backend in ("", "auto"):
            return _probe_auto(ptz, ndi_source=ndi_source, ndi_name=ndi_name, is_usb=is_usb)
        if backend == "visca_usb":
            return _build_visca_usb(ptz)
        if backend == "visca_direct":
            from autoptz.engine.ptz.visca_ip import DirectViscaBackend

            host, port = _split_host_port(ptz.address, 5678)
            if not host or ptz.soft_limits is not None:
                log.warning("Direct VISCA needs a host and cannot enforce position limits")
                return None
            return DirectViscaBackend(host, port, transport=ptz.direct_transport)
        if backend == "visca_ip":
            return _build_visca_ip(ptz)
        if backend == "ndi":
            return _build_ndi(ptz, ndi_source=ndi_source, ndi_name=ndi_name)
        if backend == "onvif":
            return _build_onvif(ptz)
        if backend == "digital":
            return _build_digital(ptz)
    except Exception:  # noqa: BLE001 - factory must never raise into the engine
        log.warning(
            "PTZ backend %r build failed (addr=%r); PTZ disabled.",
            backend,
            ptz.address,
            exc_info=True,
        )
        return None

    log.warning("Unknown PTZ backend %r; PTZ disabled.", backend)
    return None


# ── per-backend builders ────────────────────────────────────────────────────────


def _build_visca_usb(ptz: PTZConfig) -> PTZBackend | None:
    from autoptz.engine.ptz.visca_usb import ViscaUSBBackend

    port = (ptz.address or "").strip()
    if not port:
        log.warning("visca_usb requested but no serial port in address; PTZ disabled.")
        return None
    baud = int(getattr(ptz, "baud", 9600) or 9600)
    try:
        backend = ViscaUSBBackend(port, baud=baud)
    except Exception:  # noqa: BLE001 - pyserial missing / port not present
        log.warning("ViscaUSB %s @ %d unavailable; PTZ disabled.", port, baud, exc_info=True)
        return None
    log.info("PTZ backend: VISCA-USB on %s @ %d baud", port, baud)
    return backend


def _serial_autoprobe_enabled() -> bool:
    """Whether ``auto`` may scan serial ports for a VISCA-USB camera.

    On by default; set ``AUTOPTZ_PTZ_SERIAL_AUTOPROBE=0`` to disable.  Discovery
    opens real serial ports, so the test suite sets this off (a conftest fixture)
    to keep worker startup from touching hardware, and users on machines with
    unrelated serial peripherals can opt out.
    """
    val = os.environ.get("AUTOPTZ_PTZ_SERIAL_AUTOPROBE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _autodetect_visca_usb(ptz: PTZConfig) -> PTZBackend | None:
    """Scan serial ports for a VISCA camera and build a backend, or ``None``.

    Used by ``auto`` on USB cameras: probes USB-serial ports with a read-only
    VISCA version inquiry and, on a hit, opens a :class:`ViscaUSBBackend` at the
    detected baud.  Never raises.
    """
    if not _serial_autoprobe_enabled():
        log.debug("PTZ serial auto-probe disabled (AUTOPTZ_PTZ_SERIAL_AUTOPROBE); skipping.")
        return None

    from autoptz.engine.ptz.visca_serial import discover_visca_usb
    from autoptz.engine.ptz.visca_usb import ViscaUSBBackend

    try:
        found = discover_visca_usb()
    except Exception:  # noqa: BLE001 - discovery is best-effort
        log.debug("VISCA-USB serial discovery failed", exc_info=True)
        return None
    if found is None:
        log.debug("PTZ auto-probe: USB camera but no VISCA serial port found; PTZ disabled.")
        return None
    port, baud = found
    try:
        backend = ViscaUSBBackend(port, baud=baud)
    except Exception:  # noqa: BLE001 - port grabbed by another worker / vanished
        log.warning(
            "VISCA-USB auto-detected on %s @ %d but could not open; PTZ disabled.",
            port,
            baud,
            exc_info=True,
        )
        return None
    log.info("PTZ backend: VISCA-USB auto-detected on %s @ %d baud", port, baud)
    return backend


def _build_visca_ip(ptz: PTZConfig) -> PTZBackend | None:
    from autoptz.engine.ptz.visca_ip import ViscaIPBackend

    host, port = _split_host_port(ptz.address, _DEFAULT_VISCA_IP_PORT)
    if not host:
        log.warning("visca_ip requested but no host in address; PTZ disabled.")
        return None
    # A UDP socket can open against an absent device. Only use it by explicit choice.
    transport = ptz.visca_transport if ptz.backend == "visca_ip" else "tcp"
    try:
        backend = ViscaIPBackend(host, port, transport=transport)
    except Exception:  # noqa: BLE001 - unreachable device / connection refused
        log.warning(
            "ViscaIP %s://%s:%d unavailable; PTZ disabled.",
            transport,
            host,
            port,
            exc_info=True,
        )
        return None
    log.info("PTZ backend: VISCA-IP on %s://%s:%d", transport, host, port)
    return backend


def _build_ndi(
    ptz: PTZConfig, *, ndi_source: Any | None, ndi_name: str | None = None
) -> PTZBackend | None:
    name = (ndi_name or "").strip()
    if ndi_source is None and not name:
        log.warning("ndi PTZ requested but no NDI source/name supplied; PTZ disabled.")
        return None
    from autoptz.engine.ptz.ndi_ptz import NDIPTZBackend

    try:
        backend = NDIPTZBackend(ndi_name=name, receiver=ndi_source)
    except Exception:  # noqa: BLE001 - cyndilib missing / source not found
        log.warning(
            "NDI PTZ unavailable (cyndilib missing or source %r not found); PTZ disabled.",
            name,
            exc_info=True,
        )
        return None
    log.info("PTZ backend: NDI PTZ (%s)", name or "shared receiver")
    return backend


def _build_onvif(ptz: PTZConfig) -> PTZBackend | None:
    from autoptz.engine.ptz.onvif_ptz import ONVIFPTZBackend

    host, port = _split_host_port(ptz.address, _DEFAULT_ONVIF_PORT)
    if not host:
        log.warning("onvif requested but no host in address; PTZ disabled.")
        return None
    username, password = _split_credentials(ptz)
    try:
        backend = ONVIFPTZBackend(host, port, username=username, password=password)
    except Exception:  # noqa: BLE001 - onvif-zeep missing / device unreachable
        log.warning("ONVIF %s:%d unavailable; PTZ disabled.", host, port, exc_info=True)
        return None
    log.info("PTZ backend: ONVIF on %s:%d", host, port)
    return backend


def _build_digital(ptz: PTZConfig) -> PTZBackend | None:
    from autoptz.engine.ptz.digital import DigitalPTZBackend

    log.info("PTZ backend: digital (Auto Crop)")
    return DigitalPTZBackend()


# ── auto probe ──────────────────────────────────────────────────────────────────


def _probe_auto(
    ptz: PTZConfig,
    *,
    ndi_source: Any | None,
    ndi_name: str | None = None,
    is_usb: bool = False,
) -> PTZBackend | None:
    """Best-effort backend discovery for ``backend="auto"``.

    Order:
      1. An NDI source/name → NDI PTZ (own or shared receiver).
      2. A USB camera with no address → scan serial ports for VISCA-USB.
      3. An address present → try ONVIF, then VISCA-IP.
      4. Nothing probable → ``None`` (manual PTZ no-ops; auto control disabled).
    """
    if ndi_source is not None or (ndi_name or "").strip():
        ndi = _build_ndi(ptz, ndi_source=ndi_source, ndi_name=ndi_name)
        if ndi is not None:
            if getattr(ndi, "ptz_supported", True):
                return ndi
            ndi.close()

    addr = (ptz.address or "").strip()
    if not addr:
        # A USB/UVC camera may carry a companion VISCA serial control port.
        if is_usb:
            usb = _autodetect_visca_usb(ptz)
            if usb is not None:
                return usb
        log.debug("PTZ auto-probe: no NDI source and no address; PTZ disabled.")
        return None

    # Looks like a host/IP → try networked PTZ.  ONVIF first (richer), then VISCA-IP.
    onvif = _build_onvif(ptz)
    if onvif is not None:
        return onvif

    visca = _build_visca_ip(ptz)
    if visca is not None:
        return visca

    log.info("PTZ auto-probe found no reachable backend at %s; PTZ disabled.", addr)
    return None


# ── address parsing ───────────────────────────────────────────────────────────────


def _split_host_port(address: str | None, default_port: int) -> tuple[str, int]:
    """Parse ``host``/``host:port``/``scheme://host:port`` → (host, port).

    Returns ``("", default_port)`` when no host can be parsed.  Never raises.
    """
    raw = (address or "").strip()
    if not raw:
        return "", default_port
    # Strip any scheme (e.g. "onvif://", "visca://", "tcp://").
    if "://" in raw:
        raw = raw.split("://", 1)[1]
    # Drop any trailing path / query.
    raw = raw.split("/", 1)[0]
    if ":" in raw:
        host, _, port_s = raw.rpartition(":")
        try:
            return host, int(port_s)
        except ValueError:
            return raw, default_port
    return raw, default_port


def _split_credentials(ptz: PTZConfig) -> tuple[str, str]:
    """Pull ONVIF username/password off the config if present (best-effort)."""
    username = getattr(ptz, "username", None) or "admin"
    password = getattr(ptz, "password", None) or ""
    return str(username), str(password)
