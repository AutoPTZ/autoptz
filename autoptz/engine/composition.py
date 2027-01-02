"""Shared output composition in image coordinates, independent of actuator."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from autoptz.config.models import PTZConfig

# Where the tracking DOT sits in the Center Stage output, per preset — as
# (x, y) fractions of the crop.  This is the crop's composition contract: the
# crop is placed every tick so the aim dot rides at this point (horizontally
# centred; head-centric presets put the dot in the upper third, full-body at
# the middle).  Single-person targets only — group unions frame the union box.
DOT_PLACEMENT: dict[str, tuple[float, float]] = {
    "face": (0.5, 0.26),
    "head_shoulders": (0.5, 0.32),
    "upper_body": (0.5, 0.38),
    "full_body": (0.5, 0.50),
}


MIN_HEADROOM = {"face": 0.06, "head_shoulders": 0.08, "upper_body": 0.10, "full_body": 0.14}


def placement(cfg: PTZConfig, framing: str) -> tuple[float, float]:
    if cfg.head_framing:
        return cfg.shot_x, cfg.headroom
    _, y = DOT_PLACEMENT.get(framing, (0.5, 0.38))
    return cfg.shot_x, cfg.shot_height or y


def motor_error(
    error: tuple[float, float],
    cfg: PTZConfig,
    framing: str,
    crop_fraction: float,
    crown_y: float,
    headroom: float,
) -> tuple[float, float]:
    """Where the *uncapped* desired crop centre lies on the physical sensor.

    The tracking dot is in full sensor coordinates (+y up). An upper-third
    composition puts it above the desired crop centre. Subtract that offset
    before applying the motor's existing safe zone. Never feed a resized
    preview or the delayed crop position back to the tracker.
    """
    x, y = error
    _, dot = placement(cfg, framing)
    fraction = max(0.0, min(1.0, crop_fraction))
    if cfg.head_framing:
        # Place the top of the subject box at the chosen margin in the crop.
        return x, min(1.0, max(-1.0, 1 - 2 * crown_y - (1 - 2 * dot) * fraction))
    centre = y - (1 - 2 * dot) * fraction
    # The crown must have room above it, just as in DigitalFramer.frame_for.
    crown_limit = 1 - 2 * crown_y - (1 - 2 * headroom) * fraction
    return x, min(1.0, max(-1.0, centre, crown_limit))


# Extra travel before the motor leaves a settled hold.
MOTOR_RELEASE_SCALE = 1.25


def zone_norm(dx: float, dy: float, hw: float, hh: float, roundness: float) -> float:
    """Normalized distance from a zone centre; ``<= 1.0`` means inside the zone.

    Blends an ellipse (``roundness=1`` → ``(dx/hw)²+(dy/hh)²``) and a rectangle
    (``roundness=0`` → ``max((dx/hw)², (dy/hh)²)``) so a configured "square" zone
    actually contains its corners instead of being treated as an ellipse.  Both
    forms equal 1.0 on the axis-aligned edge, so the boundary semantics are stable
    across ``roundness``.
    """
    hw = max(1e-6, hw)
    hh = max(1e-6, hh)
    nx = (dx / hw) ** 2
    ny = (dy / hh) ** 2
    r = max(0.0, min(1.0, roundness))
    return r * (nx + ny) + (1.0 - r) * max(nx, ny)
