"""Deterministic PTZ plant for closed-loop tests and controller tuning.

The simulator models command latency, first-order motor inertia, normalized
position limits, presets, and zoom-dependent field of view.  Time advances only
when :meth:`advance` is called, so tests are repeatable and need no sleeps.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from autoptz.engine.ptz.base import PTZBackend, PTZCaps, PTZState


@dataclass(frozen=True)
class VirtualPTZConfig:
    command_latency_s: float = 0.08
    motor_time_constant_s: float = 0.12
    pan_range_deg: float = 170.0
    tilt_range_deg: float = 90.0
    wide_hfov_deg: float = 70.0
    tele_hfov_deg: float = 12.0
    max_pan_deg_s: float = 90.0
    max_tilt_deg_s: float = 60.0
    max_zoom_per_s: float = 0.6


class VirtualPTZBackend(PTZBackend):
    """Normalized PTZ backend with an explicitly stepped physical plant."""

    def __init__(self, config: VirtualPTZConfig | None = None) -> None:
        super().__init__()
        self.config = config or VirtualPTZConfig()
        self.caps = PTZCaps(
            absolute_pan_tilt=True,
            absolute_zoom=True,
            native_presets=True,
            query_position=True,
        )
        self._time = 0.0
        self._state = [0.0, 0.0, 0.0]
        self._velocity = [0.0, 0.0, 0.0]
        self._requested = [0.0, 0.0, 0.0]
        self._commands: deque[tuple[float, tuple[float, float, float]]] = deque()
        self._presets: dict[int, tuple[float, float, float]] = {}
        self._closed = False

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return min(high, max(low, float(value)))

    def move_velocity(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        if self._closed:
            return
        command = (
            self._clamp(pan, -1.0, 1.0),
            self._clamp(tilt, -1.0, 1.0),
            self._clamp(zoom, -1.0, 1.0),
        )
        self._commands.append((self._time + self.config.command_latency_s, command))

    def move_absolute(self, pan: float, tilt: float, zoom: float) -> None:
        self._state[:] = [
            self._clamp(pan, -1.0, 1.0),
            self._clamp(tilt, -1.0, 1.0),
            self._clamp(zoom, 0.0, 1.0),
        ]
        self._velocity[:] = [0.0, 0.0, 0.0]
        self._requested[:] = [0.0, 0.0, 0.0]
        self._commands.clear()

    def stop(self) -> None:
        self.move_velocity(0.0, 0.0, 0.0)

    def advance(self, dt_s: float) -> PTZState:
        """Advance the simulated plant by *dt_s* and return its new state."""
        remaining = max(0.0, float(dt_s))
        # Small integration steps keep latency boundaries and inertia stable.
        while remaining > 1e-12:
            step = min(remaining, 0.01)
            self._time += step
            while self._commands and self._commands[0][0] <= self._time + 1e-12:
                _due, command = self._commands.popleft()
                self._requested[:] = command
            tau = max(1e-6, self.config.motor_time_constant_s)
            alpha = 1.0 - math.exp(-step / tau)
            for i in range(3):
                self._velocity[i] += alpha * (self._requested[i] - self._velocity[i])
            pan_rate = self._velocity[0] * self.config.max_pan_deg_s / self.config.pan_range_deg
            tilt_rate = self._velocity[1] * self.config.max_tilt_deg_s / self.config.tilt_range_deg
            zoom_rate = self._velocity[2] * self.config.max_zoom_per_s
            self._state[0] = self._clamp(self._state[0] + pan_rate * step, -1.0, 1.0)
            self._state[1] = self._clamp(self._state[1] + tilt_rate * step, -1.0, 1.0)
            self._state[2] = self._clamp(self._state[2] + zoom_rate * step, 0.0, 1.0)
            remaining -= step
        return self.get_position()

    def get_position(self) -> PTZState:
        return PTZState(*self._state, timestamp=self._time)

    def horizontal_fov_deg(self) -> float:
        """Return current horizontal FOV using log interpolation across zoom."""
        wide = max(0.1, self.config.wide_hfov_deg)
        tele = max(0.1, self.config.tele_hfov_deg)
        return wide * ((tele / wide) ** self._state[2])

    def project_horizontal_error(self, subject_pan_deg: float) -> float:
        """Project a world-space subject bearing to normalized image error."""
        camera_pan_deg = self._state[0] * self.config.pan_range_deg
        half_fov = self.horizontal_fov_deg() / 2.0
        return self._clamp((subject_pan_deg - camera_pan_deg) / half_fov, -2.0, 2.0)

    def goto_preset(self, idx: int) -> None:
        if idx in self._presets:
            self.move_absolute(*self._presets[idx])

    def save_preset(self, idx: int) -> None:
        self._presets[int(idx)] = tuple(self._state)

    def close(self) -> None:
        self._closed = True
        self._commands.clear()
        self._requested[:] = [0.0, 0.0, 0.0]
