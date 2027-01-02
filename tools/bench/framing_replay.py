"""Compare output framing on identical horizontal motion, without moving a camera."""

from __future__ import annotations

import json
import math
from statistics import quantiles

from autoptz.config.models import PTZConfig
from autoptz.engine.composition import motor_error
from autoptz.engine.pipeline.digital_framer import DigitalFramer
from autoptz.engine.ptz.controller import PTZController
from autoptz.engine.ptz.virtual import VirtualPTZBackend, VirtualPTZConfig


def replay(hybrid: bool, delay: float, amplitude: float = 22.0) -> dict[str, float]:
    """30 fps, 20 s, exact observations, fixed zoom, moving then stationary."""
    motor = VirtualPTZBackend(VirtualPTZConfig(command_latency_s=delay))
    cfg = PTZConfig(hybrid_framing=hybrid, zoom_framing="full_body")
    controller = PTZController(motor, cfg)
    framer = DigitalFramer(min_frac=2 / 3, max_frac=2 / 3)
    errors = []
    travel = 0.0
    prev = 0.0
    clipped = 0
    for tick in range(600):
        t = tick / 30
        subject = amplitude * math.sin(t * math.pi / 4) if t < 16 else 0.0
        error = motor.project_horizontal_error(subject)
        x = (error + 1) * 640
        box = (x - 45, 200, x + 45, 520)
        aim = (error, 0.0)
        left, width = 0, 1280
        if hybrid:
            framer.begin_frame(t)
            left, _, width, height = framer.frame_for(
                box, 1280, 720, anchor_xy=(x, 360), anchor_place=(0.5, 0.5)
            )
            aim = motor_error(aim, cfg, "full_body", height / 720, 200 / 720, 0.14)
        if box[0] < left or box[2] > left + width:
            clipped += 1
        errors.append(100 * abs((x - left) / width - 0.5))
        controller.step(aim, (0, 0), 320 / 720, True, t=t + 1)
        pan = motor.advance(1 / 30).pan * motor.config.pan_range_deg
        travel += abs(pan - prev)
        prev = pan
    controller.close()
    return {
        "delay_ms": delay * 1000,
        "hybrid": hybrid,
        "p95_offset_pct": round(quantiles(errors, n=20)[18], 2),
        "clipped": clipped,
        "travel_deg": round(travel, 2),
        "end_offset_pct": round(errors[-1], 2),
    }


if __name__ == "__main__":
    for delay in (0.08, 0.18, 0.3):
        for hybrid in (False, True):
            print(json.dumps(replay(hybrid, delay)))
