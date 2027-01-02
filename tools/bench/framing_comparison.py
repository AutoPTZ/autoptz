"""Side-by-side framing replay on the bundled pedestrian clip, without motor I/O."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from autoptz.config.models import PTZConfig
from autoptz.engine.composition import motor_error
from autoptz.engine.pipeline.digital_framer import DigitalFramer
from autoptz.engine.ptz.controller import PTZController
from autoptz.engine.ptz.virtual import VirtualPTZBackend, VirtualPTZConfig

# Same walker in both views, from frames 250 through 420 at ten-frame intervals.
# Interpolate measured person centres to exclude detector jitter and ID switches.
_POINTS = [
    (694, 401),
    (721, 405),
    (760, 419),
    (804, 424),
    (846, 434),
    (911, 441),
    (963, 447),
    (1023, 452),
    (1108, 459),
    (1167, 461),
    (1212, 468),
    (1315, 476),
    (1376, 484),
    (1428, 487),
    (1537, 487),
    (1590, 498),
    (1637, 504),
    (1735, 535),
]


def compare(destination: Path, delay_ms: int = 180) -> dict:
    """Two equal 2× crops. Hybrid moves a simulated 70° sensor across a wide recording."""
    clip = Path(__file__).resolve().parents[2] / "autoptz/assets/mark_people_1080p.mp4"
    video = cv2.VideoCapture(str(clip))
    video.set(cv2.CAP_PROP_POS_FRAMES, 250)
    output = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    motor = VirtualPTZBackend(VirtualPTZConfig(command_latency_s=delay_ms / 1000))
    cfg = PTZConfig(hybrid_framing=True, zoom_framing="full_body")
    control = PTZController(motor, cfg)
    framers = [DigitalFramer(min_frac=0.5, max_frac=0.5) for _ in range(2)]
    names = ("Auto Crop", "Hybrid")
    offsets = [[], []]
    centres = [[], []]
    clipped = [0, 0]
    pan = 0.0
    try:
        if not video.isOpened() or not output.isOpened():
            raise RuntimeError("Could not open the demo clip or create the comparison")
        for tick in range(171):
            ok, frame = video.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise RuntimeError("Expected the bundled 1920 × 1080 pedestrian clip")
            t = tick / 30
            x, y = [
                float(np.interp(tick / 10, range(len(_POINTS)), axis))
                for axis in zip(*_POINTS, strict=True)
            ]
            canvas = np.full((720, 1280, 3), (32, 29, 26), np.uint8)

            def label(text, origin, scale=0.65, color=(246, 243, 239), weight=1, target=canvas):
                cv2.putText(
                    target,
                    text,
                    origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    weight,
                    cv2.LINE_AA,
                )

            label("Framing comparison", (28, 55), 1.0, weight=2)
            label(
                f"SIMULATED MOTOR   /   {delay_ms} ms delay   /   30 fps",
                (675, 54),
                0.68,
                (203, 194, 182),
            )
            for i, (name, framer) in enumerate(zip(names, framers, strict=True)):
                dx = 16 + i * 632
                accent = (247, 195, 94) if i == 0 else (170, 215, 91)
                # Limit sensor movement to the recorded panorama.
                sensor = int(np.clip(round(400 + (pan if i else 0) * 1120 / 70), 0, 800))
                sx = x - sensor
                sy = y - 140
                box = (sx - 36, sy - 75, sx + 36, sy + 75)
                framer.begin_frame(t)
                left, top, w, h = framer.frame_for(
                    box, 1120, 630, anchor_xy=(sx, sy), anchor_place=(0.5, 0.5)
                )
                if i:
                    aim = motor_error(
                        (sx / 560 - 1, 0), cfg, "full_body", h / 630, box[1] / 630, 0.14
                    )
                    control.step(aim, (0, 0), 150 / 630, True, t=t + 1)
                    pan = motor.advance(1 / 30).pan * motor.config.pan_range_deg
                offset = (sx - left) / w - 0.5
                offsets[i].append(offset * 100)
                centres[i].append(sensor + left + w / 2)
                clipped[i] += int(box[0] < left or box[2] > left + w)
                view = frame[140 + top : 140 + top + h, sensor + left : sensor + left + w]
                canvas[151:497, dx : dx + 616] = cv2.resize(view, (616, 346))
                label(name, (dx + 10, 120), 0.91, accent, 2)
                label("Fixed camera" if i == 0 else "Crop + pan", (dx + 421, 119), 0.63)
                dot = round((offset + 0.5) * 616)
                if 6 < dot < 610:
                    cv2.circle(
                        canvas,
                        (dx + dot, 151 + round((sy - 86 - top) * 346 / h)),
                        6,
                        accent,
                        -1,
                        cv2.LINE_AA,
                    )
                label(
                    f"Off center    {abs(offset * 100):.0f}%"
                    if abs(offset) <= 0.5
                    else "Outside view",
                    (dx + 10, 548),
                    0.72,
                    accent,
                    2,
                )
                label("2x zoom", (dx + 468, 548))
            label("Follow the dot as the walker crosses the path.", (26, 624), 0.76)
            label(
                "Recorded video   /   Shared target path   /   Horizontal motion only",
                (26, 672),
                0.60,
                (203, 194, 182),
            )
            cv2.line(canvas, (26, 697), (1254, 697), (78, 72, 69), 4)
            cv2.line(canvas, (26, 697), (26 + round(1228 * tick / 170), 697), (220, 177, 108), 4)
            output.write(canvas)
    finally:
        control.close()
        video.release()
        output.release()
    return {
        name: {
            "p95_offset_pct": round(float(np.percentile(np.abs(offsets[i]), 95)), 2),
            "p95_step_px": round(float(np.percentile(np.abs(np.diff(centres[i])), 95)), 2),
            "p95_step_change_px": round(
                float(np.percentile(np.abs(np.diff(centres[i], 2)), 95)), 2
            ),
            "clipped_frames": clipped[i],
        }
        for i, name in enumerate(names)
    }
