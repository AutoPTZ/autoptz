"""Adapter for experimental time-aware trackers. BoxMOT uses direct inference."""

from __future__ import annotations

from typing import Any

from autoptz.engine.pipeline.inference_scheduler import InferenceClient


def apply_scheduled(
    client: InferenceClient,
    tracker: Any,
    camera_id: str,
    frame: Any,
    frame_id: int,
    timestamp: float,
    fps: float,
    due: bool,
    filter_boxes: Any,
) -> tuple[list[Any], bool]:
    result = client.poll()
    if due:
        client.submit(frame_id, timestamp, frame)
    valid = bool(
        result
        and result.camera_id == camera_id
        and not result.error
        and result.frame_id < frame_id
        and 0 <= timestamp - result.capture_ts <= 0.25
    )
    if valid and result is not None:
        tracker.update(
            filter_boxes(result.detections, result.frame),
            result.frame,
            fps=fps,
            timestamp=result.capture_ts,
        )
    return tracker.update([], frame, fps=fps, timestamp=timestamp), valid
