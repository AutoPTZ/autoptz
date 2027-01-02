"""Head-anchored tilt: the PTZ tilt error must not jump when the aim blend does.

Field data (live NDI PTZ, 2026-11-26, camera static, subject standing): the
fused torso/box aim that drives tilt jumped >0.1 half-frame in 10% of samples
(p99 279 px) while the box top (head) moved at most 5.5 px. 12 of 26 camera
moves in that session started on such a jump.
"""

from __future__ import annotations

import numpy as np

from autoptz.config.models import CameraConfig, SourceConfig
from autoptz.engine.camera_worker import CameraWorker
from autoptz.engine.runtime.messages import BBox, TrackInfo

H, W = 1080, 1920
FRAME = np.zeros((H, W, 3), dtype=np.uint8)


def _worker(**ptz) -> CameraWorker:
    cfg = CameraConfig(id="tilt-1", name="Tilt", source=SourceConfig(type="ndi", address="ndi://X"))
    if ptz:
        cfg = cfg.model_copy(update={"ptz": cfg.ptz.model_copy(update=ptz)})
    w = CameraWorker("tilt-1", cfg, lambda _m: None)
    w._torso_stable_box = lambda _tid: None  # no pose cached → box-top reference
    return w


def _track(y1: float, y2: float, tid: int = 5) -> TrackInfo:
    return TrackInfo(track_id=tid, bbox=BBox(x1=800, y1=y1, x2=1100, y2=y2), is_target=True)


def test_fused_aim_flicker_with_still_head_barely_moves_tilt_error() -> None:
    w = _worker()
    outs = []
    t = 100.0
    for i in range(60):  # 2 s at 30 Hz
        # Box bottom flickers (occlusion) and the fused aim jumps ±0.25 with it…
        y2 = 1000.0 if i % 2 else 700.0
        raw_ey = 0.10 if i % 2 else 0.35
        (_ex, ey) = w._head_anchored_tilt(_track(300.0, y2), (0.0, raw_ey), FRAME, t)
        outs.append(ey)
        t += 1 / 30
    # Raw signal jumps 0.25 every tick; the tilt error may only drift slowly
    # toward the average framing — no tick-to-tick jumps.
    steps = [abs(b - a) for a, b in zip(outs, outs[1:], strict=False)]
    assert max(steps) < 0.01


def test_real_head_motion_passes_through_immediately() -> None:
    w = _worker()
    t = 100.0
    for _ in range(30):
        w._head_anchored_tilt(_track(300.0, 1000.0), (0.0, 0.2), FRAME, t)
        t += 1 / 30
    before = w._head_anchored_tilt(_track(300.0, 1000.0), (0.0, 0.2), FRAME, t)[1]
    # Subject sits down: the whole box drops 162 px (0.3 half-frame) in one tick.
    after = w._head_anchored_tilt(_track(462.0, 1162.0), (0.0, -0.1), FRAME, t + 1 / 30)[1]
    assert after - before < -0.27


def test_slow_framing_offset_is_still_honoured() -> None:
    """The fused aim's *average* placement (framing) is kept, just low-passed."""
    w = _worker()
    t = 100.0
    out = 0.0
    for _ in range(300):  # 10 s
        out = w._head_anchored_tilt(_track(300.0, 1000.0), (0.0, 0.25), FRAME, t)[1]
        t += 1 / 30
    assert abs(out - 0.25) < 0.01


def test_clipped_head_tilts_gently_up_regardless_of_aim_noise() -> None:
    """Live (392-408 s): head out of frame for 15 s, the fused aim jumped
    -0.7 ↔ +0.6 (even off-frame, -1.5) and tilt went up and down. With the head
    clipped, the only sensible move is a gentle, steady tilt UP to reveal it."""
    w = _worker()
    outs = []
    t = 100.0
    for i in range(30):
        raw = (0.0, 0.6 if i % 2 else -0.7)
        outs.append(w._head_anchored_tilt(_track(0.0, 600.0 + 10 * (i % 3)), raw, FRAME, t)[1])
        t += 1 / 30
    assert all(o > 0.2 for o in outs)  # always up, enough to leave the hold zone
    assert max(outs) - min(outs) < 1e-9  # and perfectly steady


def test_subject_filling_the_frame_holds_tilt() -> None:
    w = _worker()
    assert w._head_anchored_tilt(_track(0.0, 1075.0), (0.1, -0.7), FRAME, 100.0) == (0.1, 0.0)


def test_unclipping_resumes_head_anchoring_without_a_jump() -> None:
    w = _worker()
    w._head_anchored_tilt(_track(0.0, 600.0), (0.0, -0.7), FRAME, 100.0)
    first = w._head_anchored_tilt(_track(40.0, 640.0), (0.0, 0.3), FRAME, 100.0 + 1 / 30)
    # fresh start on the raw error once the head is visible
    assert first[0] == 0.0 and abs(first[1] - 0.3) < 1e-9


def test_new_target_track_starts_from_its_own_raw_error() -> None:
    w = _worker()
    t = 100.0
    for _ in range(30):
        w._head_anchored_tilt(_track(300.0, 1000.0, tid=5), (0.0, 0.2), FRAME, t)
        t += 1 / 30
    first = w._head_anchored_tilt(_track(500.0, 900.0, tid=9), (0.0, -0.3), FRAME, t)
    assert first == (0.0, -0.3)


def test_can_be_disabled() -> None:
    w = _worker(tilt_head_anchor=False)
    assert w._head_anchored_tilt(_track(300.0, 700.0), (0.1, 0.35), FRAME, 100.0) == (0.1, 0.35)


def test_hybrid_headroom_preserves_clipped_head_guard() -> None:
    w = _worker(backend="ndi", hybrid_framing=True, head_framing=True, headroom=0.12)
    w._last_digital_crop_rect = (320, 180, 1280, 720)
    # A 720 px crop with a centred sensor window starts at y=180.
    # Its desired crown is 12% of 720 below that.
    err = (0.1, -0.7)
    composed = w._head_anchored_tilt(_track(266.4, 870), err, FRAME, 100.0)
    assert abs(composed[1]) < 1e-6
    assert w._head_anchored_tilt(_track(0, 1075), err, FRAME, 100.1) == (0.1, 0.0)
    plain = _worker()
    clipped = _track(0, 630)
    assert w._head_anchored_tilt(clipped, err, FRAME, 100.2) == plain._head_anchored_tilt(
        clipped, err, FRAME, 100.2
    )


def test_horizontal_placement_scales_with_actual_crop_width():
    for hybrid, expected in ((False, 0.30), (True, 0.15)):
        w = _worker(shot_x=0.35, hybrid_framing=hybrid)
        w._last_digital_crop_rect = (480, 270, 960, 540)
        x, _ = w._head_anchored_tilt(_track(240, 950), (0.0, 0.0), FRAME, 1)
        assert abs(x - expected) < 1e-6
        x, _ = w._head_anchored_tilt(_track(240, 950), (-expected, 0.0), FRAME, 2)
        assert abs(x) < 1e-6


def _legs():
    from autoptz.engine.pipeline.framing import Keypoint

    return [Keypoint(0, 0, 0)] * 13 + [Keypoint(x, y, 0.85) for y in (100, 320) for x in (890, 990)]


def test_lower_body_requires_two_clear_samples_and_times_out():
    from autoptz.engine.pipeline.head_recovery import HeadRecovery

    r = HeadRecovery()
    t = _track(0, 400)
    for at in (1.0, 1.1):
        r.observe(t, [t, _track(0, 400, 6)], _legs(), H, at)
        assert r.action(5, at) == "hold"
    r = HeadRecovery()
    r.observe(t, [t], _legs(), H, 2)
    assert r.action(5, 2) == "hold"
    r.observe(t, [t], _legs(), H, 2.1)
    assert r.action(5, 2.1) == "raise"
    assert not r.action(6, 2.1)
    r.observe(t, [t], None, H, 2.15)
    r.observe(t, [t], _legs(), H, 2.2)
    assert r.action(5, 2.2) == "hold"
    r.observe(t, [t], _legs(), H, 2.25)
    assert r.action(5, 2.25) == "raise"
    assert r.action(5, 2.6) == "hold"
    for at in (3.3, 3.4):
        r.observe(t, [t], _legs(), H, at)
        assert r.action(5, at) == "hold"
    visible = _legs()
    visible[0] = visible[13]
    r.observe(t, [t], visible, H, 3.5)
    assert not r.action(5, 3.5)
    for at in (4.0, 4.1):
        r.observe(_track(90, 400), [], _legs(), H, at)
        assert not r.action(5, at)


def test_collapsed_lock_can_recover_without_pan_or_zoom():
    from unittest.mock import Mock

    w = _worker(head_framing=True)
    w._ptz = Mock(last_cmd_send_ms=lambda: 0)
    w._tracking_enabled = True
    w._target_track_id = 5
    w._target_h_ref = 0.95
    w._pose_probed = True
    w._pose = Mock(available=True)
    w._pose.estimate.return_value = _legs()
    w._features["pose"] = True
    w._publish_ptz = Mock()
    t = _track(0, 400)
    for now in (10.0, 10.25):
        w._annotate_target_aim([t], FRAME, now)
        w._drive_ptz_auto([t], FRAME, now)
    args = w._publish_ptz.call_args.args
    assert args[1:] == ((0.0, 0.35), (0.0, 0.0), 0.0)
    w._features["pose"] = False
    w._drive_ptz_auto([t], FRAME, 10.3)
    assert not w._publish_ptz.call_args.kwargs["track_active"]
