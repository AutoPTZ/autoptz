"""Center Stage auto-framer — compute a smoothed crop that frames the target.

Driving the digital crop through the physical PTZ velocity controller did not
work (its conservative auto-zoom never engaged). This computes the crop directly
from the target's bounding box each frame instead — centre on the subject, size
the crop so the subject fills a configured fraction of it, match the output
aspect ratio, clamp inside the frame, and EMA-smooth so it does not jitter.

The crop can widen to the whole frame when ``max_frac`` is 1. It stays above
``min_frac`` (so a far subject doesn't over-zoom into a blurry postage stamp).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

from autoptz.engine.composition import zone_norm


def _glide(error: float, velocity: float, omega: float, dt: float) -> tuple[float, float]:
    """Exact critically damped step. Units are pixels and 30 Hz periods."""
    tail = exp(-omega * dt)
    slope = velocity - omega * error
    return error + (slope * dt - error) * tail, (velocity - omega * slope * dt) * tail


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


# Default in-crop placement for a dot-anchored crop: dot horizontally centred,
# vertically at the upper-body composition point.  Callers pass a per-preset
# placement; this is only the fallback.
_DEFAULT_ANCHOR_PLACE = (0.5, 0.38)


def union_bbox(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    """The smallest ``(x1, y1, x2, y2)`` box covering every box in *boxes*.

    Used for multi-person *group framing*: pass the bboxes of the confident
    people and frame the union so the auto-zoom widens to keep everyone in shot.
    Returns ``None`` for an empty list (the caller falls back to the single
    target / full-frame path). A single box round-trips unchanged.
    """
    if not boxes:
        return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return (float(x1), float(y1), float(x2), float(y2))


def desired_crop(
    bbox: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
    *,
    out_aspect: float,
    fill: float,
    min_frac: float,
    max_frac: float,
    headroom: float = 0.10,
    fit_width: bool = False,
    anchor_xy: tuple[float, float] | None = None,
    anchor_place: tuple[float, float] = _DEFAULT_ANCHOR_PLACE,
) -> tuple[float, float, float, float]:
    """The crop ``(x, y, w, h)`` (pixels) that frames *bbox*.

    ``fill`` = the fraction of the crop height the subject should occupy (smaller
    fill → looser shot). The resulting crop height is then constrained to
    ``[min_frac, max_frac]`` of the frame height. A 1.0 maximum allows the
    full sensor height when the output aspect permits it. ``out_aspect`` keeps
    the crop matching the output so the resize doesn't distort. ``headroom`` lifts
    the centre so the head sits a little below the top.

    By default the crop is sized *height-only* from the subject height (a tall
    single person frames exactly as before, and an arms-spread / T-pose single box
    is NOT zoomed out). ``fit_width=True`` additionally grows the crop so its
    aspect-locked width covers the subject *width* too — used only for the
    multi-person *group framing* union, so the crop auto-widens to keep everyone
    in shot (still aspect-locked and capped at ``max_frac``). Single-person /
    non-group framing keeps ``fit_width=False`` for byte-identical prior behaviour.

    ``anchor_xy`` is the tracking DOT (the aim point, frame pixels).  When given,
    the crop is **dot-anchored**: *bbox* only sizes it, and the crop is placed so
    the dot sits at ``anchor_place`` — ``(x_frac, y_frac)`` of the crop, e.g.
    ``(0.5, 0.26)`` = horizontally centred, upper-third for a face shot —
    continuously, every call.  This is the Center Stage contract: the output
    composes the dot; move and the crop glides to re-compose (clamped at the
    frame edges).  ``None`` keeps the classic box-centred + headroom placement
    (group unions / callers without an aim point).
    """
    bx1, by1, bx2, by2 = (float(v) for v in bbox)
    subj_h = max(1.0, by2 - by1)
    subj_w = max(1.0, bx2 - bx1)
    cx = (bx1 + bx2) * 0.5
    cy = (by1 + by2) * 0.5
    fw, fh = float(frame_w), float(frame_h)

    # Size the crop to the subject, then constrain it to a window of the frame.
    # Height from the subject height. Only when ``fit_width`` is set (the group
    # union path) do we ALSO grow the crop height so its aspect-locked width covers
    # a wide subject — the single-person default stays strictly height-driven so it
    # never zooms out more than before. ``max_frac`` then caps the result.
    fill_c = _clamp(fill, 0.1, 1.0)
    ch = subj_h / fill_c
    if fit_width:
        ch_for_width = (subj_w / fill_c) / out_aspect
        ch = max(ch, ch_for_width)
    ch = _clamp(ch, min_frac * fh, max_frac * fh)
    cw = ch * out_aspect
    # If that is wider than the frame, cap width (keeps aspect; only happens for
    # very wide outputs — with max_frac < 1 the height stays within the frame).
    if cw > fw:
        cw, ch = fw, fw / out_aspect

    if anchor_xy is not None:
        # Dot-anchored: place the crop so the tracking dot sits at anchor_place.
        px, py = anchor_place
        x = _clamp(anchor_xy[0] - cw * px, 0.0, max(0.0, fw - cw))
        y = _clamp(anchor_xy[1] - ch * py, 0.0, max(0.0, fh - ch))
        return (x, y, cw, ch)
    cy_adj = cy - headroom * ch
    x = _clamp(cx - cw * 0.5, 0.0, max(0.0, fw - cw))
    y = _clamp(cy_adj - ch * 0.5, 0.0, max(0.0, fh - ch))
    return (x, y, cw, ch)


@dataclass
class DigitalFramer:
    """Stateful EMA-smoothed wrapper around :func:`desired_crop`.

    Position (x, y) and size (w, h) are smoothed *separately* so detector-height
    flicker doesn't cause visible zoom breathing:

    * **Position dead-zone** (``deadzone``) — the crop centre only re-targets when
      the desired centre has moved more than ``deadzone`` of the current crop's
      width/height. Inside the band the centre is *held* (a stationary subject
      with normal bbox noise produces a still frame). Hysteresis: once the centre
      is moving it keeps following until the desired centre is back inside a
      *tighter* inner band (``deadzone * _INNER_BAND_FRAC``), so it does not
      chatter on the boundary.
    * **Size smoothing** (``size_smooth``) eases w/h at its own, slower constant,
      and a **size dead-band** (``size_deadband``) ignores size changes under a
      few percent so small height flicker leaves the zoom untouched.

    ``deadzone=0.0`` with ``size_smooth == smooth`` and ``size_deadband=0.0``
    reproduces the original uniform-EMA behaviour exactly.
    """

    out_aspect: float = 16.0 / 9.0
    fill: float = 0.70
    min_frac: float = 0.34
    max_frac: float = 0.78  # crop is at most this fraction of the frame (always crops)
    smooth: float = 0.18  # EMA weight toward the desired crop CENTRE each frame
    size_smooth: float = 0.08  # slower EMA weight for crop SIZE (w, h) → calmer zoom
    deadzone: float = 0.04  # hold centre while desired moves < this frac of crop w/h
    # Optional per-axis thresholds as fractions of the visible crop.
    hold_roundness: float = 1.0
    hold_xy: tuple[float, float] | None = None
    size_deadband: float = 0.03  # ignore size changes under this fraction
    headroom: float = 0.10
    # Digital lead-room ("nose room"): bias the crop CENTRE in the direction of the
    # subject's motion so a walking subject sits a touch back-of-centre rather than
    # trailing the edge. The offset is ``lead`` × the EMA subject-centre velocity
    # (px/frame), capped to ``_LEAD_MAX_FRAC`` of the crop so it can never
    # destabilise framing. ``lead=0.0`` reproduces the prior centred behaviour.
    lead: float = 0.0  # default OFF/very subtle; 0 = no lead-room
    lead_smooth: float = 0.2  # EMA weight for the subject-centre velocity estimate
    _crop: tuple[float, float, float, float] | None = None
    _bounds: tuple[int, int] | None = None
    _following: bool = False  # hysteresis: True once the centre is being tracked
    _prev_subj_c: tuple[float, float] | None = None  # last subject centre (for velocity)
    _subj_vel: tuple[float, float] = (0.0, 0.0)  # EMA of subject-centre velocity

    # Once moving, keep following until the desired centre is back inside this
    # (tighter) fraction of the dead-zone band — prevents boundary chatter.
    _INNER_BAND_FRAC: float = 0.5
    # Lead-room offset is capped to this fraction of the crop width/height so a
    # fast subject can never shove the framing more than a gentle nudge off-centre.
    _LEAD_MAX_FRAC: float = 0.12

    subject_top: float | None = None
    subject_bottom: float | None = None
    # Emergency floor while the slower, normal zoom filter catches up.
    protected_height: float = 0.0
    _last_time: float | None = None
    _periods: float = 1.0

    # Production follows with continuous velocity. Keep the simple EMA for
    # callers that explicitly tune its per-frame weights.
    glide: bool = False
    _vx: float = 0.0
    _vy: float = 0.0
    _vh: float = 0.0
    _missing_since: float | None = None
    _return_since: float | None = None
    _return_until: float | None = None
    _tighten_after: float = 0.0
    zoom_floor: float = 0.0
    _portrait_key: tuple[int, str, int] | None = None
    _portrait_time: float = 0.0
    _portrait: tuple[float, float] | None = None

    def fit_visible_body(self, height: int, top: float, bottom: float) -> None:
        """Keep the entire visible person in shot, including a seated subject."""
        self._portrait = None
        self.subject_bottom = bottom
        span = max(1.0, bottom - top)
        # Keep extra room for movement during an eased zoom.
        desired = span / max(0.1, 1.0 - self.headroom - (0.13 if self.glide else 0.06))
        self.min_frac = self.max_frac = min(1.0, max(self.min_frac, desired / height))
        self.protected_height = max(
            self.zoom_floor, span if self.glide else span / max(0.1, 1.0 - self.headroom)
        )

    def auto_size(
        self,
        height: int,
        target_top: float,
        target_bottom: float,
        key: tuple[int, str, int] | None,
        portrait: tuple[float, float] | None,
    ) -> None:
        """Choose a shot size, bridging short pose gaps only for the same person and shot."""
        now = self._last_time or 0.0
        if key is None or key != self._portrait_key or now - self._portrait_time > 0.45:
            self._portrait = None
        self._portrait_key = key
        if portrait is not None:
            self._portrait_time = now
            self._portrait = portrait

        top = self.subject_top if self.subject_top is not None else target_top
        usable = max(0.1, 1 - self.headroom)
        needed = (target_bottom - top) / usable
        # A torso model can project legs far below a desk. Only visible
        # pixels should ever force an immediate change in magnification.
        safety = min(height - top, target_bottom - top) * 0.5 / usable
        if self._portrait is not None:
            wanted, minimum = self._portrait
            needed = wanted / usable
            safety = minimum / usable
            self.min_frac = self.max_frac = min(1.0, max(self.min_frac, needed / height))
        else:
            self.max_frac = min(1.0, max(self.max_frac, needed / height))
            if self.subject_top is not None:
                self.min_frac = min(1.0, max(self.min_frac, needed / height))
        if self.subject_top is not None:
            self.protected_height = max(safety, self.zoom_floor)

    def begin_frame(self, now: float) -> None:
        """Keep response time constant at different preview and output rates."""
        self._periods = (
            1.0 if self._last_time is None else _clamp((now - self._last_time) * 30, 0.01, 3.0)
        )
        self._last_time = now

    def reset(self) -> None:
        self.subject_top = None
        self.subject_bottom = None
        self._portrait = None
        self._portrait_key = None
        self._missing_since = self._return_since = None
        self._return_until = None
        self._tighten_after = 0.0
        self._vx = self._vy = self._vh = 0.0
        self._crop = None
        self._following = False
        self._prev_subj_c = None
        self._subj_vel = (0.0, 0.0)

    def set_sensor_size(self, w: int, h: int) -> None:
        if self._bounds != (w, h):
            # The caller has already provided the crown for the new frame.
            top = self.subject_top
            self.reset()
            self.subject_top = top
            self._bounds = w, h

    def frame_for(
        self,
        bbox: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        *,
        fit_width: bool = False,
        anchor_xy: tuple[float, float] | None = None,
        anchor_place: tuple[float, float] = _DEFAULT_ANCHOR_PLACE,
    ) -> tuple[int, int, int, int]:
        """Smoothed integer crop framing *bbox*.

        ``fit_width=True`` widens the crop to cover a wide subject (the group-union
        box); the default keeps the prior height-only sizing for single people.
        ``anchor_xy`` switches to dot-anchored placement — the crop composes the
        tracking dot at ``anchor_place`` — see :func:`desired_crop`.
        """
        self.set_sensor_size(frame_w, frame_h)
        self._missing_since = None
        tgt = desired_crop(
            bbox,
            frame_w,
            frame_h,
            out_aspect=self.out_aspect,
            fill=self.fill,
            min_frac=self.min_frac,
            max_frac=self.max_frac,
            headroom=self.headroom,
            fit_width=fit_width,
            anchor_xy=anchor_xy,
            anchor_place=anchor_place,
        )
        if self.subject_top is not None and anchor_xy is not None:
            x, y, w, h = tgt
            y = min(y, max(0.0, self.subject_top - self.headroom * h))
            tgt = (x, y, w, h)
        tgt = self._apply_lead(bbox, tgt, frame_w, frame_h)
        # On re-entry a head can first appear well outside the held shot.
        # Approach it continuously instead of snapping to the edge guard.
        previous = self._crop
        result = self._step(tgt)
        if self.subject_top is not None and self._crop is not None:
            # During a fast approach the slow zoom filter can lag behind the
            # subject. Protect the crown even inside the movement deadband.
            x, y, w, h = self._crop
            # Headroom is a composition target. Only intervene immediately
            # when the actual crown is about to leave the frame.
            margin = min(self.headroom, 0.015) if self.glide else self.headroom
            ceiling = max(0.0, self.subject_top - margin * h)
            safe_y = min(y, ceiling)
            if self.subject_bottom is not None:
                safe_y = min(frame_h - h, max(safe_y, self.subject_bottom - h))
            if safe_y != y:
                self._vy = 0.0
                self._crop = (x, safe_y, w, h)
                result = (result[0], round(safe_y), result[2], result[3])
        if self._return_until is not None and previous is not None:
            return self._ease_return(previous, frame_w, frame_h)
        return result

    def _ease_return(
        self, previous: tuple[float, float, float, float], frame_w: int, frame_h: int
    ) -> tuple[int, int, int, int]:
        """Limit even the final crown and feet corrections during reacquisition."""
        assert self._crop is not None
        x, y, w, h = self._crop
        px, py, pw, ph = previous
        step = 0.025 * self._periods
        dx = x + (w - pw) / 2 - px
        dy = y + (h - ph) / 2 - py
        max_h = ph * exp(0.027 * self._periods)
        if h <= max_h and abs(dx) <= pw * step and abs(dy) <= ph * step:
            if (self._last_time or 0.0) >= (self._return_until or 0.0):
                self._return_until = None
        else:
            h = min(h, max_h)
            w = h * self.out_aspect
            x = px + (pw - w) / 2 + _clamp(dx, -pw * step, pw * step)
            y = py + (ph - h) / 2 + _clamp(dy, -ph * step, ph * step)
            x = _clamp(x, 0, max(0, frame_w - w))
            y = _clamp(y, 0, max(0, frame_h - h))
            self._crop = (x, y, w, h)
        return round(x), round(y), round(w), round(h)

    def awaiting_return(self, missing: bool) -> bool:
        """Ignore isolated redetections, without delaying first acquisition."""
        if missing:
            self._return_since = None
            return True
        if self._missing_since is None:
            return False
        now = self._last_time or 0.0
        if self._return_since is None:
            self._return_since = now
        if now - self._return_since < 0.16:
            return True
        # A partial detection can be stable for several frames before the
        # entire person appears. Keep the limiter through that transition.
        self._return_until = now + 0.65
        self._tighten_after = now + 0.35
        self._missing_since = self._return_since = None
        return False

    def coast(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Hold, then widen about the last subject instead of panning to centre."""
        now = self._last_time or 0.0
        if self._missing_since is None:
            self._missing_since = now
            self._vx = self._vy = self._vh = 0.0
            self._prev_subj_c = None
            self._subj_vel = (0.0, 0.0)
        self.protected_height = 0.0
        if self._crop is None:
            return self.full_frame(frame_w, frame_h)
        x, y, w, h = self._crop
        elapsed = now - self._missing_since
        if elapsed > 1.15:
            # Keep the same optical centre until a sensor boundary intervenes.
            # A 2× shot takes about 2.6 seconds to return to wide.
            factor = min(
                frame_w / w,
                frame_h / h,
                exp(0.009 * self._periods * min(1.0, (elapsed - 1.15) / 0.4)),
            )
            x = _clamp(x - w * (factor - 1) / 2, 0, max(0, frame_w - w * factor))
            y = _clamp(y - h * (factor - 1) / 2, 0, max(0, frame_h - h * factor))
            w, h = w * factor, h * factor
            self._crop = (x, y, w, h)
        return round(x), round(y), round(w), round(h)

    def full_frame(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Ease the crop back toward the whole frame (no target to follow)."""
        self.set_sensor_size(frame_w, frame_h)
        self._return_until = None
        self._missing_since = self._return_since = None
        self._tighten_after = 0.0
        self.protected_height = 0.0
        # No subject to lead — forget the velocity so the next acquisition starts
        # clean instead of carrying stale motion.
        self._portrait = None
        self._prev_subj_c = None
        self._subj_vel = (0.0, 0.0)
        # Largest in-bounds shot with the output aspect. A 4:3 sensor must not
        # stretch into a 16:9 feed or report a crop wider than the sensor.
        h = min(float(frame_h), frame_w / self.out_aspect)
        w = h * self.out_aspect
        return self._step(((frame_w - w) / 2, (frame_h - h) / 2, w, h), recenter=True)

    def _apply_lead(
        self,
        bbox: tuple[float, float, float, float],
        tgt: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float, float, float]:
        """Offset the desired crop centre toward the subject's motion (nose room).

        Tracks an EMA of the subject-centre velocity (px/frame) and shifts the
        crop's top-left by ``lead × velocity``, capped to ``_LEAD_MAX_FRAC`` of the
        crop and re-clamped inside the frame. ``lead == 0`` is a no-op (returns
        *tgt* unchanged), so prior behaviour is exactly reproduced.
        """
        bx1, by1, bx2, by2 = bbox
        subj_c = ((bx1 + bx2) * 0.5, (by1 + by2) * 0.5)
        if self._prev_subj_c is not None:
            # Velocity is in pixels per 30 Hz tick even when the operator
            # switches between the monitor and a higher-rate output.
            dx = (subj_c[0] - self._prev_subj_c[0]) / self._periods
            dy = (subj_c[1] - self._prev_subj_c[1]) / self._periods
            a = 1 - (1 - _clamp(self.lead_smooth, 0.0, 1.0)) ** self._periods
            self._subj_vel = (
                self._subj_vel[0] + a * (dx - self._subj_vel[0]),
                self._subj_vel[1] + a * (dy - self._subj_vel[1]),
            )
        self._prev_subj_c = subj_c
        if self.lead <= 0.0:
            return tgt
        x, y, w, h = tgt
        ox = _clamp(
            self.lead * self._subj_vel[0], -self._LEAD_MAX_FRAC * w, self._LEAD_MAX_FRAC * w
        )
        oy = _clamp(
            self.lead * self._subj_vel[1], -self._LEAD_MAX_FRAC * h, self._LEAD_MAX_FRAC * h
        )
        x = _clamp(x + ox, 0.0, max(0.0, float(frame_w) - w))
        y = _clamp(y + oy, 0.0, max(0.0, float(frame_h) - h))
        return (x, y, w, h)

    def _step(
        self, tgt: tuple[float, float, float, float], *, recenter: bool = False
    ) -> tuple[int, int, int, int]:
        if self._crop is None:
            self._crop = tgt
            self._following = False
            x, y, w, h = self._crop
            return (int(round(x)), int(round(y)), max(1, int(round(w))), max(1, int(round(h))))

        cx, cy, cw, ch = self._crop
        tx, ty, tw, th = tgt

        # ── Size: ease ONE aspect-locked scalar, then derive the other ──────────
        # Easing w and h through INDEPENDENT dead-bands lets one axis cross while
        # the other freezes (because cw != ch), so the crop drifts off-aspect and
        # the fixed-size output resize stretches the subject. Ease HEIGHT through
        # the dead-band + slower size constant, then DERIVE width from the output
        # aspect so the crop stays locked on out_aspect every frame.
        eased = self._ease_size(ch, th)
        if self.glide:
            # Ease both ends of a zoom. A single noisy box cannot instantly
            # reverse the lens. Widen faster than we tighten.
            error = th - ch if eased != ch else 0.0
            dt = self._periods
            # Wait for a smaller detection to persist after a fast approach.
            # Otherwise each nod or hand gesture starts another zoom cycle.
            now = self._last_time or 0.0
            if error > 0.12 * ch:
                self._tighten_after = now + 0.55
            if error < 0 and now < self._tighten_after:
                error = 0.0
            _, speed = _glide(error, self._vh, 0.17 if error > 0 else 0.09, dt)
            # Limit relative speed so a 3× shot feels like a 1.2× shot.
            # Ramp the rate as well so a reversal does not jerk the picture.
            limit = ch * 0.003 * dt
            speed = _clamp(speed, self._vh - limit, self._vh + limit)
            speed = _clamp(speed, -0.010 * ch, 0.022 * ch)
            step = (speed + self._vh) * 0.5 * dt
            self._vh = speed
            eased = ch + step
            if self._bounds:
                eased = min(eased, self._bounds[1], self._bounds[0] / self.out_aspect)
            if eased < self.zoom_floor and th >= self.zoom_floor:
                eased = self.zoom_floor
            if abs(eased - ch - step) > 1e-6:
                self._vh = 0.0
        nh = max(min(th, self.protected_height), eased)
        if nh > eased:
            self._vh = 0.0
        nw = nh * self.out_aspect

        # ── Position (x, y): dead-zone hold + hysteresis on the crop CENTRE ─────
        # Compare the desired crop CENTRE to the held centre; the band scales with
        # the current crop size so it tracks the on-screen subject size.
        held_cx, held_cy = cx + cw * 0.5, cy + ch * 0.5
        des_cx, des_cy = tx + tw * 0.5, ty + th * 0.5
        dx, dy = self.hold_xy or (self.deadzone, self.deadzone)
        outer_x, outer_y = dx * cw, dy * ch
        moved_x, moved_y = abs(des_cx - held_cx), abs(des_cy - held_cy)

        distance = zone_norm(moved_x, moved_y, outer_x, outer_y, self.hold_roundness)
        if self._following:
            if distance <= self._INNER_BAND_FRAC**2:
                self._following = False
        elif distance > 1.0:
            self._following = True

        if self.glide:
            # Keep the previous velocity on release. It decays naturally
            # inside the hold zone, without a hard stop or a queued frame.
            follow = self._following or recenter
            ex = des_cx - held_cx if follow else 0.0
            ey = des_cy - held_cy if follow else 0.0
            sx, self._vx = _glide(ex, self._vx, 0.41, self._periods)
            sy, self._vy = _glide(ey, self._vy, 0.48, self._periods)
            nx = held_cx + sx - nw * 0.5
            ny = held_cy + sy - nh * 0.5
        elif self._following or recenter:
            a = 1 - (1 - self.smooth) ** self._periods
            # Follow the centre, not the corner. Size changes use a slower
            # filter and must never cause an unintended pan in the other axis.
            nx = held_cx + a * (des_cx - held_cx) - nw * 0.5
            ny = held_cy + a * (des_cy - held_cy) - nh * 0.5
        else:
            # Held: keep the existing top-left (the centre does not move). If the
            # size eased, re-anchor x/y so the *centre* stays put rather than the
            # corner — otherwise a size change would drift the held subject.
            nx = held_cx - nw * 0.5
            ny = held_cy - nh * 0.5

        # Ease the centre separately from size. A fast pan toward the edge can
        # otherwise leave the larger, still-shrinking crop partly off sensor.
        if self._bounds:
            width, height = self._bounds
            nx = _clamp(nx, 0.0, max(0.0, width - nw))
            ny = _clamp(ny, 0.0, max(0.0, height - nh))
        self._crop = (nx, ny, nw, nh)
        return (int(round(nx)), int(round(ny)), max(1, int(round(nw))), max(1, int(round(nh))))

    def _ease_size(self, cur: float, tgt: float) -> float:
        """Ease one crop dimension toward *tgt*: ignore sub-dead-band changes,
        otherwise EMA at the (slower) ``size_smooth`` constant."""
        # Reach the actual zoom stop. Holding just shy of 1× can leave
        # an off-centre crop even after tracking stops.
        widest = min(self._bounds[1], self._bounds[0] / self.out_aspect) if self._bounds else 0
        at_stop = abs(tgt - widest) < 0.01 or abs(tgt - self.zoom_floor) < 0.01
        if not at_stop and cur > 0.0 and abs(tgt - cur) <= self.size_deadband * cur:
            return cur
        # Tighten gently after a lean or a brief change in pose. Widen promptly.
        rate = self.size_smooth * 0.5 if self._portrait and tgt < cur else self.size_smooth
        return cur + (1 - (1 - rate) ** self._periods) * (tgt - cur)
