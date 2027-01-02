"""Bounded recovery when only legs are visible at the top of the sensor."""

from dataclasses import dataclass

from autoptz.engine.pipeline.framing import (
    KP_LEFT_HIP,
    KP_LEFT_KNEE,
    KP_RIGHT_HIP,
    KP_RIGHT_KNEE,
    Keypoints,
)
from autoptz.engine.runtime.messages import TrackInfo


@dataclass
class HeadRecovery:
    track_id: int | None = None
    started: float = 0
    last: float = 0
    confirmed: bool = False

    def observe(
        self,
        track: TrackInfo,
        tracks: list[TrackInfo] | None,
        kps: Keypoints | None,
        height: int,
        now: float,
    ) -> None:
        """Called once per new pose estimate. Never aim at the legs themselves."""
        b = track.bbox
        if self.track_id != track.track_id or b.y1 > 0.05 * height or track.lost:
            self.track_id = None
        if track.lost or b.y1 > 0.05 * height:
            return
        if not kps or len(kps) < 17:
            self.last = float("-inf")
            self.confirmed = False
            return
        if any(p.usable() for p in kps[:7]):
            # Head or shoulder evidence restores normal composition.
            self.track_id = None
            return

        def pair(i: int) -> bool:
            a, c = kps[i], kps[i + 2]
            return (
                a.y < 0.35 * height
                and c.y - a.y > 0.06 * height
                and all(
                    p.usable(0.55) and b.x1 <= p.x <= b.x2 and b.y1 <= p.y <= b.y2 for p in (a, c)
                )
            )

        # Require the same upright segment on both legs and no competing box.
        if not (
            (pair(KP_LEFT_HIP) and pair(KP_RIGHT_HIP))
            or (pair(KP_LEFT_KNEE) and pair(KP_RIGHT_KNEE))
        ):
            self.last = float("-inf")
            self.confirmed = False
            return
        if any(
            t.track_id != track.track_id
            and not t.lost
            and t.bbox.x1 < b.x2
            and t.bbox.x2 > b.x1
            and t.bbox.y1 < b.y2
            and t.bbox.y2 > b.y1
            for t in tracks or ()
        ):
            if self.track_id is None:
                self.track_id = track.track_id
                self.started = now
            self.last = float("-inf")
            self.confirmed = False
            return
        self.confirmed = self.track_id == track.track_id and 0 < now - self.last <= 0.40
        if self.track_id is None:
            self.track_id = track.track_id
            self.started = now
        self.last = now

    def action(self, track_id: int | None, now: float) -> str:
        if track_id is None or self.track_id != track_id:
            return ""
        if self.confirmed and 0 <= now - self.last <= 0.30 and now - self.started <= 1.25:
            return "raise"
        return "hold"
