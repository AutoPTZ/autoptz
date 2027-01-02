"""Pydantic config models for AutoPTZ v2.

All config objects are immutable (frozen) pydantic models so they can be
passed safely between threads and processes without defensive copying.

Cameras are addressed by stable UUID (`CameraConfig.id`) everywhere — never
by list position or a "current active" global.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from autoptz.config.display import display_address

# ── Helpers ───────────────────────────────────────────────────────────────────


def _new_id() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


# ── Hardware / EP prefs ───────────────────────────────────────────────────────


class HardwarePrefs(BaseModel, frozen=True):
    force_ep: str | None = None  # "CoreMLExecutionProvider", etc.; None = auto
    max_workers: int = Field(default=4, ge=1, le=32)
    # Inference precision. "auto" lets each accelerator pick (GPU EPs use FP16);
    # "fp32"/"fp16" force it; "int8" runs a dynamically-quantized detector (CPU win,
    # evaluate accuracy on your footage). CPU otherwise runs FP32.
    precision: Literal["auto", "fp32", "fp16", "int8"] = "auto"
    # Cap ORT intra-op threads per camera worker (None = auto: cores ÷ cameras, so
    # several cameras don't oversubscribe the CPU). Advanced override.
    intra_op_threads: int | None = Field(default=None, ge=1, le=256)


# ── Theme ─────────────────────────────────────────────────────────────────────


class ThemeConfig(BaseModel, frozen=True):
    name: Literal["dark", "light", "system"] = "dark"
    accent: str = "#3d9bff"  # hex colour token


# ── Source ────────────────────────────────────────────────────────────────────


class SourceConfig(BaseModel, frozen=True):
    type: Literal["usb", "rtsp", "onvif", "ndi", "synthetic"] = "usb"
    address: str = ""  # index (USB), URL (RTSP/ONVIF), name (NDI), content path/keyword (synthetic)
    unique_id: str | None = None  # stable device id (USB: AVFoundation uniqueID)
    source_label: str = ""  # friendly kind ("Built-in"/"Continuity Camera"/…)
    username: str = ""
    password: str = ""
    substream: bool = False
    fps: float = Field(default=30.0, gt=0.0, le=240.0)
    # Requested capture/compose size.  Honored by the synthetic source (AutoPTZ
    # Mark's resolution control), which composes frames at exactly this size; real
    # capture sources negotiate their own size and ignore these.  0 → source default.
    width: int = Field(default=0, ge=0, le=7680)
    height: int = Field(default=0, ge=0, le=4320)


# ── Reconnect ─────────────────────────────────────────────────────────────────


class ReconnectConfig(BaseModel, frozen=True):
    backoff_initial_s: float = Field(default=1.0, gt=0.0)
    backoff_max_s: float = Field(default=30.0, gt=0.0)
    stall_timeout_s: float = Field(default=5.0, gt=0.0)


# ── Tracking ──────────────────────────────────────────────────────────────────


class TrackingConfig(BaseModel, frozen=True):
    tracker: Literal["botsort", "deepocsort", "bytetrack"] = "botsort"
    # User-facing target-retention policy and the single per-camera ReID control.
    # ``stable`` uses appearance ReID (gated by the global "reid" feature) to hold
    # the selected target through occlusions/crossings; ``responsive`` follows the
    # freshest track with no ReID hold and less delay.  (Replaces the old separate
    # ``reid_enabled`` flag, which contradicted this mode; legacy configs that
    # still carry ``reid_enabled`` simply ignore it.)
    tracking_mode: Literal["stable", "responsive"] = "stable"
    detect_interval: int = Field(default=1, ge=1, le=30)
    # Appearance (OSNet) re-acquisition thresholds.  ``hi`` enters a recovery
    # lock, ``lo`` maintains it (hysteresis).  Tuned down from the original
    # 0.70/0.45 — body crops rarely clear 0.70, so recovery used to never fire;
    # 0.60/0.35 re-binds the right person while still rejecting interlopers.
    reid_threshold_hi: float = Field(default=0.60, ge=0.0, le=1.0)
    reid_threshold_lo: float = Field(default=0.35, ge=0.0, le=1.0)
    coast_window_ms: int = Field(default=300, ge=0)
    quality_floor: Literal["auto", "high", "balanced", "low"] = "auto"
    # "Framing" preset — the single user-facing control for how the shot is composed.
    # It sets the vertical aim point (how high up the person box the camera centres:
    # face / head & shoulders / upper body / whole person) and is mirrored into
    # ``ptz.zoom_framing`` to set how tightly auto-zoom frames the subject. The
    # horizontal aim is always the box centre. See ``AIM_REGION_FRACTION`` for the aim
    # fractions. (True arm/leg exclusion would need pose keypoints; this is the
    # pragmatic bbox-fraction approximation.)
    framing: Literal["face", "head_shoulders", "upper_body", "full_body"] = "upper_body"
    # Whether pose-aware aiming ignores arms/limbs and tracks the torso, or uses
    # the whole detection silhouette. Torso is the default because it prevents an
    # extended arm from pulling the PTZ aim point away from the person.
    aim_body_mode: Literal["torso", "full_silhouette"] = "torso"
    # Ignore people whose detection-box HEIGHT is smaller than this fraction of the
    # frame height — drops distant specks so the engine doesn't chase/save every
    # far-away person.  0.0 disables the gate.
    distant_people: bool = False
    min_detection_size_frac: float = Field(default=0.05, ge=0.0, le=1.0)
    # Unified "one backbone, two heads": use a single YOLO11-pose model that emits
    # person boxes AND keypoints in one forward pass (feeding both the tracker and
    # the pose-stable aim), instead of a separate detector + per-target pose pass.
    # Off by default — flip on (or set AUTOPTZ_UNIFIED_POSE=1) to validate; falls
    # back to the plain detector automatically if the pose model can't be built.
    unified_pose: bool = False
    # Flag-gated TargetAssociator: when True the fused associator (motion +
    # appearance + identity + pose cues) drives keep/switch/ambiguous in
    # ``_apply_target_lock`` instead of the existing heuristic path.  OFF by
    # default — flip on per-camera to validate before it becomes the default.
    use_target_associator: bool = False
    # Never run the detector and the pose pass on the same inference frame, so a
    # heavy detect tick and a heavy pose tick don't stack into a 200ms frame.
    stage_spread: bool = True
    # Center Stage multi-person *group framing* (digital crop path only). When ON
    # and more than one confident person is present WITHOUT an explicit locked
    # target, the digital framer frames the UNION of everyone's boxes (auto-widens
    # to keep the group in shot) instead of a single subject. An explicitly locked
    # target (by id or identity) always wins — it keeps following that one person.
    # Off by default → no behaviour change.
    group_framing: bool = False
    # Subtle digital lead-room ("nose room") for the Center Stage crop: bias the
    # crop centre toward the framed subject's motion so a walking subject sits a
    # touch back-of-centre. The offset is this gain × the EMA subject-centre
    # velocity, capped to a small fraction of the crop so it can't destabilise
    # framing. Conservative default (0.0 = off / centred, exactly as before).
    lead_room: float = Field(default=0.0, ge=0.0, le=1.0)


# Vertical aim point as a fraction of the person-box height measured from the TOP
# of the box (0.0 = top edge, 1.0 = bottom edge).  Consumed by the camera worker's
# ``_track_error`` to decide where inside the detection the PTZ should centre.
AIM_REGION_FRACTION: dict[str, float] = {
    "face": 0.10,  # head / face
    "head_shoulders": 0.22,
    "upper_body": 0.38,  # head + torso, robust to arm/leg motion (default)
    "full_body": 0.50,  # geometric centre (legacy behaviour)
}


# ── PTZ ───────────────────────────────────────────────────────────────────────


class PanTiltZoomLimits(BaseModel, frozen=True):
    pan_min: float = -1.0
    pan_max: float = 1.0
    tilt_min: float = -1.0
    tilt_max: float = 1.0
    zoom_min: float = 0.0
    zoom_max: float = 1.0


# Named auto-zoom framing presets (subject-height fractions live in the controller).
ZoomFraming = Literal["face", "head_shoulders", "upper_body", "full_body", "wide"]


class PtzPresetSlot(BaseModel, frozen=True):
    """UI metadata for one quick-recall PTZ preset slot.

    The actual pan/tilt/zoom lives in the camera's hardware preset memory (driven
    by the backend ``save_preset``/``goto_preset``); this only carries what the UI
    shows in the PTZ section: a short ``label`` and a ``thumbnail`` — a base64 /
    data-URI snapshot of the camera view captured when the preset was saved
    (``None`` until a snapshot is taken).  ``thumbnail`` is a *string* (not raw
    bytes) so it round-trips cleanly through the JSON-serialised camera config.
    """

    label: str = ""
    thumbnail: str | None = None


class PTZConfig(BaseModel, frozen=True):
    backend: Literal["auto", "ndi", "visca_ip", "visca_direct", "visca_usb", "onvif", "digital"] = (
        "auto"
    )
    # Preserve the last motor choice across a digital-only session.
    motor_backend: Literal["auto", "ndi", "visca_ip", "visca_direct", "visca_usb", "onvif"] = "auto"
    # One discovery pass on new profiles only. Saved motor choices always win.
    discover_framing: bool = False
    hybrid_framing: bool = False
    head_framing: bool = False
    headroom: float = Field(default=0.11, ge=0.04, le=0.35)
    framing_guide: bool = False
    show_movement_zones: bool = False
    # Horizontal single-person placement in output coordinates.
    shot_x: float = Field(default=0.5, ge=0.2, le=0.8)
    # Place the tracked point this far down the output. Zero follows the preset.
    shot_height: float = Field(default=0, ge=0, le=0.9)
    digital_auto_zoom: bool = True
    crop_zone_enabled: bool | None = None

    @property
    def hold_crop(self) -> bool:
        if self.crop_zone_enabled is None:
            return self.safe_zone_enabled or self.hybrid_framing
        return self.crop_zone_enabled

    crop_zone_w: float = Field(default=0.08, ge=0.03, le=0.9)
    crop_zone_h: float = Field(default=0.08, ge=0.03, le=0.9)
    address: str | None = None
    visca_transport: Literal["tcp", "udp"] = "tcp"
    # Older Direct profiles may have a hidden Traditional UDP preference.
    # Never switch a motor to datagrams without an explicit selection.
    direct_transport: Literal["tcp", "udp"] = "tcp"
    # VISCA-USB serial baud rate.  Most legacy Sony cameras are 9600; many newer
    # USB PTZ cameras run at 115200 and *silently ignore* every command at the
    # wrong rate.  Used by the ``visca_usb`` backend; the ``auto`` backend probes
    # for the right value during serial discovery (see ``engine.ptz.visca_serial``).
    baud: int = Field(default=9600, ge=1200, le=921600)
    max_pan_speed: float = Field(default=0.7, ge=0.0, le=1.0)
    max_tilt_speed: float = Field(default=0.7, ge=0.0, le=1.0)
    max_zoom_speed: float = Field(default=0.3, ge=0.0, le=1.0)
    # Slew-rate limit: the most the normalized pan/tilt command may change per
    # second.  Caps acceleration so the camera ramps up/down smoothly instead of
    # snapping to full speed on a sudden error (the "speeds out of nowhere" feel),
    # which matters most on fast NDI/VISCA heads.  0 disables (instant response).
    max_accel: float = Field(default=3.0, ge=0.0, le=50.0)
    # Dynamic "catch-up" speed (0..1): how much the camera speeds UP when the
    # subject is far from the target framing, easing back to the configured speed
    # near centre for precision.  0 = fixed speed (legacy); higher = faster
    # catch-up of off-centre / fast-moving subjects.  Scales the per-axis speed
    # ceiling by the normalized aim error, so it only adds speed where it helps
    # and never makes centred framing twitchy.  On by default.
    catch_up_speed: float = Field(default=0.6, ge=0.0, le=1.0)
    invert_pan: bool = False
    invert_tilt: bool = False
    deadzone_x: float = Field(default=0.05, ge=0.0, le=0.5)
    deadzone_y: float = Field(default=0.05, ge=0.0, le=0.5)
    # Nonlinear band: over this width (in normalised error units) just past the
    # dead-zone edge the effective gain ramps smoothly from 0 → 1 via a
    # smoothstep, so the response is C1-continuous at the edge (no slope
    # discontinuity).  0.0 reproduces the historic hard-knee behaviour exactly.
    nonlinear_band: float = Field(default=0.05, ge=0.0, le=0.5)
    kp: float = Field(default=0.6, ge=0.0)
    kd: float = Field(default=0.05, ge=0.0)
    kv: float = Field(default=0.1, ge=0.0)
    # Integral gain — removes steady-state offset when the subject holds a
    # constant-velocity drift the PD loop alone trails.  Opt-in (0 = PD only) and
    # anti-windup-clamped in the controller, so enabling it can't run away.
    ki: float = Field(default=0.0, ge=0.0)
    # Oscillation guard: when the pan/tilt command keeps flipping sign frame to
    # frame (hunting), automatically damp the output until it settles.  Pure
    # safety net — it can only reduce motion — so it's on by default.
    osc_guard: bool = True
    # Lead the aim point by the *measured* end-to-end loop latency (capture +
    # inference) in addition to ``lead_time_s``, so following compensates for how
    # long the pipeline actually takes on this machine, not a fixed guess.
    lead_time_auto: bool = True
    # Phase 0b — configured estimate of the camera-motor actuation lag (ms): the
    # delay between issuing a PTZ command and the camera physically starting to
    # move.  Not directly observable, so it's an operator-set estimate; it's the
    # final term of the true end-to-end lead (capture_age + command_send +
    # actuation) and is surfaced in telemetry as ``actuation_estimate_ms``.
    actuation_estimate_ms: float = Field(default=40.0, ge=0.0, le=1000.0)
    # Motion prediction: project the aim point forward by this many seconds using
    # the target's measured velocity, so the camera anticipates motion instead of
    # always chasing where the subject *was* (which reads as laggy following).
    lead_time_s: float = Field(default=0.15, ge=0.0, le=1.0)
    # Second-order (acceleration) prediction gain, 0..1.  When > 0 the lead also
    # extrapolates the change in the subject's velocity (½·a·lead²·gain), so the
    # camera anticipates a subject *starting* or *stopping* — sharper "leading"
    # feel — instead of only constant-velocity motion.  Opt-in (default 0 = off):
    # acceleration is noisier than velocity, so it wants per-rig tuning before use.
    predict_accel_gain: float = Field(default=0.0, ge=0.0, le=1.0)
    # Aim smoothing 0..1 (0 = most responsive, 1 = smoothest).  Maps to the
    # one-euro filter's minimum cutoff inside the controller; 0.5 ≈ the original.
    aim_smoothing: float = Field(default=0.5, ge=0.0, le=1.0)
    # Framing quiet zone: a rounded dead-zone around frame-centre. While the
    # subject stays inside the zone the PTZ holds still; beyond it, the adaptive
    # controller eases the subject back to the zone centre. ``safe_zone_w`` /
    # ``safe_zone_h`` are half-width / half-height as a fraction of the half-frame
    # (0.15 ≈ 15% either side of centre). Normal UI does not draw or expose this;
    # it is an internal anti-bobbing primitive for the controller.
    safe_zone_enabled: bool = True
    safe_zone_x: float = Field(default=0.0, ge=-0.9, le=0.9)
    safe_zone_y: float = Field(default=0.0, ge=-0.9, le=0.9)
    safe_zone_w: float = Field(default=0.15, ge=0.03, le=0.9)
    safe_zone_h: float = Field(default=0.22, ge=0.03, le=0.9)
    # Internal quiet-zone shape, 0 = rectangular … 1 = full oval.
    safe_zone_roundness: float = Field(default=1.0, ge=0.0, le=1.0)
    # Loss recovery: when the target is lost past the coast window, optionally
    # zoom OUT (this speed) for up to ``reacquire_window_s`` to widen the view and
    # re-find the subject.  Default OFF — yanking the crop wide on every brief
    # drop reads as "the camera keeps pulling back"; instead it holds the framing
    # and waits.  Set >0 to opt into auto-widen-to-reacquire.
    loss_zoom_out: float = Field(default=0.0, ge=0.0, le=1.0)
    reacquire_window_s: float = Field(default=4.0, ge=0.0, le=30.0)
    # 2.2 reliability default: hold optical/digital zoom fixed unless the user
    # explicitly opts into automatic zooming. Pan/tilt tracking is much easier to
    # stabilize when zoom is not also changing the image scale.
    auto_zoom: bool = False
    zoom_framing: ZoomFraming = "upper_body"
    soft_limits: PanTiltZoomLimits | None = None
    # Ego-motion compensation: subtract the camera's *own* induced image motion
    # (measured by background optical flow, with a learned command→image gain as
    # fallback) from the aim-error velocity, so the feed-forward tracks the
    # subject's WORLD motion instead of chasing the frame shift the camera caused.
    # This is what keeps following stable when the subject and the camera move at
    # the same time; off restores the legacy contaminated-velocity behaviour.
    ego_comp_enabled: bool = True
    # Run the (CPU-heavy) ego-motion optical flow every Nth inference frame and
    # reuse a decayed estimate in between. 1 = every frame (old behaviour); 3 is
    # a good default (flow is slow-changing relative to 30fps).
    ego_comp_interval: int = Field(default=3, ge=1, le=10)
    # Upper bound on the learned command→image gain (normalised img-vel per unit
    # command); clamps the online regression so a bad sample can't run away.
    ego_comp_gain_max: float = Field(default=8.0, ge=0.0, le=64.0)
    # Dead-time (Smith predictor) compensation: learn the camera's command→video
    # delay + gain from observed motion and correct the follow error for motion
    # already commanded but not yet visible. Stops the swing-past/ring on network
    # PTZs (NDI measured ~0.6 s). Inactive until the fit is confident.
    deadtime_comp_enabled: bool = True
    # Move/settle: the subject must stay outside the hold zone this long before a
    # move starts (rejects aim blips). Large offsets / frame-edge still move now.
    move_confirm_ms: int = Field(default=300, ge=0, le=2000)
    # Head-anchored tilt: tilt follows the (stable) head position; the torso/box
    # framing offset is only low-passed in, so box-bottom/pose flicker can't tilt.
    tilt_head_anchor: bool = True
    # Tilt only for sustained vertical shifts: tilt moves only while the MEDIAN
    # vertical error over this window is outside the zone (sit/stand), not for
    # bobbing / leaning / hands-up that averages out. 0 = off. Frame-edge: always.
    tilt_settle_ms: int = Field(default=1500, ge=0, le=5000)
    # Quick-recall hardware preset slots, shown in the Properties → PTZ section as
    # label + snapshot tiles.  Maps a slot index (0-based, 0..5) to a
    # :class:`PtzPresetSlot` (label + thumbnail); an absent slot is "empty" (no
    # preset saved).  This is UI metadata only — the actual position lives in the
    # camera's PTZ hardware preset memory, which the backend ``save_preset(slot)``
    # / ``goto_preset(slot)`` drive.  Round-trips through JSON (keys are coerced
    # back to ``int`` on load).
    preset_slots: dict[int, PtzPresetSlot] = Field(default_factory=dict)
    # Center Stage: emit the auto-framed crop as a virtual camera (Zoom/Teams/OBS,
    # this computer) and/or an NDI network source (any computer on the LAN).
    native_camera_out: bool = False
    # Exact name of a pre-installed Windows Unity Capture filter.
    unity_device: str = Field(default="", max_length=128)

    @model_validator(mode="before")
    @classmethod
    def _migrate_webcam_slots(cls, value: object) -> object:
        if isinstance(value, dict) and "native_camera_slot" in value:
            value = dict(value)
            old = value.pop("native_camera_slot")
            value.setdefault("native_camera_out", old in (1, 2, 3, 4))
        return value

    vcam_out: bool = False
    browser_out: bool = False
    browser_key: str = Field(default="", pattern=r"^(?:[0-9a-f]{32})?$", repr=False)
    ndi_out: bool = False
    ndi_output_name: str = ""  # "" → default "AutoPTZ <camera name>"
    digital_max_zoom: float = Field(default=0, ge=0, le=6)  # 0 uses framing preset
    digital_output_w: int = Field(default=1280, ge=320, le=3840)
    digital_output_h: int = Field(default=720, ge=240, le=2160)

    @field_validator("preset_slots", mode="before")
    @classmethod
    def _coerce_preset_slots(cls, v: object) -> object:
        """Coerce slot keys back to ``int`` and values to :class:`PtzPresetSlot`.

        Accepts the ``{slot: {label, thumbnail}}`` shape and an already-built
        ``PtzPresetSlot``.  JSON has no int keys, hence the key coercion.
        """
        if isinstance(v, dict):
            out: dict[int, PtzPresetSlot] = {}
            for key, val in v.items():
                try:
                    k = int(key)
                except (TypeError, ValueError):
                    continue
                if isinstance(val, PtzPresetSlot):
                    out[k] = val
                elif isinstance(val, dict):
                    out[k] = PtzPresetSlot(
                        label=str(val.get("label", "")),
                        thumbnail=val.get("thumbnail"),
                    )
            return out
        return v


class PTZPreset(BaseModel, frozen=True):
    id: str = Field(default_factory=_new_id)
    camera_id: str = ""
    idx: int
    name: str
    pan: float = 0.0
    tilt: float = 0.0
    zoom: float = 0.0
    native_preset: int | None = None

    @field_validator("name")
    @classmethod
    def _name_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("PTZPreset.name must not be blank")
        return v


# ── Target / framing intent ───────────────────────────────────────────────────


class TargetConfig(BaseModel, frozen=True):
    mode: Literal["identity", "manual", "off"] = "off"
    identity_id: str | None = None
    default_on_start: int | None = None  # preset idx to recall on startup


# ── Camera ────────────────────────────────────────────────────────────────────


class CameraConfig(BaseModel, frozen=True):
    id: str = Field(default_factory=_new_id)
    name: str
    source: SourceConfig = Field(default_factory=SourceConfig)
    enabled: bool = True
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    ptz: PTZConfig = Field(default_factory=PTZConfig)
    presets: list[PTZPreset] = Field(default_factory=list)
    target: TargetConfig = Field(default_factory=TargetConfig)
    reconnect: ReconnectConfig = Field(default_factory=ReconnectConfig)

    @field_validator("name")
    @classmethod
    def _name_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("CameraConfig.name must not be blank")
        return display_address(v)


# ── Layout ────────────────────────────────────────────────────────────────────


class TilePlacement(BaseModel, frozen=True):
    camera_id: str
    x: int = 0
    y: int = 0
    w: int = 1
    h: int = 1
    z: int = 0
    visible: bool = True


class Layout(BaseModel, frozen=True):
    id: str = Field(default_factory=_new_id)
    name: str
    tiles: list[TilePlacement] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Layout.name must not be blank")
        return v


# ── Identity ──────────────────────────────────────────────────────────────────


class IdentityRecord(BaseModel, frozen=True):
    id: str = Field(default_factory=_new_id)
    name: str
    embeddings: list[bytes] = Field(default_factory=list)
    # The chosen profile photo (one of ``thumbnails``, or a standalone crop).
    thumbnail: bytes | None = None
    # Candidate face crops captured during recognition; the user picks one as the
    # profile photo when registering, and can re-pick later.  Persisted alongside
    # the identity (see ``identity_photos`` in the store).
    thumbnails: list[bytes] = Field(default_factory=list)
    # Whether the engine should actively match/follow this identity.  Labeled
    # (named) identities default enabled; auto-harvested ones are created
    # disabled until a human names them.
    enabled: bool = True
    # False = auto-harvested/unlabeled (an in-memory "Person N" awaiting a name).
    # Retention policy: only *labeled* identities are persisted to the DB.
    labeled: bool = True
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @field_validator("name")
    @classmethod
    def _name_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("IdentityRecord.name must not be blank")
        return v


# ── Top-level app config ──────────────────────────────────────────────────────


class AppConfig(BaseModel, frozen=True):
    theme: ThemeConfig = Field(default_factory=ThemeConfig)
    active_layout_id: str = ""
    hardware: HardwarePrefs = Field(default_factory=HardwarePrefs)
    cameras: list[CameraConfig] = Field(default_factory=list)

    def with_camera(self, cam: CameraConfig) -> AppConfig:
        """Return a new AppConfig with *cam* upserted (replace by id or append)."""
        cameras = [c for c in self.cameras if c.id != cam.id] + [cam]
        return self.model_copy(update={"cameras": cameras})

    def without_camera(self, camera_id: str) -> AppConfig:
        """Return a new AppConfig with the given camera removed."""
        return self.model_copy(update={"cameras": [c for c in self.cameras if c.id != camera_id]})
