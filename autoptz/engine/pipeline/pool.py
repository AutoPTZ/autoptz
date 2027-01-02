"""Process-wide shared inference pool: build the heavy models once, share them.

Why
---
Every camera previously built its **own** YOLO :class:`PersonDetector`, its own
insightface stack, and its own :class:`PoseEstimator`.  With several cameras that
multiplied the ONNX session count (and the model download / EP-init cost) by the
camera count for no benefit — the detector / face recogniser / pose estimator
are all *stateless* across cameras (the only per-camera state is the boxmot
**tracker**, which stays per-worker).  This module builds each heavy model
**once** for the whole app and hands the same instance to every worker.

Thread-safety
-------------
ONNX Runtime's ``InferenceSession.run`` is thread-safe, so the shared
:class:`PersonDetector` can be called concurrently from every camera thread
without a lock.  The insightface ``FaceAnalysis.get`` wrapper and the pose
``estimate`` path mutate a little internal scratch state, so the pool wraps those
two calls behind a :class:`threading.Lock` via thin **proxies** (see
:class:`_LockedFace` / :class:`_LockedPose`) — the worker calls them with the
exact same API as the bare objects.

Laziness & graceful degradation
-------------------------------
Each accessor (:meth:`InferencePool.detector` / :meth:`~.face` / :meth:`~.pose`)
builds its model on first use, caches the result (including a ``None`` failure so
it is not retried every tick), and returns ``None`` on any failure.  A missing
model / dependency therefore degrades exactly as the per-worker path did:
live-preview-only, no crash, one debug/info line.

The build logic mirrors what :mod:`autoptz.engine.camera_worker` did per-worker
(EP selection via :mod:`autoptz.engine.runtime.inference`, model-path resolution
via :class:`~autoptz.engine.runtime.models.ModelManager`); the worker keeps that
per-worker fallback for tests/fakes that do not inject a pool.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from autoptz.engine.runtime.flags import env_unified_pose

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from autoptz.engine.pipeline.framing import Keypoint

log = logging.getLogger(__name__)


# ── locked proxies (serialise non-reentrant wrappers) ────────────────────────────


class _LockedFace:
    """Thin proxy serialising the shared :class:`FaceRecognizer` ``detect`` call.

    insightface's ``FaceAnalysis.get`` keeps a little internal scratch state that
    is not safe to call concurrently from several camera threads, so the single
    shared recogniser is funnelled through one lock here.  ``match`` is delegated
    untouched (it only reads the gallery, which has its own re-entrant lock) and
    ``available`` / ``threshold`` pass through so the worker's existing checks
    work verbatim.
    """

    def __init__(self, recognizer: Any, lock: threading.Lock) -> None:
        self._recognizer = recognizer
        self._lock = lock

    @property
    def available(self) -> bool:
        return bool(getattr(self._recognizer, "available", False))

    @property
    def threshold(self) -> float:
        return float(getattr(self._recognizer, "threshold", 0.0))

    @property
    def last_error(self) -> str | None:
        return getattr(self._recognizer, "last_error", None)

    @contextmanager
    def inference_turn(self) -> Iterator[Any]:
        """Let a camera take its input snapshot after waiting for the shared model."""
        with self._lock:
            yield self._recognizer

    def detect(self, frame: NDArray[np.uint8]) -> list[Any]:
        with self._lock:
            return self._recognizer.detect(frame)

    def match(self, *args: Any, **kwargs: Any) -> Any:
        # Gallery match reads the IdentityService (its own RLock); no extra
        # serialisation needed here.
        return self._recognizer.match(*args, **kwargs)


class _LockedPose:
    """Thin proxy serialising the shared :class:`PoseEstimator` ``estimate`` call.

    The pose estimator's letterbox + ORT path reuses small scratch buffers; one
    lock keeps concurrent target crops from several cameras from racing.  ORT
    ``run`` itself is thread-safe, so this lock is conservative rather than
    strictly required, but pose runs only a few Hz on one target per camera so
    the contention is negligible.
    """

    def __init__(self, estimator: Any, lock: threading.Lock) -> None:
        self._estimator = estimator
        self._lock = lock

    @property
    def available(self) -> bool:
        return bool(getattr(self._estimator, "available", False))

    @property
    def ep(self) -> str:
        return str(getattr(self._estimator, "ep", ""))

    @property
    def error(self) -> str:
        return str(getattr(self._estimator, "error", ""))

    def estimate(
        self,
        frame: NDArray[np.uint8],
        bbox: tuple[float, float, float, float],
    ) -> list[Keypoint] | None:
        with self._lock:
            return self._estimator.estimate(frame, bbox)

    def try_estimate(
        self, frame: NDArray[np.uint8], bbox: tuple[float, float, float, float]
    ) -> tuple[bool, Any]:
        """A busy network is distinct from a completed pose with no keypoints."""
        if not self._lock.acquire(blocking=False):
            return False, None
        try:
            return True, self._estimator.estimate(frame, bbox)
        finally:
            self._lock.release()


# ── the pool ─────────────────────────────────────────────────────────────────────


class InferencePool:
    """Lazily builds + caches the shared detector / face / pose models.

    One instance lives per process (built by :func:`build_inference_pool` and
    injected into every worker via ``worker.set_inference_pool``).  Each accessor
    builds its model on first call under a build lock, caches the result (even a
    ``None`` failure, so a missing model is not retried every tick), and returns
    the shared instance — or ``None`` on any failure (graceful degradation).

    The boxmot tracker is intentionally **not** here: it holds per-camera state
    and must stay per-worker.
    """

    def __init__(
        self,
        *,
        detector_tier: str = "auto",
        unified_pose: bool = False,
        allow_model_download: bool = True,
        face_threads: int | None = None,
    ) -> None:
        # Guards the lazy *build* of each model (not their per-call use).
        self._build_lock = threading.Lock()
        self._face_build_lock = threading.Lock()
        self._face_threads = face_threads
        self.face_error = ""
        self._pose_build_lock = threading.Lock()
        self._reid_build_lock = threading.Lock()
        self._reid_model: Any | None = None
        self._tier_change_lock = threading.Lock()
        self._detector_tier = str(detector_tier or "auto")
        self._allow_model_download = bool(allow_model_download)
        # When set, the detector slot is a unified YOLO11-pose model that emits
        # boxes AND keypoints in one pass (the separate pose estimator is then
        # unused).  Env var wins so it's togglable without touching config.
        self._unified_pose = bool(unified_pose) or env_unified_pose()

        self._detector: Any | None = None
        self._detector_built = False
        self._detector_ep = ""
        self._detector_model_path = ""
        # Reason the detector couldn't be built ("" = fine / not yet tried),
        # surfaced to the UI so a silent live-preview-only fall-back is visible.
        self._detector_error = ""
        # Acceleration verdict — measured once, lazily, off the hot path.
        # State: "idle" → "measuring" → "done" | "unavailable"
        self._detector_accel: Any | None = None  # AccelReport | None
        self._accel_state: str = "idle"
        self._switch_lock = threading.Lock()
        self._switch_state: dict[str, Any] | None = None

        self._face: _LockedFace | None = None
        self._face_built = False
        self._face_call_lock = threading.Lock()

        self._pose: _LockedPose | None = None
        self._pose_built = False
        self._pose_call_lock = threading.Lock()
        # Reason the shared pose estimator is unavailable ("" = fine / not tried),
        # surfaced so a "downloaded but not working" pose model explains itself.
        self._pose_error = ""

    # ── detector ────────────────────────────────────────────────────────────────

    def detector(self) -> Any | None:
        """Return the shared :class:`PersonDetector`, or ``None`` if unavailable.

        ORT ``run`` is thread-safe, so the returned detector is shared directly
        (no proxy/lock) across every camera thread.
        """
        if self._detector_built:
            return self._detector
        with self._build_lock:
            if self._detector_built:
                return self._detector
            self._detector = self._build_detector()
            self._detector_built = True
        return self._detector

    @property
    def detector_ep(self) -> str:
        """Active ORT EP of the shared detector ("" until built / on failure)."""
        return self._detector_ep

    @property
    def detector_error(self) -> str:
        """Why the shared detector failed to build ("" = built or not tried)."""
        return self._detector_error

    @property
    def pose_error(self) -> str:
        """Why the shared pose estimator is unavailable ("" = ok / not tried).

        Prefers the live estimator's own reason (e.g. ORT session load failure)
        and falls back to the build-time reason when the estimator couldn't even
        be constructed.
        """
        live = str(getattr(self._pose, "error", "") or "") if self._pose is not None else ""
        return live or self._pose_error

    @property
    def detector_tier(self) -> str:
        """User-facing tier of the active shared detector."""
        return self._detector_tier

    @property
    def unified_pose(self) -> bool:
        """True iff the shared detector is the unified (boxes+keypoints) model."""
        return self._unified_pose

    @property
    def detector_model_path(self) -> str:
        """Path of the active shared detector model, if known."""
        return self._detector_model_path

    @property
    def detector_model_name(self) -> str:
        """Filename of the active shared detector model, if known."""
        if not self._detector_model_path:
            return ""
        return Path(self._detector_model_path).name

    def switch_state(self) -> dict[str, Any] | None:
        """Return the current/last detector hot-swap state for telemetry."""
        with self._switch_lock:
            return dict(self._switch_state) if self._switch_state else None

    def switch_detector_tier(self, tier: str, *, reason: str = "") -> bool:
        """Build a replacement detector and atomically swap it in on success.

        Existing workers keep using the old detector until the supervisor asks
        them to refresh after this returns True. On failure the old detector and
        its metadata are restored.
        """
        with self._tier_change_lock:
            return self._switch_detector(tier, reason)

    def _switch_detector(self, tier: str, reason: str) -> bool:
        to_tier = str(tier or "auto").strip().lower() or "auto"
        old = (
            self._detector_tier,
            self._detector,
            self._detector_built,
            self._detector_ep,
            self._detector_model_path,
        )
        if to_tier == old[0] and self._detector_built:
            with self._switch_lock:
                self._switch_state = {
                    "kind": "detector",
                    "state": "active",
                    "from_value": old[0],
                    "to_value": to_tier,
                    "active_value": old[0],
                    "reason": reason or "Detector already active.",
                    "ts": time.time(),
                    "error": "",
                }
            return True

        with self._switch_lock:
            self._switch_state = {
                "kind": "detector",
                "state": "warming",
                "from_value": old[0],
                "to_value": to_tier,
                "active_value": old[0],
                "reason": reason or f"Switching detector to {to_tier}.",
                "ts": time.time(),
                "error": "",
            }

        try:
            with self._build_lock:
                self._detector_tier = to_tier
                detector = self._build_detector()
                if detector is None:
                    raise RuntimeError(f"detector tier {to_tier!r} unavailable")
                self._detector = detector
                self._detector_built = True
            with self._switch_lock:
                self._switch_state = {
                    "kind": "detector",
                    "state": "active",
                    "from_value": old[0],
                    "to_value": to_tier,
                    "active_value": self._detector_tier,
                    "reason": (
                        f"{to_tier} unavailable. Using {self.detector_model_name}."
                        if self._detector_tier != to_tier
                        else reason or f"Switched detector to {to_tier}."
                    ),
                    "ts": time.time(),
                    "error": "",
                }
            log.info(
                "inference pool: detector switched %s -> %s (model=%s, ep=%s)",
                old[0],
                to_tier,
                self.detector_model_path,
                self.detector_ep,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            (
                self._detector_tier,
                self._detector,
                self._detector_built,
                self._detector_ep,
                self._detector_model_path,
            ) = old
            with self._switch_lock:
                self._switch_state = {
                    "kind": "detector",
                    "state": "failed",
                    "from_value": old[0],
                    "to_value": to_tier,
                    "active_value": old[0],
                    "reason": reason or f"Kept detector {old[0]}.",
                    "ts": time.time(),
                    "error": str(exc),
                }
            log.warning(
                "inference pool: detector switch %s -> %s failed; kept %s",
                old[0],
                to_tier,
                old[0],
                exc_info=True,
            )
            return False

    def _build_detector(self) -> Any | None:
        """Resolve the model + build the shared PersonDetector; ``None`` on failure.

        Mirrors the per-worker build that lived in ``camera_worker`` — gated only
        on the detection runtime (onnxruntime + cv2); boxmot is NOT required.
        The ``detect_interval`` is left at the default (every frame): the shared
        detector serves all cameras, so a per-camera interval can't be baked in
        here (the previous per-worker interval was a minor pacing knob).
        """
        try:
            from autoptz.engine.camera_worker import detection_runtime_available
        except Exception:  # noqa: BLE001
            self._detector_error = "Detection runtime (onnxruntime/opencv) unavailable."
            return None
        if not detection_runtime_available():
            self._detector_error = "Detection runtime (onnxruntime/opencv) unavailable."
            log.debug("inference pool: detection runtime unavailable; no detector.")
            return None

        try:
            from autoptz.engine.runtime.models import default_manager

            manager = default_manager()
            model_path = manager.ensure_detector(
                tier=self._detector_tier,
                allow_download=self._allow_model_download,
            )
        except Exception:  # noqa: BLE001 — model bootstrap must never break startup
            self._detector_error = f"Model '{self._detector_tier}' resolution failed."
            log.warning("inference pool: detector model resolution failed.", exc_info=True)
            return None
        if model_path is None:
            # Never go silent: if the selected tier can't be resolved, fall back to
            # the always-present bundled default (Auto/Fast) so detection keeps
            # running.  Only the explicitly-chosen heavier tiers can hit this.
            fallback = None
            if self._detector_tier not in ("auto", "fast"):
                try:
                    fallback = manager.ensure_detector(tier="auto", allow_download=False)
                except Exception:  # noqa: BLE001
                    fallback = None
            if fallback is None:
                self._detector_error = (
                    manager.last_error
                    or f"Model '{self._detector_tier}' unavailable (live-preview-only)."
                )
                log.debug("inference pool: no detector model; live-preview-only.")
                return None
            log.warning(
                "inference pool: tier %s unavailable; using bundled default detector.",
                self._detector_tier,
            )
            model_path = fallback
            self._detector_tier = "auto"

        # Unified path: one YOLO11-pose backbone emitting boxes + keypoints.  If
        # its model can't be resolved/built we fall through to the plain detector
        # so unified mode never *disables* detection — it just degrades.
        if self._unified_pose:
            try:
                from autoptz.engine.pipeline.pose_detect import PoseDetector

                detector = PoseDetector(allow_download=self._allow_model_download)
                self._detector_ep = detector.ep
                self._detector_model_path = "<yolo11-pose unified>"
                self._detector_error = ""
                log.info("inference pool: unified pose detector ready (ep=%s)", detector.ep)
                return detector
            except Exception:  # noqa: BLE001
                log.warning(
                    "inference pool: unified pose detector unavailable; "
                    "falling back to plain detector.",
                    exc_info=True,
                )
                self._unified_pose = False

        try:
            from autoptz.engine.pipeline.detect import PersonDetector

            detector = PersonDetector(model_path=model_path)
            self._detector_ep = detector.ep
            self._detector_model_path = str(model_path)
            self._detector_error = ""
            log.info(
                "inference pool: shared detector ready (model=%s, ep=%s)", model_path, detector.ep
            )
            return detector
        except Exception:  # noqa: BLE001
            self._detector_error = (
                f"Model '{self._detector_tier}' loaded but the detector failed to init."
            )
            log.warning("inference pool: detector init failed; live-preview-only.", exc_info=True)
            return None

    # ── face recogniser ───────────────────────────────────────────────────────────

    def face(self) -> _LockedFace | None:
        """Return the shared (lock-wrapped) face recogniser, or ``None``.

        The wrapper exposes ``available`` / ``threshold`` / ``detect`` / ``match``
        identically to a bare :class:`FaceRecognizer`, so the worker uses it the
        same way.  ``detect`` is serialised by an internal lock (insightface's
        ``get`` is not reentrant); ``match`` reads the gallery directly.
        """
        if self._face_built:
            return self._face
        with self._face_build_lock:
            if self._face_built:
                return self._face
            self.face_error = ""
            self._face = self._build_face()
            self._face_built = True
        return self._face

    def _build_face(self) -> _LockedFace | None:
        """Build the shared FaceRecognizer wrapped in a serialising proxy."""
        try:
            from autoptz.engine.pipeline.identify import FaceRecognizer

            if not self._allow_model_download:
                from autoptz.engine.pipeline.identify import insightface_root
                from autoptz.engine.runtime.models import ModelManager

                pack = Path(insightface_root()).expanduser() / "models" / "buffalo_l"
                if not ModelManager._face_pack_onnx(pack, "buffalo_l"):
                    self.face_error = (
                        "Face pack missing or incomplete. Install Buffalo L in Models."
                    )
                    log.warning(self.face_error)
                    return None
            recognizer = FaceRecognizer(intra_threads=self._face_threads)
            return _LockedFace(recognizer, self._face_call_lock)
        except Exception:  # noqa: BLE001 — face stack must never break startup
            self.face_error = "Could not load face recognition. Check the log for details."
            log.warning(
                "inference pool: face recogniser init failed; identity features off.", exc_info=True
            )
            return None

    # ── pose estimator ─────────────────────────────────────────────────────────────

    def pose(self) -> _LockedPose | None:
        """Return the shared (lock-wrapped) pose estimator, or ``None``.

        Returns a wrapper whose ``available`` / ``estimate`` mirror a bare
        :class:`PoseEstimator`.  ``estimate`` is serialised by an internal lock.
        ``None`` when the detection runtime or the pose model is unavailable
        (pose-stable framing then degrades to the bbox aim).
        """
        if self._pose_built:
            return self._pose
        with self._pose_build_lock:
            if self._pose_built:
                return self._pose
            self._pose = self._build_pose()
            self._pose_built = True
        return self._pose

    def _build_pose(self) -> _LockedPose | None:
        """Build the shared PoseEstimator wrapped in a serialising proxy."""
        try:
            from autoptz.engine.camera_worker import detection_runtime_available
        except Exception as exc:  # noqa: BLE001
            self._pose_error = f"pose runtime import failed: {exc}"
            return None
        if not detection_runtime_available():
            self._pose_error = "detection runtime (onnxruntime/opencv) unavailable"
            return None
        try:
            from autoptz.engine.pipeline.pose import PoseEstimator

            estimator = PoseEstimator(allow_download=self._allow_model_download)
            # Carry the estimator's own load reason ("" when it loaded fine).
            self._pose_error = str(getattr(estimator, "error", "") or "")
            return _LockedPose(estimator, self._pose_call_lock)
        except Exception as exc:  # noqa: BLE001 — pose must never break startup
            log.debug("inference pool: pose estimator init failed; bbox aim only.", exc_info=True)
            self._pose_error = f"pose estimator init failed: {exc}"
            return None

    # ── release (free a model so memory is reclaimed) ──────────────────────────────
    #
    # Dropping the pool's cached reference and resetting the ``_*_built`` flag lets
    # the next accessor rebuild lazily.  The underlying ORT session is only freed
    # by GC once EVERY holder lets go — workers also keep a reference, so the
    # supervisor releases the workers' refs alongside these (see
    # ``Supervisor._on_set_features`` / ``apply_model_cache_changed``).

    def release_detector(self) -> None:
        """Drop the shared detector so it is rebuilt (or stays gone) on next use."""
        with self._build_lock:
            self._detector = None
            self._detector_built = False
            self._detector_ep = ""
            self._detector_model_path = ""
            self._detector_error = ""

    def reid(self, *, threshold_hi: float, threshold_lo: float) -> Any:
        """Share only OSNet weights and inference. Each camera owns its template."""
        from autoptz.engine.pipeline.reid import BodyReID

        with self._reid_build_lock:
            if self._reid_model is None:
                self._reid_model = BodyReID()
            return self._reid_model.new_matcher(threshold_hi, threshold_lo)

    def release_reid(self) -> None:
        with self._reid_build_lock:
            self._reid_model = None

    def release_face(self) -> None:
        """Drop the shared face recogniser so it is rebuilt on next use."""
        with self._face_build_lock:
            self._face = None
            self._face_built = False
            self.face_error = ""

    def release_pose(self) -> None:
        """Drop the shared pose estimator so it is rebuilt on next use."""
        with self._pose_build_lock:
            self._pose = None
            self._pose_built = False
            self._pose_error = ""

    # ── warm-up ───────────────────────────────────────────────────────────────────
    #
    # Building a model only *constructs* its ORT session; the expensive graph /
    # EP compilation (CoreML, TensorRT, DirectML) happens lazily on the FIRST
    # ``run()``.  Running one dummy inference here moves that one-off stall into
    # the startup "Warming…" phase so the first *live* frame isn't janky.

    @staticmethod
    def _dummy_frame(size: int = 640):
        import numpy as np  # local: numpy is a runtime dep but type-only above

        return np.zeros((size, size, 3), dtype=np.uint8)

    # ── acceleration verdict (measure once, lazily, off the hot path) ───────────────

    def measure_detector_acceleration(self) -> None:
        """Time the detector EP vs CPU baseline and cache the verdict.

        Designed to run on a daemon thread (spawned from ``warmup_detector``
        after the dummy inference warms the EP).  Safe to call directly in tests
        — no thread is created here.

        Guards:
        - Only runs for the plain detector path (not unified-pose).
        - Requires a real ``_detector_model_path`` (not empty / placeholder).
        - Only transitions from "idle"; re-entry is a no-op.
        - Never raises (BLE001).
        """
        if self._accel_state != "idle":
            return
        # Skip unified-pose path — model path is a placeholder, not an ONNX file.
        if self._unified_pose:
            return
        path = self._detector_model_path
        if not path or path.startswith("<"):
            return
        self._accel_state = "measuring"
        try:
            from autoptz.engine.runtime.bench import measure_acceleration

            report = measure_acceleration(path, warmup=2, runs=8)
            self._detector_accel = report
            self._accel_state = "done"
            log.info(
                "inference pool: detector accel verdict=%s (%s)",
                report.verdict,
                report.summary(),
            )
        except Exception:  # noqa: BLE001 — acceleration bench is a nicety
            self._detector_accel = None
            self._accel_state = "unavailable"
            log.debug("inference pool: detector acceleration measurement failed", exc_info=True)

    def detector_accel_summary(self) -> str:
        """Human-readable acceleration summary, or "" if not yet measured."""
        if self._accel_state != "done" or self._detector_accel is None:
            return ""
        return str(self._detector_accel.summary())

    def detector_accel_verdict(self) -> str:
        """Verdict string ("accelerated"/"no-benefit"/"cpu-only"), or "" if not done."""
        if self._accel_state != "done" or self._detector_accel is None:
            return ""
        return str(self._detector_accel.verdict)

    def warmup_detector(self) -> None:
        """Build the detector and run one dummy frame so its EP compiles now."""
        det = self.detector()
        if det is None:
            return
        try:
            det.detect(self._dummy_frame())
        except Exception:  # noqa: BLE001 — warmup must never break startup
            log.debug("inference pool: detector warmup inference failed", exc_info=True)
        # Kick off the acceleration measurement on a background daemon thread so
        # warmup never blocks startup.  Tests call measure_detector_acceleration()
        # directly instead (no thread).
        t = threading.Thread(target=self.measure_detector_acceleration, daemon=True)
        t.start()

    def warmup_face(self) -> None:
        """Build the face stack and run one dummy frame to pre-compile it."""
        face = self.face()
        if face is None or not getattr(face, "available", False):
            return
        try:
            face.detect(self._dummy_frame())
        except Exception:  # noqa: BLE001
            log.debug("inference pool: face warmup inference failed", exc_info=True)

    def warmup_pose(self) -> None:
        """Build the pose estimator and run one dummy crop to pre-compile it."""
        if self._unified_pose:
            return  # unified detector already covers pose; no separate estimator
        pose = self.pose()
        if pose is None or not getattr(pose, "available", False):
            return
        try:
            frame = self._dummy_frame()
            h, w = frame.shape[:2]
            pose.estimate(frame, (0.0, 0.0, float(w), float(h)))
        except Exception:  # noqa: BLE001
            log.debug("inference pool: pose warmup inference failed", exc_info=True)


# ── factory ──────────────────────────────────────────────────────────────────────


def build_inference_pool(
    *,
    detector_tier: str = "auto",
    unified_pose: bool = False,
    allow_model_download: bool = True,
    face_threads: int | None = None,
) -> InferencePool:
    """Return a fresh :class:`InferencePool` (models built lazily on first use).

    The supervisor calls this once and injects the result into every worker via
    ``worker.set_inference_pool``.  Construction is cheap — no model is loaded
    until the first ``detector()`` / ``face()`` / ``pose()`` call — so this never
    blocks startup and never raises.  ``unified_pose`` (or ``AUTOPTZ_UNIFIED_POSE``)
    makes the detector slot the one-backbone boxes+keypoints model.
    """
    return InferencePool(
        detector_tier=detector_tier,
        unified_pose=unified_pose,
        allow_model_download=allow_model_download,
        face_threads=face_threads,
    )
