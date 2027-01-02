"""Supervisor: owns CameraWorkers, routes commands, fans telemetry back to the UI.

The :class:`Supervisor` is the engine's top-level orchestrator.  It:

- Holds the :class:`EngineClient` (the UI-facing command/telemetry hub) and the
  :class:`ConfigStore`.
- ``start()`` spawns one :class:`CameraWorker` per camera currently in the
  client's camera model; ``stop()`` tears them all down.  Both are idempotent.
- Exposes :attr:`is_running` and the active inference EP (:meth:`get_best_ep`).
- Runs a *command pump* (:meth:`tick`) that calls
  ``engineClient.drain_commands()`` and routes each command to the right worker
  (``AddCamera`` → spawn, ``RemoveCamera`` → stop+drop,
  ``EnableTracking`` / ``SetTarget`` / ``PtzNudge`` / ``UpdateCameraConfig`` →
  worker).
- Pushes telemetry back to the UI via ``engineClient.push_telemetry(msg)``.

Threading
---------
Each camera runs on its own threads (capture + inference) in this process.
The only path that crosses a process boundary is the shared detection server
candidate, where camera children use shm/msgpack transport and delegate detector
inference to one shared server.

The command pump can either be driven externally (``tick()`` from a GUI-thread
``QTimer`` — the default the UI uses) or by an internal daemon thread
(``start(run_pump=True)``) for headless use.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from autoptz.engine.camera_worker import _PREVIEW_H, _PREVIEW_W, CameraWorker
from autoptz.engine.runtime.inference import EP, get_best_ep
from autoptz.engine.runtime.messages import (
    AddCameraCmd,
    CmdKind,
    EnableTrackingCmd,
    EnrollIdentityCmd,
    PtzHomeCmd,
    PtzMenuCmd,
    PtzNudgeCmd,
    RecallPtzPresetCmd,
    RemoveCameraCmd,
    SavePtzPresetCmd,
    SetFeaturesCmd,
    SetTargetCmd,
    SetTargetFpsCmd,
    SetTargetIdentityCmd,
    UpdateCameraConfigCmd,
)

if TYPE_CHECKING:
    from autoptz.config.models import CameraConfig
    from autoptz.config.store import ConfigStore
    from autoptz.ui.engine_client import EngineClient

log = logging.getLogger(__name__)

_PUMP_INTERVAL_S = 0.05  # 20 Hz command pump when run internally
_CPU_SAMPLE_INTERVAL_S = 1.0  # system-CPU fan-out cadence (≈1 Hz)
_TICK_WARN_INTERVAL_S = 5.0  # throttle for the pump-tick failure WARNING

# Worker liveness / auto-restart constants
_HEALTH_SCAN_INTERVAL_S = 2.0  # how often tick() runs the health scan
_BASE_BACKOFF_S = 1.0  # initial restart back-off
_MAX_BACKOFF_S = 30.0  # maximum restart back-off (exponential cap)
_MAX_RESTART_ATTEMPTS = 5  # give up after this many consecutive failures
# How long a respawned model-server gets to signal "ready" before the attempt is
# treated as failed. Polled across ticks (never awaited) so a slow spawn cannot
# block the GUI thread — see Supervisor._scan_model_server_health.
_MS_SPAWN_TIMEOUT_S = 30.0
# How long a late-camera attach waits for the OLD server to drain out on the stop
# event before escalating to terminate().  Typical exit is ~0.2s (the serve loop's
# get() timeout); the window is generous because terminate() on a queue consumer
# poisons the shared request queue (see _attach_camera_to_model_server).
_MS_DRAIN_TIMEOUT_S = 3.0
# A worker can be ALIVE yet HUNG (capture/inference threads stuck, no telemetry).
# Treat it as unhealthy and respawn it through the same backoff path once its
# telemetry is older than this.  Deliberately above the 2.0 s inference-stall
# threshold so a transient stall (which the worker itself recovers from) does not
# trigger a process-level restart.
_WORKER_HANG_S = 5.0
# Grace window after (re)spawn during which hang detection is suppressed: a fresh
# worker is opening the camera + building models and legitimately emits no
# telemetry for a few seconds.  Must exceed worst-case warmup-before-first-frame.
_WORKER_WARMUP_GRACE_S = 8.0
# A worker's CAPTURE thread can stay alive (still reading frames / streaming
# preview) while its separate INFERENCE thread has died or wedged — telemetry
# keeps flowing so ``_worker_hung`` never fires, yet detection/tracking never
# recovers.  The worker's own watchdog stops PTZ safely once inference has been
# stalled for _INFER_STALL_S (2.0 s, see camera_worker.py) but does not restart
# the thread.  Restart the whole worker once the stall persists well past that
# self-healing window so a transient model hiccup doesn't churn workers.
_INFER_RESTART_S = 15.0


def _log_macos_capture_path() -> None:
    """Log (once at start) which USB capture path macOS will use.

    Native AVFoundation binds cameras by their stable ``uniqueID`` (correct
    selection); without the pyobjc extras we fall back to OpenCV's divergent
    device ordering, where selection can be unreliable.  Surfacing this up front
    makes the "wrong camera" class of bug diagnosable from the logs.
    """
    import platform

    if platform.system() != "Darwin":
        return
    try:
        from autoptz.engine.pipeline import avf_capture

        if avf_capture.is_available():
            log.info("macOS capture: native AVFoundation (bound by uniqueID).")
        else:
            log.warning(
                "macOS capture: native AVFoundation UNAVAILABLE — using OpenCV "
                "fallback; camera selection may be unreliable. Reinstall with "
                "`python tools/install.py --editable`.",
            )
    except Exception:  # noqa: BLE001 — diagnostics must never break startup
        log.debug("macOS capture-path probe failed", exc_info=True)


class Supervisor:
    """Owns and supervises one CameraWorker per camera.

    Args:
        engine_client: The UI-facing :class:`EngineClient`.  Telemetry is pushed
                       back via ``push_telemetry`` and commands are pulled via
                       ``drain_commands``.
        store:         Optional :class:`ConfigStore` (used to resolve a camera's
                       full :class:`CameraConfig`).
        worker_factory: Override the worker constructor (tests inject fakes).
                       Signature: ``(camera_id, config, on_telemetry) -> worker``.
    """

    def __init__(
        self,
        engine_client: EngineClient,
        store: ConfigStore | None = None,
        *,
        worker_factory: Any | None = None,
    ) -> None:
        self._client = engine_client
        self._store = store
        self._worker_factory = worker_factory or self._default_worker_factory

        self._workers: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._running = False

        # One shared identity gallery across all workers so a face harvested /
        # enrolled on any camera is recognised on every camera, and CRUD from
        # the UI and worker-thread harvesting see the same records.  Built lazily
        # (and gracefully) the first time a worker spawns.
        self._identity_service: Any | None = None

        # One shared inference pool (detector + face + pose sessions) across all
        # workers so heavy models are loaded ONCE for the whole app instead of
        # per-camera.  Each worker keeps its own (stateful) tracker.  Built lazily
        # and gracefully; workers fall back to per-worker models if it's None.
        self._inference_pool: Any | None = None
        self._shared_face_threads: int | None = None
        # Model-server mode (AUTOPTZ_MODEL_SERVER): ONE shared model-server process
        # serves detection to N camera processes (one model set → no per-process RAM
        # cliff). The shared request queue, per-camera response queues, the server
        # process + its stop event. All None/empty when the flag is off.
        self._model_server_proc: Any | None = None
        self._model_server_stop: Any | None = None
        self._infer_req_q: Any | None = None
        self._infer_resp_qs: dict[str, Any] = {}
        # R-3 crash recovery. ``_model_server_down`` is set while the server is
        # dead/being respawned so every camera's InferenceClient fast-fails instead
        # of blocking a full timeout per frame; cleared once the respawned server
        # signals ready. ``_model_server_failed_ev`` latches once the restart budget
        # is exhausted — handed to RemotePool so it swaps in a local detector, and
        # queryable via :meth:`model_server_failed`. ``_ms_restart_state`` mirrors
        # the per-camera ``_restart_state`` shape (attempts, next_allowed_t, failed)
        # for this single shared process, reusing the SAME backoff constants.
        self._model_server_down: Any | None = None
        self._model_server_failed_ev: Any | None = None
        self._ms_restart_state: tuple[int, float, bool] = (0, 0.0, False)
        self._model_server_camera_ids: list[str] = []
        # Non-blocking respawn bookkeeping (tick() runs on the GUI thread — the
        # health scan must never block it). ``_ms_ready_ev`` is the ready-handshake
        # Event for the IN-FLIGHT respawn attempt; ``_ms_spawn_deadline`` is the
        # monotonic time by which it must have signalled ready. Both None when no
        # respawn is currently in flight.
        self._ms_ready_ev: Any | None = None
        self._ms_spawn_deadline: float | None = None
        # Non-blocking DRAIN bookkeeping for a late-camera attach's old-server
        # drain (see _attach_camera_to_model_server / _poll_model_server_drain).
        # Both None when no drain is in flight.
        self._ms_drain_proc: Any | None = None
        self._ms_drain_deadline: float | None = None

        # Global ML-subsystem switches (detection / tracking / face_recognition /
        # pose), broadcast via SetFeaturesCmd and applied to every worker.
        self._features: dict[str, bool] = {}

        # internal pump thread (only when start(run_pump=True))
        self._pump_thread: threading.Thread | None = None
        self._pump_stop = threading.Event()
        self._startup_thread: threading.Thread | None = None
        # Throttle for the pump-tick failure WARNING (monotonic seconds) so a
        # persistent fault can't spam at the 20 Hz pump rate.
        self._last_pump_warn_t = 0.0

        # ── worker health monitoring + auto-restart ──────────────────────────────
        # Per-camera restart state: cid → (attempts, next_allowed_t, failed).
        # ``failed`` latches True when attempts hit _MAX_RESTART_ATTEMPTS so the
        # UI can show a permanent-failure badge.  Cleared on recovery or removal.
        self._restart_state: dict[str, tuple[int, float, bool]] = {}
        # Monotonic timestamp of the last health scan (throttled to
        # _HEALTH_SCAN_INTERVAL_S so tick() doesn't scan every 50 ms).
        self._last_health_scan_t: float = 0.0
        # Per-camera monotonic timestamp of the most recent telemetry message,
        # stamped by the wrapped on_telemetry callback (_make_telemetry_callback).
        # Used by the health scan to detect a HUNG worker (alive but silent).
        self._last_telemetry_t: dict[str, float] = {}
        # Per-camera monotonic spawn timestamp, used to grant a warmup grace
        # window before hang detection arms (model build emits no telemetry).
        self._spawn_t: dict[str, float] = {}
        # Cameras whose current worker's start() has RETURNED. The health scan
        # only judges these: a worker still inside start() (e.g. spawning its
        # process) reports is_alive() False and used to be "restarted" mid-start,
        # orphaning the original once its start() completed.
        self._started_ids: set[str] = set()

    # ── lifecycle ───────────────────────────────────────────────────────────────

    def prime_features(self, features: dict[str, bool] | None) -> None:
        """Seed the global feature switches *before* :meth:`start` spawns workers.

        ``_spawn_worker`` applies ``self._features`` to each new worker, so seeding
        them here means a disabled service is never built at spin-up (the worker
        gates model construction on these flags).  Must be called before ``start``;
        a no-op mid-run since workers already exist.
        """
        self._features = {str(k): bool(v) for k, v in (features or {}).items()}

    def start(
        self,
        *,
        run_pump: bool = False,
        staged: bool = False,
        progress: Any | None = None,
    ) -> None:
        """Spawn a worker for every camera in the model.  Idempotent.

        If *run_pump* is True, also starts an internal daemon thread that drives
        :meth:`tick`.  When the UI owns a GUI-thread ``QTimer`` it leaves this
        False and calls :meth:`tick` itself.

        ``staged=True`` preserves the public "running" state immediately but
        opens cameras on a background startup thread in small adaptive batches.
        Workers are started with inference paused; preview shared memory and
        capture come up first, then inference is released without a forced model
        warmup gate. That keeps launch responsive while preserving all services
        as logically enabled.
        The UI uses this path so camera opens/model warmup do not freeze the
        main window; direct tests/headless callers keep the synchronous default.
        """
        with self._lock:
            if self._running:
                return
            self._running = True
            camera_ids = self._client.cameraModel.camera_ids()

        # Spawning happens OUTSIDE the lock: worker.start() opens the camera
        # (which can block for seconds), and holding self._lock across it would
        # stall any GUI-thread call that routes through the command pump.
        # _spawn_worker takes the lock only to register the worker.
        self._apply_hardware_env(len(camera_ids))
        # Spawn the shared model-server (model-server mode) BEFORE any camera, so the
        # camera children can delegate detection to it as soon as they start.
        self._ensure_model_server(camera_ids)
        if staged:
            log.info("supervisor starting — %d camera(s)", len(camera_ids))
            self._start_pump_if_needed(run_pump)
            startup_thread = threading.Thread(
                target=self._startup_loop,
                args=(camera_ids, progress),
                name="engine-startup",
                daemon=True,
            )
            self._startup_thread = startup_thread
            startup_thread.start()
            return

        log.info("supervisor starting — %d camera(s), ep=%s", len(camera_ids), self.active_ep)
        _log_macos_capture_path()
        for camera_id in camera_ids:
            self._spawn_worker(camera_id)

        self._start_pump_if_needed(run_pump)

    def stop(self) -> None:
        """Stop the pump and tear down all workers.  Idempotent."""
        with self._lock:
            if not self._running:
                return
            self._running = False

            log.info("supervisor stopping — tearing down %d worker(s)", len(self._workers))
            self._pump_stop.set()
            pump = self._pump_thread
            self._pump_thread = None
            startup = self._startup_thread
            self._startup_thread = None

            workers = list(self._workers.items())
            self._workers.clear()
            # A stopped supervisor must not pin a second set of model sessions
            # while Mark runs, or reuse obsolete settings on the next start.
            self._inference_pool = None
            self._restart_state.clear()
            self._last_telemetry_t.clear()
            self._spawn_t.clear()
            self._started_ids.clear()

        # Wake all camera loops before joining any one of them. Waiting for a
        # shared face session or a backed-off source must not serialize teardown.
        for cid, worker in workers:
            request_stop = getattr(worker, "request_stop", None)
            if callable(request_stop):
                try:
                    request_stop()
                except Exception:
                    log.warning("error signalling worker %s", cid, exc_info=True)

        # Join the pump outside the lock (it may call tick→lock).
        if pump is not None and pump is not threading.current_thread():
            pump.join(timeout=2.0)
        if startup is not None and startup is not threading.current_thread():
            startup.join(timeout=2.0)

        # Stop workers outside the lock so a worker thread calling back in
        # (telemetry) never deadlocks.
        for _cid, worker in workers:
            try:
                worker.stop()
            except Exception:  # noqa: BLE001
                log.warning("error stopping worker %s", _cid, exc_info=True)
            try:
                self._client.request_provider_detach(_cid)
            except Exception:  # noqa: BLE001
                log.debug("provider detach request failed for %s", _cid, exc_info=True)

        # Tear down the shared model-server (model-server mode) now that no camera
        # delegates to it.
        proc = self._model_server_proc
        stop_ev = self._model_server_stop
        infer_cam_ids = list(self._infer_resp_qs.keys())  # capture before clearing
        self._model_server_proc = None
        self._model_server_stop = None
        self._infer_req_q = None
        self._infer_resp_qs = {}
        self._model_server_down = None
        self._model_server_failed_ev = None
        self._ms_restart_state = (0, 0.0, False)
        self._model_server_camera_ids = []
        self._ms_ready_ev = None
        self._ms_spawn_deadline = None
        self._ms_drain_proc = None
        self._ms_drain_deadline = None
        if proc is not None:
            try:
                if stop_ev is not None:
                    stop_ev.set()
                proc.join(timeout=3.0)
                if proc.is_alive():
                    proc.terminate()
            except Exception:  # noqa: BLE001
                log.debug("model-server stop failed", exc_info=True)
        # Unlink each camera's detection shm. The child that created the writer is torn
        # down via terminate() (SIGTERM), so its own close()+unlink finally never runs —
        # clean the segments here or they leak in shared memory across restarts.
        if infer_cam_ids:
            from autoptz.engine.pipeline.inference_server import shm_name_for
            from autoptz.engine.runtime.shm import unlink_shared_memory_pair

            for cam in infer_cam_ids:
                try:
                    unlink_shared_memory_pair(shm_name_for(cam))
                except Exception:  # noqa: BLE001
                    log.debug("infer shm unlink failed for %s", cam, exc_info=True)

    def _start_pump_if_needed(self, run_pump: bool) -> None:
        if run_pump and self._pump_thread is None:
            self._pump_stop.clear()
            self._pump_thread = threading.Thread(
                target=self._pump_loop,
                name="engine-cmd-pump",
                daemon=True,
            )
            self._pump_thread.start()

    def _startup_loop(self, camera_ids: list[str], progress: Any | None) -> None:
        """Preview-first staged camera start."""
        total = len(camera_ids)
        adaptive_concurrency = self._adaptive_startup_concurrency()
        concurrency = 1
        self._progress(progress, active=True, phase="Opening cameras", started=0, total=total)
        if total == 0:
            self._progress(progress, active=False, phase="Ready", started=0, total=0)
            return
        started = 0
        for camera_id in camera_ids:
            if not self._running:
                self._progress(progress, active=False, phase="")
                return
            # _spawn_worker re-checks running + dedupes under the lock, and runs
            # the slow worker.start() outside it so this loop never blocks the UI.
            self._spawn_worker(camera_id, defer_inference=True)
            started += 1
            self._progress(
                progress, active=True, phase="Opening cameras", started=started, total=total
            )
            if started == 1:
                concurrency = adaptive_concurrency
                time.sleep(0.25)
            if started % concurrency == 0 and started < total:
                time.sleep(0.35)

        self._progress(
            progress, active=True, phase="Starting detection", started=started, total=total
        )
        self._release_worker_inference()
        self._progress(progress, active=False, phase="Ready", started=started, total=total)

    @staticmethod
    def _adaptive_startup_concurrency() -> int:
        """Aggressive camera-open concurrency constrained by current headroom."""
        cores = os.cpu_count() or 1
        try:
            from autoptz.engine.runtime.diagnostics import system_metrics

            metrics = system_metrics()
        except Exception:  # noqa: BLE001
            metrics = {"available": False}
        if not metrics.get("available"):
            return 1
        cpu = float(metrics.get("cpu_percent", 100.0) or 100.0)
        mem = float(metrics.get("mem_percent", 100.0) or 100.0)
        if cpu < 55.0 and mem < 75.0 and cores >= 8:
            return 4
        if cpu < 70.0 and mem < 85.0 and cores >= 4:
            return 2
        return 1

    @staticmethod
    def _warm_reid() -> None:
        try:
            from autoptz.engine.pipeline.track import boxmot_available

            boxmot_available()
        except Exception:  # noqa: BLE001
            log.debug("startup ReID probe failed", exc_info=True)

    @staticmethod
    def _progress(progress: Any | None, **payload: Any) -> None:
        if progress is None:
            return
        try:
            progress(**payload)
        except Exception:  # noqa: BLE001
            log.debug("startup progress callback failed", exc_info=True)

    @property
    def is_running(self) -> bool:
        return self._running

    def get_best_ep(self) -> EP:
        """Return the best available inference EP for this machine."""
        return get_best_ep()

    @property
    def active_ep(self) -> str:
        """Human-facing EP label (e.g. ``"CoreML"``, ``"CPU"``)."""
        try:
            return _ep_label(self.get_best_ep())
        except Exception:  # noqa: BLE001
            return ""

    def switch_detector_model_tier(self, tier: str, *, reason: str = "") -> None:
        """Hot-swap the shared detector model without stopping workers.

        The build runs on a background thread. The old detector remains active
        until the pool reports a successful swap, then each worker refreshes its
        detect stack to point at the new shared detector while keeping its own
        tracker state unless the tracker itself changed.
        """
        if not self._running:
            return
        pool = self._ensure_inference_pool()
        if pool is None or not hasattr(pool, "switch_detector_tier"):
            return

        def _swap() -> None:
            try:
                ok = bool(
                    pool.switch_detector_tier(
                        tier,
                        reason=reason or f"Operator selected detector tier {tier}.",
                    )
                )
            except Exception:  # noqa: BLE001
                log.warning("detector tier switch to %s failed", tier, exc_info=True)
                return
            if not ok:
                return
            with self._lock:
                workers = list(self._workers.values())
            for worker in workers:
                refresh = getattr(worker, "refresh_detector_from_pool", None)
                if callable(refresh):
                    try:
                        refresh()
                    except Exception:  # noqa: BLE001
                        log.debug("worker detector refresh failed", exc_info=True)

        threading.Thread(
            target=_swap,
            name=f"detector-swap-{str(tier or 'auto')}",
            daemon=True,
        ).start()

    @property
    def worker_count(self) -> int:
        with self._lock:
            return len(self._workers)

    def has_worker(self, camera_id: str) -> bool:
        with self._lock:
            return camera_id in self._workers

    # ── command pump ────────────────────────────────────────────────────────────

    def tick(self) -> None:
        """Drain pending UI commands and route them.  Safe to call when stopped.

        Designed to be invoked from a GUI-thread ``QTimer`` (the UI's default)
        or from the internal pump thread.
        """
        if not self._running:
            return
        for cmd in self._client.drain_commands():
            try:
                self._route(cmd)
            except Exception:  # noqa: BLE001
                log.warning("error routing command %s", getattr(cmd, "kind", "?"), exc_info=True)
        now = time.monotonic()
        if now - self._last_health_scan_t >= _HEALTH_SCAN_INTERVAL_S:
            self._last_health_scan_t = now
            self._scan_worker_health(now)
            self._scan_model_server_health(now)
        # Throttled (~1 Hz) system-CPU sample fanned out to every worker so the
        # per-camera governor can back off collectively when the machine is hot.
        if now - getattr(self, "_last_cpu_sample_t", 0.0) >= _CPU_SAMPLE_INTERVAL_S:
            self._last_cpu_sample_t = now
            try:
                from autoptz.engine.runtime.diagnostics import system_metrics

                pct = float(system_metrics().get("cpu_percent", 0.0) or 0.0)
            except Exception:  # noqa: BLE001
                pct = 0.0
            for worker in self._workers.values():
                setter = getattr(worker, "set_system_cpu_pressure", None)
                if setter is not None:
                    setter(pct)

    def _pump_loop(self) -> None:
        while not self._pump_stop.is_set():
            t0 = time.monotonic()
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001
                # Was DEBUG-only: a pump-tick fault (health scan / command fan-out)
                # was invisible at the default level.  Promote to a throttled
                # WARNING so a persistent fault is visible without spamming at the
                # pump rate.  The pump keeps running.
                if t0 - self._last_pump_warn_t >= _TICK_WARN_INTERVAL_S:
                    self._last_pump_warn_t = t0
                    log.warning("pump tick error (%s); continuing", exc, exc_info=True)
            elapsed = time.monotonic() - t0
            self._pump_stop.wait(max(0.0, _PUMP_INTERVAL_S - elapsed))

    # ── worker health monitoring ─────────────────────────────────────────────────

    def _worker_hung(self, cid: str, now: float) -> bool:
        """True iff an alive worker has gone silent past the warmup grace window.

        Pure predicate (no side effects).  A worker spawned less than
        ``_WORKER_WARMUP_GRACE_S`` ago is never hung (it is still opening the
        camera / building models).  Past warmup, the worker is hung iff its most
        recent telemetry is older than ``_WORKER_HANG_S`` — and a worker that has
        never reported telemetry at all is anchored to its spawn time, so a
        worker that never starts streaming is eventually flagged.
        """
        spawn_t = self._spawn_t.get(cid)
        if spawn_t is None or (now - spawn_t) < _WORKER_WARMUP_GRACE_S:
            return False
        last_seen = self._last_telemetry_t.get(cid, spawn_t)
        return (now - last_seen) > _WORKER_HANG_S

    def _worker_inference_dead(self, cid: str, worker: Any, now: float) -> bool:
        """True iff an alive (capture-thread-up) worker's INFERENCE thread is dead.

        Complementary to ``_worker_hung``: telemetry is emitted by the capture
        thread, so a capture thread that is still streaming masks a dead/stalled
        inference thread — the worker's own watchdog stops PTZ safely but never
        restarts the thread.  Pure predicate (no side effects).

        Mirrors ``_worker_hung``'s spawn-time warmup grace: a freshly (re)spawned
        worker is still opening the camera / building its inference models and has
        not completed a first inference tick yet, so it must never be flagged
        during ``_WORKER_WARMUP_GRACE_S`` regardless of what its inference-health
        surface reports.

        Only in-process (threaded) ``CameraWorker`` instances expose the
        inference-thread health surface; model-server process handles
        (``_is_process_worker``) are monitored by their own liveness path
        (``is_alive()`` on the child process) and are never subject to this
        predicate.
        """
        if getattr(worker, "_is_process_worker", False):
            return False
        spawn_t = self._spawn_t.get(cid)
        if spawn_t is None or (now - spawn_t) < _WORKER_WARMUP_GRACE_S:
            return False
        stalled_for = getattr(worker, "inference_stalled_for", None)
        if callable(stalled_for) and stalled_for(now) > _INFER_RESTART_S:
            return True
        thread_alive = getattr(worker, "inference_thread_alive", None)
        if callable(thread_alive) and not thread_alive():
            return True
        return False

    def _scan_worker_health(self, now: float) -> None:
        """Check every worker's liveness and restart any that have died.

        Throttled by the caller (``tick()``) to run at most every
        ``_HEALTH_SCAN_INTERVAL_S`` seconds.  Uses a locked snapshot of
        ``_workers`` so the scan never holds the lock across blocking calls
        (``worker.stop()`` or ``_spawn_worker()``).
        """
        if not self._running:
            return
        with self._lock:
            snapshot = list(self._workers.items())

        for cid, worker in snapshot:
            with self._lock:
                starting = cid not in self._started_ids
            if starting:
                continue  # still inside start(): not judgeable yet
            alive = False
            try:
                alive = bool(worker.is_alive())
            except Exception:  # noqa: BLE001
                log.debug("camera_id=%s is_alive() raised", cid, exc_info=True)

            inference_dead = False
            if alive:
                try:
                    inference_dead = self._worker_inference_dead(cid, worker, now)
                except Exception:  # noqa: BLE001
                    log.debug("camera_id=%s inference-death check raised", cid, exc_info=True)

            hung = alive and (self._worker_hung(cid, now) or inference_dead)
            if alive and not hung:
                # Worker is healthy — clear any stale restart state.
                self._restart_state.pop(cid, None)
                continue
            if inference_dead:
                log.warning(
                    "camera_id=%s alive but inference thread dead/stalled (>%.1fs) — "
                    "treating as hung",
                    cid,
                    _INFER_RESTART_S,
                )
            elif hung:
                log.warning(
                    "camera_id=%s alive but telemetry stale (>%.1fs) — treating as hung",
                    cid,
                    _WORKER_HANG_S,
                )

            # Worker appears dead (or hung).  Check back-off state.
            attempts, next_allowed_t, _failed = self._restart_state.get(cid, (0, 0.0, False))

            if attempts >= _MAX_RESTART_ATTEMPTS:
                # Already gave up — the permanent-failure ERROR was logged once
                # when attempts first hit the cap (see the cap branch below); the
                # latched ``failed`` flag keeps subsequent scans silent.
                continue

            if now < next_allowed_t:
                # Still in the back-off window — do nothing this scan.
                continue

            # Attempt a restart.
            log.info(
                "camera_id=%s capture thread died — restarting (attempt %d/%d)",
                cid,
                attempts + 1,
                _MAX_RESTART_ATTEMPTS,
            )
            try:
                worker.stop()
            except Exception:  # noqa: BLE001
                log.debug("camera_id=%s stop() before restart failed", cid, exc_info=True)

            if getattr(worker, "state", None) == "failed":
                log.error("camera_id=%s restart deferred until shutdown completes", cid)
                with self._lock:
                    self._restart_state[cid] = (attempts + 1, now + 5.0, False)
                continue

            with self._lock:
                # Guard: camera may have been explicitly removed since the snapshot.
                # Note: tick() (command routing + health scan) runs on a single
                # thread, so _on_remove_camera and this scan cannot truly interleave;
                # this re-check is belt-and-suspenders against external direct calls.
                if cid in self._workers:
                    del self._workers[cid]
                    self._started_ids.discard(cid)
                else:
                    # Removed concurrently — clear state and skip the respawn.
                    self._restart_state.pop(cid, None)
                    continue

            new_attempts = attempts + 1
            backoff = min(_MAX_BACKOFF_S, _BASE_BACKOFF_S * (2 ** (new_attempts - 1)))

            if new_attempts >= _MAX_RESTART_ATTEMPTS:
                # Latch the permanent-failure flag so is_camera_failed()/the UI can
                # surface it, and log a single clear ERROR (future scans hit the
                # "already gave up" guard above and stay silent).
                self._restart_state[cid] = (new_attempts, now + backoff, True)
                log.error(
                    "camera_id=%s permanently failed: %d auto-restart attempts "
                    "exhausted — giving up (camera will not be relaunched until "
                    "removed/re-added)",
                    cid,
                    new_attempts,
                )
                # Don't respawn; keep the sentinel so future scans skip this camera.
                continue

            self._restart_state[cid] = (new_attempts, now + backoff, False)

            try:
                self._spawn_worker(cid)
            except Exception:  # noqa: BLE001
                log.warning("camera_id=%s respawn failed", cid, exc_info=True)

    def _scan_model_server_health(self, now: float) -> None:
        """Respawn the shared model-server process if it died (model-server mode).

        Mirrors :meth:`_scan_worker_health`'s backoff/budget shape exactly (same
        constants, same exponential curve, same cap) rather than inventing a new
        mechanism — there is just one "camera" here (the server process) instead of
        one per real camera, so the state is a single tuple, not a dict.

        ``tick()`` (and therefore this scan) runs on the GUI thread in the shipped
        app, so a respawn attempt must never block it: starting the child and
        waiting for its ready-handshake are split across ticks, and so is draining
        the OLD process out before a late-camera attach's restart (see
        :meth:`_poll_model_server_drain`, dispatched first). ``_ms_spawn_deadline``
        is None when no respawn is in flight; while it is set, this method only
        POLLS the ready Event (never ``.wait()`` with a timeout) and otherwise
        no-ops until the deadline passes. ``_model_server_down`` stays set for the
        whole spawning+backoff window so every camera's ``InferenceClient``
        fast-fails instead of blocking a timeout per frame.

        On respawn: reuse the SAME ``_infer_req_q`` / ``_infer_resp_qs`` (shm re-
        attach on the server side is already lazy per-request — see
        :func:`autoptz.engine.pipeline.inference_server.serve`).

        On budget exhaustion: latch ``_model_server_failed_ev`` (queryable via
        :meth:`model_server_failed`) and ask every model-server-mode worker to
        ``refresh_detector_from_pool()`` — the seam ``RemotePool.detector()`` uses
        to swap in a local detector — so detection continues in degraded mode.
        """
        from autoptz.engine.runtime.flags import env_model_server

        if not env_model_server() or self._model_server_proc is None:
            return

        if self._ms_drain_proc is not None:
            self._poll_model_server_drain(now)
            return

        if self._ms_spawn_deadline is not None:
            self._poll_model_server_spawn(now)
            return

        try:
            alive = bool(self._model_server_proc.is_alive())
        except Exception:  # noqa: BLE001
            alive = False
        if alive:
            self._ms_restart_state = (0, 0.0, False)
            return

        attempts, next_allowed_t, _failed = self._ms_restart_state
        if attempts >= _MAX_RESTART_ATTEMPTS:
            return  # already gave up — the permanent-failure ERROR was logged once
        if now < next_allowed_t:
            return  # still in the back-off window

        log.info(
            "model-server process died — restarting (attempt %d/%d)",
            attempts + 1,
            _MAX_RESTART_ATTEMPTS,
        )
        new_attempts = attempts + 1
        backoff = min(_MAX_BACKOFF_S, _BASE_BACKOFF_S * (2 ** (new_attempts - 1)))

        if new_attempts >= _MAX_RESTART_ATTEMPTS:
            self._ms_restart_state = (new_attempts, now + backoff, True)
            log.error(
                "shared detection server permanently failed: %d auto-restart attempts "
                "exhausted — cameras continue with their own built-in detectors.",
                new_attempts,
            )
            if self._model_server_failed_ev is not None:
                self._model_server_failed_ev.set()
            self._refresh_model_server_workers()
            return

        self._ms_restart_state = (new_attempts, now + backoff, False)
        if self._model_server_down is not None:
            self._model_server_down.set()
        self._respawn_model_server(now)

    def _poll_model_server_spawn(self, now: float) -> None:
        """Non-blocking continuation of an in-flight respawn attempt.

        Called on every scan tick while ``_ms_spawn_deadline`` is set. Only ever
        polls ``is_set()`` — never ``.wait()`` with a nonzero timeout — so a slow
        or stuck child cannot stall the GUI thread. The down-gate stays set for the
        whole spawning window regardless of outcome; it is only cleared on success.
        """
        ready = self._ms_ready_ev
        deadline = self._ms_spawn_deadline
        assert deadline is not None  # guarded by caller

        if ready is not None and ready.is_set():
            # Respawn succeeded — same reset the old alive-branch did.
            self._ms_spawn_deadline = None
            self._ms_ready_ev = None
            self._ms_restart_state = (0, 0.0, False)
            if self._model_server_down is not None:
                self._model_server_down.clear()
            if self._model_server_failed_ev is not None and self._model_server_failed_ev.is_set():
                # A PRIOR budget exhaustion had latched every RemotePool onto its
                # local-fallback detector (see RemotePool.detector()); this fresh
                # server is confirmed healthy (ready-handshake just arrived), so
                # clear the flag or every camera — including one added after this
                # very respawn, via _attach_camera_to_model_server — would stay on
                # local fallback forever despite a working shared server.
                self._model_server_failed_ev.clear()
                self._refresh_model_server_workers()
                log.info("shared detection server recovered — resuming for all cameras.")
            log.info("model-server respawned successfully — resuming shared detection.")
            return

        if now < deadline:
            return  # still spawning; check again next tick

        # Deadline exceeded without a ready signal — treat exactly like a failed
        # attempt: kill the stuck child (best-effort, non-blocking join) and apply
        # the same backoff/budget accounting _scan_model_server_health uses. The
        # down-gate is deliberately left set — the caller (next tick) may either
        # retry or, at budget exhaustion, trigger the local-fallback path.
        log.warning("respawned model-server slow to accept requests — treating as failed.")
        self._ms_spawn_deadline = None
        self._ms_ready_ev = None
        proc = self._model_server_proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                log.debug("failed to terminate stuck model-server child", exc_info=True)
            try:
                proc.join(timeout=0.5)
            except Exception:  # noqa: BLE001
                log.debug("failed to join stuck model-server child", exc_info=True)

        attempts, _next_allowed_t, _failed = self._ms_restart_state
        backoff = min(_MAX_BACKOFF_S, _BASE_BACKOFF_S * (2 ** (attempts - 1)))
        if attempts >= _MAX_RESTART_ATTEMPTS:
            self._ms_restart_state = (attempts, now + backoff, True)
            log.error(
                "shared detection server permanently failed: %d auto-restart attempts "
                "exhausted — cameras continue with their own built-in detectors.",
                attempts,
            )
            if self._model_server_failed_ev is not None:
                self._model_server_failed_ev.set()
            self._refresh_model_server_workers()
        else:
            self._ms_restart_state = (attempts, now + backoff, False)
        # Gate stays set (never cleared here) — next scan either retries after the
        # backoff window or the caller above has already routed to fallback.

    def _respawn_model_server(self, now: float) -> None:
        """Start a fresh server process reusing the existing queues and record a
        spawn deadline; the ready-handshake is polled on later ticks by
        :meth:`_poll_model_server_spawn`, never awaited here — starting a child
        process is fast, so this itself does not block the caller."""
        try:
            import multiprocessing as mp

            from autoptz.engine.pipeline.inference_server import run_inference_server

            ctx = mp.get_context("spawn")
            self._model_server_stop = ctx.Event()
            ready = ctx.Event()
            self._model_server_proc = ctx.Process(
                target=run_inference_server,
                args=(
                    self._infer_req_q,
                    self._infer_resp_qs,
                    list(self._model_server_camera_ids),
                    self._resolve_detector_tier(),
                    self._any_unified_pose(),
                    ready,
                    self._model_server_stop,
                ),
                name="model-server",
                daemon=True,
            )
            self._model_server_proc.start()
            self._ms_ready_ev = ready
            self._ms_spawn_deadline = now + _MS_SPAWN_TIMEOUT_S
        except Exception:  # noqa: BLE001 — respawn is best-effort; next scan retries
            log.warning("model-server respawn failed", exc_info=True)
            self._ms_ready_ev = None
            self._ms_spawn_deadline = None
            # Gate stays set: the outer backoff/budget accounting already ran for
            # this attempt, so the next scan either retries (after backoff) or
            # routes to fallback (budget exhausted) — see
            # _scan_model_server_health / _poll_model_server_spawn.

    def _attach_camera_to_model_server(self, camera_id: str) -> Any | None:
        """Give a camera added AFTER the shared server started its own IPC slot.

        The server's response-queue set is fixed at spawn (an ``mp.Queue`` can only
        cross the process boundary via spawn args), so a late camera — including a
        remove + re-add, which mints a NEW camera id — gets a slot by restarting
        the server process with the updated queue dict. This reuses the R-3 respawn
        machinery: the down-gate holds while the fresh server boots, every existing
        camera's ``InferenceClient`` fast-fails (serving empty) instead of blocking,
        and predictive coast keeps their tracking smooth through the ~2s swap.

        This method itself never blocks: it registers the new queue/slot and the
        graceful stop signal (all cheap), then hands the OLD process off to
        :meth:`_poll_model_server_drain` — ticked from :meth:`_scan_model_server_health`
        — instead of joining here. ``_on_add_camera`` (this method's only caller) runs
        on the GUI-thread ``tick()``, so a slow-to-exit old server must not stall it;
        the down-gate already set below means every camera (including the new one)
        fast-fails on detection until the drain+respawn actually completes a beat
        later, exactly like the existing crash-respawn window.

        Returns the new response queue, or ``None`` when there is no live server to
        attach to (the caller then falls back to the threaded pipeline, as before).
        """
        if self._infer_req_q is None or self._model_server_proc is None:
            return None
        try:
            import multiprocessing as mp

            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            self._infer_resp_qs[camera_id] = q
            if camera_id not in self._model_server_camera_ids:
                self._model_server_camera_ids.append(camera_id)
            log.info(
                "camera %s added after the shared detection server started — "
                "restarting the server with an updated slot set (other cameras "
                "coast briefly).",
                camera_id,
            )
            if self._model_server_down is not None:
                self._model_server_down.set()
            old_proc = self._model_server_proc
            stop_ev = self._model_server_stop
            if stop_ev is not None:
                try:
                    stop_ev.set()  # graceful: serve() drains out on its own
                except Exception:  # noqa: BLE001
                    log.debug("model-server stop event set failed", exc_info=True)
            # Drain, do NOT kill, on THIS call: the old server is parked in
            # ``req_q.get()``, and terminating a process inside a
            # multiprocessing.Queue read poisons the SHARED request queue (the dead
            # reader holds the queue's reader lock / leaves a partial length-prefixed
            # message in the pipe) — the respawned server then never receives a
            # single request and every camera loses detection until the app
            # restarts.  The serve loop polls the stop event every ≤0.2s, so it
            # typically exits in ~a quarter second; terminate() stays only as the
            # escalation _poll_model_server_drain applies for a truly wedged
            # process.  Handing the deadline off (instead of joining here) is what
            # keeps this call non-blocking.
            self._ms_drain_proc = old_proc
            self._ms_drain_deadline = time.monotonic() + _MS_DRAIN_TIMEOUT_S
        except Exception:  # noqa: BLE001 — attach is best-effort; threaded fallback below
            log.warning(
                "late model-server attach for camera %s failed — falling back to "
                "the threaded pipeline.",
                camera_id,
                exc_info=True,
            )
            self._infer_resp_qs.pop(camera_id, None)
            return None
        return q

    def _poll_model_server_drain(self, now: float) -> None:
        """Non-blocking continuation of an in-flight old-server drain.

        Dispatched from :meth:`_scan_model_server_health` on every health-scan tick
        while ``_ms_drain_proc`` is set (a late-camera attach is waiting for the OLD
        server to exit before :meth:`_respawn_model_server` starts the new one).
        Only ever polls ``is_alive()`` — never ``.join()`` with a nonzero timeout —
        so a slow-to-exit old server cannot stall the GUI thread's ``tick()``.
        """
        proc = self._ms_drain_proc
        if proc is None:
            return
        deadline = self._ms_drain_deadline
        assert deadline is not None  # guarded by caller

        try:
            alive = bool(proc.is_alive())
        except Exception:  # noqa: BLE001
            alive = False
        if not alive:
            self._ms_drain_proc = None
            self._ms_drain_deadline = None
            self._respawn_model_server(now)
            return

        if now < deadline:
            return  # still draining; check again next tick

        log.warning(
            "old model-server did not drain within %.1fs — terminating; the "
            "shared request queue may be poisoned (cameras may need an "
            "engine restart to regain detection).",
            _MS_DRAIN_TIMEOUT_S,
        )
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            log.debug("old model-server terminate failed", exc_info=True)
        try:
            proc.join(timeout=0.5)
        except Exception:  # noqa: BLE001
            log.debug("old model-server join failed", exc_info=True)
        self._ms_drain_proc = None
        self._ms_drain_deadline = None
        self._respawn_model_server(now)

    def _refresh_model_server_workers(self) -> None:
        """Ask every model-server-mode camera worker to re-pull its detector from
        the pool — the seam RemotePool uses to swap in a local detector once the
        supervisor has given up on the shared server."""
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            if not getattr(worker, "_is_process_worker", False):
                continue
            refresh = getattr(worker, "refresh_detector_from_pool", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception:  # noqa: BLE001
                    log.debug("model-server fallback refresh failed", exc_info=True)

    # ── command routing ─────────────────────────────────────────────────────────

    def _route(self, cmd: Any) -> None:
        kind = cmd.kind
        if kind == CmdKind.ADD_CAMERA:
            self._on_add_camera(cmd)
        elif kind == CmdKind.REMOVE_CAMERA:
            self._on_remove_camera(cmd)
        elif kind == CmdKind.ENABLE_TRACKING:
            self._on_enable_tracking(cmd)
        elif kind == CmdKind.SET_TARGET:
            self._on_set_target(cmd)
        elif kind == CmdKind.SET_TARGET_IDENTITY:
            self._on_set_target_identity(cmd)
        elif kind == CmdKind.PTZ_NUDGE:
            self._on_ptz_nudge(cmd)
        elif kind == CmdKind.SET_TARGET_FPS:
            self._on_set_target_fps(cmd)
        elif kind == CmdKind.PTZ_SAVE_PRESET_SLOT:
            self._on_save_ptz_preset(cmd)
        elif kind == CmdKind.PTZ_RECALL_PRESET_SLOT:
            self._on_recall_ptz_preset(cmd)
        elif kind == CmdKind.PTZ_HOME:
            self._on_ptz_home(cmd)
        elif kind == CmdKind.PTZ_MENU:
            self._on_ptz_menu(cmd)
        elif kind == CmdKind.SET_FEATURES:
            self._on_set_features(cmd)
        elif kind == CmdKind.UPDATE_CONFIG:
            self._on_update_config(cmd)
        elif kind == CmdKind.ENROLL_IDENTITY:
            self._on_enroll_identity(cmd)
        elif kind == CmdKind.RENAME_IDENTITY:
            self._on_rename_identity(cmd)
        elif kind == CmdKind.DELETE_IDENTITY:
            self._on_delete_identity(cmd)
        # Remaining commands (named-preset, layouts) are UI/store concerns with
        # no per-worker effect yet; they are intentionally ignored here so the
        # pump never errors on them.

    def _on_add_camera(self, cmd: AddCameraCmd) -> None:
        # _spawn_worker dedupes + registers under the lock and starts the worker
        # outside it (camera open can block).
        if cmd.camera_id:
            self._spawn_worker(cmd.camera_id)

    def _on_remove_camera(self, cmd: RemoveCameraCmd) -> None:
        cid = cmd.camera_id or ""
        with self._lock:
            worker = self._workers.pop(cid, None)
        # Clear any pending restart state so a removed camera isn't resurrected.
        self._restart_state.pop(cid, None)
        self._last_telemetry_t.pop(cid, None)
        self._spawn_t.pop(cid, None)
        self._started_ids.discard(cid)
        # Drop the camera's model-server slot: each leaked mp.Queue holds pipe fds
        # + a feeder thread, and the next server respawn would re-pickle queues for
        # cameras that no longer exist.  (The running server keeps its own copy of
        # the dict and safely ignores requests for unknown cameras.)
        self._infer_resp_qs.pop(cid, None)
        try:
            self._model_server_camera_ids.remove(cid)
        except ValueError:
            pass
        if worker is not None:
            try:
                worker.stop()
            except Exception:  # noqa: BLE001
                log.warning("error stopping removed worker %s", cmd.camera_id, exc_info=True)
            try:
                self._client.request_provider_detach(cid)
            except Exception:  # noqa: BLE001
                log.debug("provider detach request failed for %s", cmd.camera_id, exc_info=True)

    def _on_enable_tracking(self, cmd: EnableTrackingCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None:
            worker.enable_tracking(cmd.enabled)

    def _on_set_target(self, cmd: SetTargetCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None:
            worker.set_target(cmd.track_id)

    def _on_set_target_identity(self, cmd: SetTargetIdentityCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None and hasattr(worker, "set_target_identity"):
            worker.set_target_identity(cmd.identity_id)

    def _on_enroll_identity(self, cmd: EnrollIdentityCmd) -> None:
        """Bind a clicked track's face to the (new or existing) identity.

        The UI created/looked-up the identity in the shared gallery already; the
        worker captures the track's current face embedding on the next face tick
        so the named person is recognised on every camera afterwards.
        """
        worker = self._get(cmd.camera_id)
        if (
            worker is not None
            and cmd.track_id is not None
            and cmd.identity_id
            and hasattr(worker, "enroll_track")
        ):
            worker.enroll_track(
                cmd.track_id,
                cmd.identity_id,
                cmd.identity_name,
                getattr(cmd, "click_x", None),
                getattr(cmd, "click_y", None),
            )

    def _on_rename_identity(self, cmd: Any) -> None:
        """Apply a rename/label/touch to the shared gallery, then relay the
        updated record to every process-mode child.

        The UI already mutated the shared (parent) gallery, so the rename here is
        an idempotent re-apply; the point of the handler is the relay — each
        process child holds its OWN gallery and would otherwise only learn about
        face-DB edits on restart.  ``merge`` and enable/disable arrive as a
        rename-to-the-current-name "touch": the relayed record carries the merged
        embeddings / new enabled state.
        """
        if not cmd.identity_id:
            return
        service = self._ensure_identity_service()
        if service is None:
            return
        try:
            service.rename(cmd.identity_id, cmd.new_name)
        except Exception:  # noqa: BLE001
            log.debug("identity rename in shared gallery failed", exc_info=True)
        try:
            record = service.get(cmd.identity_id)
        except Exception:  # noqa: BLE001
            record = None
        if record is not None:
            # source_cid="" → no worker matches, so this relays to ALL process
            # children (a UI edit has no source camera).
            self._relay_identity_to_siblings("", record)

    def _on_delete_identity(self, cmd: Any) -> None:
        """Delete from the shared gallery, then tell every process-mode child.

        Without the broadcast a process child keeps matching (and following) an
        identity the user deleted until its next restart.
        """
        if not cmd.identity_id:
            return
        service = self._ensure_identity_service()
        if service is not None:
            try:
                service.delete(cmd.identity_id)
            except Exception:  # noqa: BLE001
                log.debug("identity delete in shared gallery failed", exc_info=True)
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            # Threads share the gallery but have independent track caches.
            method = (
                "delete_identity"
                if getattr(worker, "_is_process_worker", False)
                else "forget_identity_tracks"
            )
            drop = getattr(worker, method, None)
            if callable(drop):
                try:
                    drop(cmd.identity_id)
                except Exception:  # noqa: BLE001
                    log.debug("identity delete relay failed", exc_info=True)

    def _on_ptz_nudge(self, cmd: PtzNudgeCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None:
            worker.ptz_nudge(cmd.pan_speed, cmd.tilt_speed, cmd.zoom_speed)

    def _on_set_target_fps(self, cmd: SetTargetFpsCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None and hasattr(worker, "set_target_fps"):
            worker.set_target_fps(cmd.fps)

    def _on_save_ptz_preset(self, cmd: SavePtzPresetCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None and hasattr(worker, "save_ptz_preset"):
            worker.save_ptz_preset(cmd.slot)

    def _on_recall_ptz_preset(self, cmd: RecallPtzPresetCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None and hasattr(worker, "recall_ptz_preset"):
            worker.recall_ptz_preset(cmd.slot)

    def _on_ptz_home(self, cmd: PtzHomeCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None and hasattr(worker, "ptz_home"):
            worker.ptz_home()

    def _on_ptz_menu(self, cmd: PtzMenuCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is not None and hasattr(worker, "ptz_menu"):
            worker.ptz_menu()

    def _on_set_features(self, cmd: SetFeaturesCmd) -> None:
        """Global feature switches → cache + apply to every worker live."""
        prev = dict(self._features)
        new_features = dict(cmd.features or {})
        self._features = new_features
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            if hasattr(worker, "set_features"):
                try:
                    worker.set_features(dict(new_features))
                except Exception:  # noqa: BLE001
                    log.debug("worker.set_features failed", exc_info=True)
        # Free the shared pool's copy of any subsystem just switched off so its
        # ORT session is reclaimed once the workers drop their refs too.  ReID is
        # per-worker (not pooled), so the workers' own release is sufficient.
        self._release_disabled_pool_models(prev, new_features)

    def _release_disabled_pool_models(
        self,
        prev: dict[str, bool],
        cur: dict[str, bool],
    ) -> None:
        pool = self._inference_pool
        if pool is None:
            return

        def turned_off(key: str) -> bool:
            return bool(prev.get(key, True)) and not bool(cur.get(key, True))

        releases = (
            ("detection", "release_detector"),
            ("face_recognition", "release_face"),
            ("pose", "release_pose"),
            ("reid", "release_reid"),
        )
        for feature, method in releases:
            if not turned_off(feature):
                continue
            fn = getattr(pool, method, None)
            if callable(fn):
                try:
                    fn()
                except Exception:  # noqa: BLE001
                    log.debug("pool %s failed", method, exc_info=True)

    def release_model_sessions(self, *, include_face: bool = False) -> None:
        """Free detector/pose ORT sessions (pool + workers) before a cache mutation.

        Windows refuses to delete/replace a model file while onnxruntime still has
        it open, so the UI calls this *before* downloading/removing files: the pool
        drops its shared models and each worker synchronously releases its refs,
        then a ``gc.collect()`` finalises the sessions so the OS handles are gone.
        POSIX tolerates unlink-while-open, which is why the old (release-after)
        order only failed on Windows.

        ``include_face`` additionally releases the shared insightface face session —
        set ONLY for a face-pack download/remove.  Left False for detector/pose ops
        so an unrelated cache change never drops and reloads the ~1.3 GB face pack.
        """
        if not self._running:
            return
        pool = self._inference_pool
        if pool is not None:
            methods = ["release_detector", "release_pose"]
            if include_face:
                methods.append("release_face")
            for method in methods:
                fn = getattr(pool, method, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:  # noqa: BLE001
                        log.debug("pool %s failed", method, exc_info=True)
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            release = getattr(worker, "release_inference_models", None)
            if callable(release):
                try:
                    # Block briefly so the inference thread actually drops its refs
                    # before we GC + mutate; the file-op retry covers any residual.
                    release(wait=1.0, include_face=include_face)
                except TypeError:
                    release(wait=1.0)  # older/test workers without include_face
                except Exception:  # noqa: BLE001
                    log.debug("worker model release failed", exc_info=True)
        import gc

        gc.collect()

    def rebuild_model_sessions(self, *, include_face: bool = False) -> None:
        """Rebuild detector/pose from the (now-refreshed) cache after a mutation.

        Each worker force-reloads from the shared pool — yielding the new model, or
        live-preview-only when the files were removed.  ``include_face`` also
        rebuilds the face stack (only for a face-pack op).  Pairs with
        :meth:`release_model_sessions`.
        """
        if not self._running:
            return
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            reload = getattr(worker, "reload_inference_models", None)
            if callable(reload):
                try:
                    reload(include_face=include_face)
                except TypeError:
                    reload()  # older/test workers without include_face
                except Exception:  # noqa: BLE001
                    log.debug("worker model reload failed", exc_info=True)

    def apply_model_cache_changed(self) -> None:
        """Release then rebuild model sessions in one call (release-before-rebuild).

        Retained for callers that mutate the cache and only signal afterward; the
        Model Manager now calls :meth:`release_model_sessions` *before* the mutation
        and :meth:`rebuild_model_sessions` after, which is what makes delete/replace
        work on Windows.
        """
        self.release_model_sessions()
        self.rebuild_model_sessions()

    def _on_update_config(self, cmd: UpdateCameraConfigCmd) -> None:
        worker = self._get(cmd.camera_id)
        if worker is None:
            return
        config = self._resolve_config(cmd.camera_id or "")
        if config is not None:
            worker.update_config(config)

    # ── worker management ───────────────────────────────────────────────────────

    def _ensure_identity_service(self) -> Any | None:
        """Build (once) the shared identity gallery backed by the store.

        Never raises — returns ``None`` if the identity stack is unavailable so
        workers fall back to per-worker / no identity features.
        """
        if self._identity_service is not None:
            return self._identity_service
        try:
            from autoptz.engine.identity.service import IdentityService

            self._identity_service = IdentityService(self._store)
            # Share it with the client so UI identity CRUD reaches the matcher.
            if hasattr(self._client, "set_identity_service"):
                self._client.set_identity_service(self._identity_service)
        except Exception:  # noqa: BLE001 — identity stack must never break startup
            log.warning("identity service init failed; identity features off.", exc_info=True)
            self._identity_service = None
        return self._identity_service

    def _ensure_inference_pool(self) -> Any | None:
        """Build (once) the shared detector/face/pose inference pool.

        Never raises — returns ``None`` if the pool module/models are unavailable
        so workers fall back to building their own per-worker models (preserving
        the previous behaviour and the test fakes).
        """
        with self._lock:
            if self._inference_pool is not None:
                return self._inference_pool
            try:
                from autoptz.engine.pipeline.pool import build_inference_pool

                tier = "auto"
                try:
                    getter = getattr(self._client, "getDetectorModelTier", None)
                    if callable(getter):
                        tier = str(getter() or "auto")
                except Exception:  # noqa: BLE001
                    tier = "auto"
                self._inference_pool = build_inference_pool(
                    detector_tier=tier,
                    unified_pose=self._any_unified_pose(),
                    allow_model_download=False,
                    face_threads=self._shared_face_threads,
                )
            except Exception:  # noqa: BLE001 — pool is an optimisation, never load-bearing
                log.warning("inference pool init failed; using per-worker models.", exc_info=True)
                self._inference_pool = None
            return self._inference_pool

    def _resolve_detector_tier(self) -> str:
        tier = "auto"
        try:
            getter = getattr(self._client, "getDetectorModelTier", None)
            if callable(getter):
                tier = str(getter() or "auto")
        except Exception:  # noqa: BLE001
            tier = "auto"
        return tier

    def _ensure_model_server(self, camera_ids: list[str]) -> None:
        """Spawn the ONE shared model-server process (model-server mode only).

        Creates the shared request queue + a response queue per camera, then spawns
        the server holding the single detector. Camera children get these handles via
        :meth:`_make_worker` and delegate detection to it (one model set, no RAM
        cliff). Best-effort: a failure leaves it off and children fall back to their
        own detector. No-op when the flag is off or already started.
        """
        from autoptz.engine.runtime.flags import env_model_server

        if not env_model_server() or self._model_server_proc is not None:
            return
        try:
            import multiprocessing as mp

            from autoptz.engine.pipeline.inference_server import run_inference_server

            ctx = mp.get_context("spawn")
            self._infer_req_q = ctx.Queue()
            self._infer_resp_qs = {cid: ctx.Queue() for cid in camera_ids}
            self._model_server_stop = ctx.Event()
            self._model_server_down = ctx.Event()
            self._model_server_failed_ev = ctx.Event()
            self._model_server_camera_ids = list(camera_ids)
            self._ms_restart_state = (0, 0.0, False)
            ready = ctx.Event()
            tier = self._resolve_detector_tier()
            self._model_server_proc = ctx.Process(
                target=run_inference_server,
                args=(
                    self._infer_req_q,
                    self._infer_resp_qs,
                    list(camera_ids),
                    tier,
                    self._any_unified_pose(),
                    ready,
                    self._model_server_stop,
                ),
                name="model-server",
                daemon=True,
            )
            self._model_server_proc.start()
            # The server signals ready as soon as it is ACCEPTING requests (it loads the
            # detector in the background and serves [] until it is in), so this returns
            # near-instantly — it does not block the caller for the whole model load.
            if not ready.wait(timeout=30.0):
                log.warning(
                    "model-server slow to accept requests; cameras get empty "
                    "detections until it catches up."
                )
            log.info("model-server ON — 1 shared detector serving %d camera(s)", len(camera_ids))
        except Exception:  # noqa: BLE001 — never load-bearing; children fall back
            log.warning(
                "model-server init failed; cameras build their own detector.", exc_info=True
            )
            # Clear the half-built handles so children fall back to a LOCAL detector
            # instead of delegating to a server that never came up.
            self._model_server_proc = None
            self._model_server_stop = None
            self._infer_req_q = None
            self._infer_resp_qs = {}
            self._model_server_down = None
            self._model_server_failed_ev = None

    def _apply_hardware_env(self, camera_count: int) -> None:
        """Publish global hardware prefs into the environment before workers start.

        :func:`autoptz.engine.runtime.inference.prefs_from_env` reads these for
        every ORT session, so prefs reach the per-camera worker threads and any
        model-server camera child that inherits the env, without threading them
        through the command schema.
        """
        import os

        from autoptz.config.models import HardwarePrefs
        from autoptz.engine.runtime.flags import apply_opencv_thread_cap, apply_thread_caps

        try:
            raw = self._store.get_setting("hardware", {}) if self._store is not None else {}
            hw = HardwarePrefs.model_validate(raw) if raw else HardwarePrefs()
        except Exception:  # noqa: BLE001 — bad/absent prefs fall back to defaults
            hw = HardwarePrefs()

        if hw.force_ep:
            os.environ["AUTOPTZ_FORCE_EP"] = hw.force_ep
        else:
            os.environ.pop("AUTOPTZ_FORCE_EP", None)
        os.environ["AUTOPTZ_PRECISION"] = hw.precision

        if hw.intra_op_threads:
            threads = int(hw.intra_op_threads)
        else:
            # Spread cores across cameras so several workers don't oversubscribe,
            # and reserve one core for the capture/UI/paint threads so inference
            # can't starve the very pipeline that feeds it (keeps preview smooth).
            cores = os.cpu_count() or 4
            usable = max(1, cores - 1)
            threads = max(1, usable // max(1, camera_count))
        # Only ONE face call runs at a time across this supervisor's cameras.
        # Dividing its threads by camera count compounds the queue delay.
        self._shared_face_threads = int(
            hw.intra_op_threads or min(4, max(1, (os.cpu_count() or 4) // 3))
        )
        os.environ["AUTOPTZ_ORT_INTRA_THREADS"] = str(threads)

        # OpenCV keeps its OWN thread pool for resize/letterbox and the per-frame
        # optical flow (ego-motion), defaulting to *all* cores. With several camera
        # threads each firing cv2 work that oversubscribes the CPU and is a real
        # source of the frame-time/CPU spikes — ORT alone was capped, OpenCV was not.
        # Cap it to the same per-camera budget. Published too so a model-server
        # camera child (which doesn't run this code) can re-apply it in-process.
        os.environ["AUTOPTZ_CV2_THREADS"] = str(threads)
        apply_opencv_thread_cap(threads)

        # Cap OMP/BLAS/MKL/NumExpr env vars and the torch intra-op pool to the
        # same per-camera budget.  Env vars reach any library not yet imported
        # (and any model-server camera child that inherits the env before first
        # import); torch.set_num_threads() reaches the already-running
        # pool regardless of import order.
        apply_thread_caps(threads)

        log.info(
            "hardware prefs → env | force_ep=%s precision=%s intra_threads=%s "
            "(ORT+OpenCV+OMP+BLAS+MKL+NumExpr+torch) (cores=%s, cameras=%s)",
            hw.force_ep or "auto",
            hw.precision,
            threads,
            os.cpu_count(),
            camera_count,
        )

        self._apply_experimental_env()

    def _apply_experimental_env(self) -> None:
        """Publish persisted dev/benchmark flag selections into ``os.environ``.

        Read once at engine start (from inside :meth:`_apply_hardware_env`, before
        any worker spawns) so the flags take effect on the next engine run.  Only
        keys registered in ``EXPERIMENTAL_FLAGS`` are managed: for each such key,
        set the env var when the saved value differs from the flag's engine
        default, or pop it (clearing a stale value from a prior selection) when it
        equals the default.  Unknown keys in the saved dict (a flag that was
        removed, an excluded hardware var, the dead per-camera tracking defaults)
        are ignored for env and pruned from the persisted dict.

        A key the user never persisted is left UNTOUCHED: an absent / empty /
        unreadable dict is the feature-inactive baseline, and any env var set
        directly (e.g. exported by the operator, or by a test) survives unchanged.
        """
        from autoptz.engine.runtime.experimental_flags import EXPERIMENTAL_FLAGS

        try:
            saved = self._store.get_setting("experimental_features", {}) if self._store else {}
        except Exception:  # noqa: BLE001 — bad/absent settings fall back to defaults
            saved = {}
        if not isinstance(saved, dict):
            saved = {}

        for flag in EXPERIMENTAL_FLAGS:
            if flag.env_key not in saved:
                # Not persisted by a dev tool → don't clobber a directly-set env var.
                continue
            value = saved[flag.env_key]
            if value != flag.default and value not in (None, ""):
                os.environ[flag.env_key] = str(value)
            else:
                os.environ.pop(flag.env_key, None)

        # Prune keys that are no longer in the registry so the persisted dict does
        # not accumulate dead flags across upgrades.  Only rewrite when something
        # actually changed, to avoid a needless store write on every engine start.
        known = {flag.env_key for flag in EXPERIMENTAL_FLAGS}
        cleaned = {k: v for k, v in saved.items() if k in known}
        if self._store is not None and cleaned != saved:
            try:
                self._store.set_setting("experimental_features", cleaned)
            except Exception:  # noqa: BLE001 — pruning is best-effort
                log.debug("pruning stale experimental_features keys failed", exc_info=True)

    def _make_telemetry_callback(self, camera_id: str) -> Callable[[Any], None]:
        """Wrap push_telemetry so the supervisor records a per-camera last-seen time.

        The wrapper stamps a monotonic timestamp into ``_last_telemetry_t`` on
        every message, then forwards to the UI-facing ``push_telemetry`` unchanged.
        This keeps the 3-arg worker_factory contract and ``push_telemetry`` itself
        untouched while giving the health scan a hang signal for BOTH worker types.
        """
        push = self._client.push_telemetry

        def _cb(msg: Any) -> None:
            self._last_telemetry_t[camera_id] = time.monotonic()
            push(msg)

        return _cb

    def _relay_identity_to_siblings(self, source_cid: str, record: Any) -> None:
        """Broadcast a harvested identity to every OTHER process worker.

        True no-op outside model-server process mode: threaded workers share one
        in-process gallery (so a harvested record is already visible to every
        sibling), so we only relay to workers flagged ``_is_process_worker`` —
        ``ProcessWorkerHandle``s whose child holds a *separate* gallery. Threaded
        ``CameraWorker``s also expose ``ingest_identity`` but are deliberately
        skipped here, keeping the default path free of any cross-thread supervisor
        -lock traffic.  Best-effort per sibling; one failing relay never blocks the
        others.

        The early-return on the disabled path is intentionally lock-free: when no
        process workers are active every worker shares the same in-process gallery,
        so no relay is necessary and we avoid touching the supervisor RLock.
        """
        from autoptz.engine.process_worker import model_server_workers_enabled

        if not model_server_workers_enabled():
            return
        with self._lock:
            siblings = [
                (cid, w)
                for cid, w in self._workers.items()
                if cid != source_cid and getattr(w, "_is_process_worker", False)
            ]
        for cid, worker in siblings:
            relay = getattr(worker, "ingest_identity", None)
            if callable(relay):
                try:
                    relay(record)
                except Exception:  # noqa: BLE001
                    log.debug("identity relay to %s failed", cid, exc_info=True)

    def _make_worker(self, camera_id: str, config: CameraConfig) -> Any:
        """Build a camera worker.

        Production uses the threaded worker.  The only path that crosses a process
        boundary is the shared detection server: camera children run in separate
        processes only when a shared inference request queue and a per-camera
        response queue are ready.  If the server did not start, or the camera was
        added after its fixed queue set was built, fall back to the built-in
        threaded worker.
        """
        on_telemetry = self._make_telemetry_callback(camera_id)
        # Transparency: a configured NDI camera that ingests THIS machine's own
        # AutoPTZ output is a feedback loop (encode + re-decode of our own
        # pixels, possibly nested) — a major, easy-to-miss CPU/frame-drop source.
        # The NDI menu hides these now, but cameras added earlier persist.
        src = getattr(config, "source", None)
        if src is not None and str(getattr(src, "type", "")) == "ndi":
            from autoptz.engine.discovery.ndi import is_own_autoptz_output

            addr = str(getattr(src, "address", "") or "").removeprefix("ndi://")
            cam_name = str(getattr(config, "name", "") or "")
            if is_own_autoptz_output(addr) or is_own_autoptz_output(cam_name):
                log.warning(
                    "camera_id=%s ingests this machine's OWN AutoPTZ NDI output (%s) — "
                    "a feedback loop that re-encodes and re-decodes the same pixels. "
                    "Expect heavy CPU and frame drops; remove this camera unless "
                    "intentional.",
                    camera_id,
                    addr or cam_name,
                )
        from autoptz.engine.process_worker import (
            ProcessWorkerHandle,
            model_server_workers_enabled,
        )

        # ``==`` (not ``is``): ``self._default_worker_factory`` is a bound method, and
        # Python mints a fresh bound-method object on every attribute access, so an
        # ``is`` check here is ALWAYS False — which silently disabled the entire
        # opt-in process path.  Bound methods compare equal by (instance, function),
        # so ``==`` is True only when no custom/test factory was injected.
        use_process = (
            self._worker_factory == self._default_worker_factory and model_server_workers_enabled()
        )
        if not use_process:
            return self._worker_factory(camera_id, config, on_telemetry)
        infer_resp_q = self._infer_resp_qs.get(camera_id)
        if self._infer_req_q is not None and infer_resp_q is None:
            # Camera added (or removed + re-added, which mints a new id) after the
            # server built its fixed queue set — give it a slot via a controlled
            # server restart instead of silently degrading to the threaded
            # pipeline inside the GUI process.
            infer_resp_q = self._attach_camera_to_model_server(camera_id)
        if self._infer_req_q is None or infer_resp_q is None:
            log.warning(
                "shared detection server unavailable for camera %s — this camera "
                "runs the built-in threaded pipeline; restart the engine to attach "
                "it to the shared server.",
                camera_id,
            )
            return self._worker_factory(camera_id, config, on_telemetry)

        tier = self._resolve_detector_tier()
        db_path = ""
        try:
            db_path = str(getattr(self._store, "_path", "") or "")
        except Exception:  # noqa: BLE001
            db_path = ""
        log.info("spawning camera %s as a model-server camera process", camera_id)
        try:
            camera_count = len(self._client.cameraModel.camera_ids())
        except Exception:  # noqa: BLE001
            camera_count = 0
        if camera_count >= 4:
            log.info(
                "model-server process mode active with %d cameras — capture/control "
                "run in per-camera processes while detector inference is shared.",
                camera_count,
            )
        return ProcessWorkerHandle(
            camera_id,
            config,
            on_telemetry,
            db_path=db_path,
            detector_tier=tier,
            unified_pose=self._any_unified_pose(),
            # Model-server mode: hand the child the shared request queue + its own
            # response queue so it delegates detection instead of loading a detector.
            infer_req_q=self._infer_req_q,
            infer_resp_q=infer_resp_q,
            # R-3 crash recovery gates (both None until the flag first spawns the
            # server): fast-fail while down, fall back to a local detector once the
            # restart budget is exhausted.
            infer_down_ev=self._model_server_down,
            infer_failed_ev=self._model_server_failed_ev,
        )

    def _spawn_worker(self, camera_id: str, *, defer_inference: bool = False) -> None:
        config = self._resolve_config(camera_id)
        if config is None:
            log.warning("cannot spawn worker for %s: no config", camera_id)
            return
        worker = self._make_worker(camera_id, config)
        # Register under the lock only; bail if we lost a race or the engine
        # stopped meanwhile.  Everything heavy (worker.start) runs outside it.
        with self._lock:
            if not self._running or camera_id in self._workers:
                return
            self._workers[camera_id] = worker
            self._started_ids.discard(camera_id)
            self._spawn_t[camera_id] = time.monotonic()
            self._last_telemetry_t.pop(camera_id, None)
            worker_count = len(self._workers)
        log.info(
            "spawned worker camera_id=%s name=%s (workers=%d)",
            camera_id,
            getattr(config, "name", "?"),
            worker_count,
        )

        # Share the gallery + wire the worker→client identity push (mirrors
        # telemetry).  Done via setters so the 3-arg worker_factory contract
        # (and test fakes) stays unchanged.
        service = self._ensure_identity_service()
        if service is not None and hasattr(worker, "set_identity_service"):
            worker.set_identity_service(service)
        if hasattr(worker, "set_identity_callback") and hasattr(
            self._client,
            "push_identity",
        ):
            push = self._client.push_identity

            def _identity_cb(record: Any, _cid: str = camera_id) -> None:
                # UI surfacing (unchanged), then fan-out to sibling processes so an
                # unlabeled face harvested here becomes matchable on every camera.
                try:
                    push(record)
                finally:
                    self._relay_identity_to_siblings(_cid, record)

            worker.set_identity_callback(_identity_cb)

        # Inject the shared inference pool (heavy models loaded once for all
        # cameras) and the current global feature switches.
        pool = self._ensure_inference_pool()
        if pool is not None and hasattr(worker, "set_inference_pool"):
            worker.set_inference_pool(pool)
        if self._features and hasattr(worker, "set_features"):
            worker.set_features(dict(self._features))
        if defer_inference and hasattr(worker, "set_inference_start_paused"):
            worker.set_inference_start_paused(True)

        # If stop() ran while we were wiring this worker up, it has already been
        # pulled from _workers — skip start() so we don't resurrect a dead worker.
        with self._lock:
            if not self._running or self._workers.get(camera_id) is not worker:
                return
        shm_name = getattr(worker, "shm_name", f"cam_{camera_id[:8]}_preview")
        try:
            worker.start()
        except Exception:  # noqa: BLE001
            log.warning("worker for %s failed to start", camera_id, exc_info=True)
        finally:
            # Only now may the health scan judge it (dead after a failed start is
            # still restarted on the next scan).
            with self._lock:
                if self._workers.get(camera_id) is worker:
                    self._started_ids.add(camera_id)
        # Ask the UI to attach the live-preview provider AFTER start() — the
        # worker creates its ShmWriter synchronously in start(), so by now the
        # segment exists and the provider's (self-healing) reader can open it.
        # The provider is self-healing regardless, so attach ordering is no
        # longer load-bearing, but emitting after start() opens the preview a
        # frame sooner.
        try:
            self._client.request_provider_attach(
                camera_id,
                shm_name,
                _PREVIEW_W,
                _PREVIEW_H,
            )
        except Exception:  # noqa: BLE001
            log.debug("provider attach request failed for %s", camera_id, exc_info=True)

    def _release_worker_inference(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            if hasattr(worker, "set_inference_start_paused"):
                try:
                    worker.set_inference_start_paused(False)
                except Exception:  # noqa: BLE001
                    log.debug("worker inference release failed", exc_info=True)

    def _get(self, camera_id: str | None) -> Any | None:
        if not camera_id:
            return None
        with self._lock:
            return self._workers.get(camera_id)

    def is_camera_failed(self, camera_id: str) -> bool:
        """True iff auto-restart has permanently given up on this camera."""
        state = self._restart_state.get(camera_id)
        return bool(state is not None and state[2])

    def failed_cameras(self) -> list[str]:
        """Camera ids that auto-restart has permanently given up on."""
        return [cid for cid, st in self._restart_state.items() if st[2]]

    def model_server_failed(self) -> bool:
        """True iff the shared model-server's restart budget is exhausted.

        The UI can use this to surface "model server failed — using local
        detectors"; workers have already been told to fall back (see
        :meth:`_refresh_model_server_workers`) by the time this latches.
        """
        return bool(self._ms_restart_state[2])

    def _default_worker_factory(
        self,
        camera_id: str,
        config: CameraConfig,
        on_telemetry: Any,
    ) -> CameraWorker:
        return CameraWorker(camera_id, config, on_telemetry)

    def _any_unified_pose(self) -> bool:
        """True iff any configured camera opts into the unified pose detector.

        The pool also honours ``AUTOPTZ_UNIFIED_POSE``; this just lets the config
        flag drive it too.  Best-effort — never raises into pool construction.
        """
        try:
            for cid in self._client.cameraModel.camera_ids():
                cfg = self._resolve_config(cid)
                if cfg is not None and getattr(cfg.tracking, "unified_pose", False):
                    return True
        except Exception:  # noqa: BLE001
            log.debug("unified-pose config scan failed", exc_info=True)
        return False

    def _resolve_config(self, camera_id: str) -> CameraConfig | None:
        """Resolve a camera's full CameraConfig.

        Prefers the live model record (already loaded from the store on
        startup); falls back to the store, then to a minimal config synthesized
        from the record's source URI so a freshly-added camera still runs.
        """
        rec = self._client.cameraModel.get_record(camera_id)
        if rec is not None and rec.camera_config is not None:
            return rec.camera_config

        if self._store is not None:
            try:
                for cam in self._store.load_cameras():
                    if cam.id == camera_id:
                        return cam
            except Exception:  # noqa: BLE001
                log.debug("store lookup failed for %s", camera_id, exc_info=True)

        if rec is not None:
            return _synthesize_config(camera_id, rec.source_uri, rec.display_name)
        return None


# ── helpers ─────────────────────────────────────────────────────────────────────


def _ep_label(ep: EP) -> str:
    """Map an EP enum to a short UI label (``CoreMLExecutionProvider`` → ``CoreML``)."""
    return ep.value.replace("ExecutionProvider", "")


def _synthesize_config(camera_id: str, source_uri: str, name: str) -> CameraConfig:
    from autoptz.config.models import CameraConfig, SourceConfig

    source_type = "usb"
    if source_uri.startswith(("rtsp://", "rtsps://")):
        source_type = "rtsp"
    elif source_uri.startswith("onvif://"):
        source_type = "onvif"
    elif source_uri.startswith("ndi://"):
        source_type = "ndi"

    return CameraConfig(
        id=camera_id,
        name=name or source_uri or camera_id,
        source=SourceConfig(type=source_type, address=source_uri),  # type: ignore[arg-type]
    )
