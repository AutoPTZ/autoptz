"""Process-worker infrastructure for the model-server architecture.

The standalone ``AUTOPTZ_PROCESS_PER_CAMERA`` experiment is retired: running one
full model stack per camera duplicated RAM and did not solve the 2.2 reliability
gate.  This module remains because ``AUTOPTZ_MODEL_SERVER=1`` still uses one
camera child process per source while delegating detection to a single shared
model-server process.

How the boundary is crossed (the scaffolding the engine was designed around):

- **Frames** already travel through OS shared memory (:mod:`autoptz.engine.runtime.shm`),
  so a child writes the preview ring and the GUI's reader attaches by name — no
  change needed.
- **Commands** (parent→child) and **telemetry / identity events** (child→parent)
  cross via :class:`multiprocessing.Queue`.  Queues pickle their payloads, and the
  payloads here — ``CameraConfig``, ``TelemetryMsg``, ``IdentityRecord`` — are all
  picklable pydantic models, so no hand-rolled framing is needed.
- **Models** are not loaded per child in the supported process path.  The camera
  child receives model-server IPC queues and uses a shared detector server; if
  those queues are missing, the supervisor falls back to the built-in threaded
  worker.

**Identity:** labeled identities converge through the shared SQLite DB (each child
opens its own connection).  *Unlabeled* auto-harvested faces are propagated live
via a parent-side relay: a "Person N" harvested in one child is forwarded over its
``identity_q`` to the parent, which re-broadcasts it to every other child as an
``ingest_identity`` command so the same face becomes matchable on every camera.
Residual gap: a record harvested while a sibling is still spawning is dropped (it
re-harvests on that sibling's next clean frame).
Template-accrual gap: the relay fires on initial harvest and enroll
(``_push_identity``) but NOT on ``add_embedding`` — additional templates accrued
for an already-harvested Person N are not forwarded to siblings.  Siblings
therefore hold only the initial template until they re-harvest that face
independently.  This is a completeness gap, not a correctness bug: labeled
identities converge via the shared SQLite DB, and unlabeled ones still match on
the initial template.

**Status — gated architecture candidate.** The IPC + lifecycle plumbing here is
hardened and unit-tested with a synthetic source: child liveness drives the
supervisor's auto-restart, ``stop()`` escalates join → terminate → log cleanly,
child setup/crash logs surface to the operator, and unlabeled identities relay
across children.  It remains behind ``AUTOPTZ_MODEL_SERVER`` until Mark 6/8-camera
NDI gates prove capture, inference cadence, shutdown, CPU/RAM, and PTZ behavior.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from autoptz.config.models import CameraConfig

log = logging.getLogger(__name__)

#: Sentinel command name that tells the child drain loop to stop the worker.
_STOP = "__stop__"


@dataclass
class WorkerSpec:
    """Picklable construction args for a child camera process (spawn-safe).

    Everything here must survive ``pickle`` (macOS uses the *spawn* start method),
    so it is only primitives + the frozen ``CameraConfig`` pydantic model.  The
    child rebuilds the heavy, non-picklable bits (inference pool, identity gallery,
    frame source, shm writer) itself from these values.
    """

    camera_id: str
    config: CameraConfig
    db_path: str
    detector_tier: str = "auto"
    unified_pose: bool = False
    features: dict[str, bool] = field(default_factory=dict)
    defer_inference: bool = False
    #: Test hook — drive a built-in synthetic frame source and skip model loading,
    #: so a spawned child needs neither a real camera nor ORT/insightface.
    synthetic: bool = False


class _SyntheticSource:
    """Minimal :class:`FrameSource` emitting solid-colour frames (test/headless).

    Implements only what :class:`CameraWorker` uses — ``open`` / ``read`` /
    ``close`` — so a child process can be exercised end-to-end without a camera.
    ``read`` is **paced** like a real source (real USB/NDI adapters self-pace to
    their fps); an unpaced source would spin the capture loop at thousands of fps,
    cycling the shm triple-buffer so fast a reader only ever sees torn frames.
    """

    def __init__(self, h: int = 720, w: int = 1280, value: int = 123, fps: float = 30.0) -> None:
        import numpy as np

        self._frame = np.full((h, w, 3), value, dtype=np.uint8)
        self._period = 1.0 / max(1.0, fps)

    def open(self) -> bool:
        return True

    def read(self):
        import time

        time.sleep(self._period)
        return self._frame

    def close(self) -> None:
        return None


def _safe_put(q: Any, item: Any) -> None:
    """Put on a queue, never raising into the worker (queue may be closing)."""
    try:
        q.put_nowait(item)
    except Exception:  # noqa: BLE001 — full/closed queue must not break capture
        pass


def _apply_child_thread_caps() -> None:
    """Re-apply the supervisor's per-camera thread budget inside this child process.

    A spawned child inherits the published ``AUTOPTZ_*`` / ``OMP_*`` env (so a
    library imported here reads the cap at import), but ``cv2.setNumThreads`` and
    ``torch.set_num_threads`` are *runtime* calls no env performs.  Without them
    each camera process runs OpenCV/torch at cores-wide, and several of them
    oversubscribe the CPU — the "each new process eats a lot of CPU" headroom.
    Best-effort: a thread-cap hint must never break the child.
    """
    from autoptz.engine.runtime.flags import apply_opencv_thread_cap, apply_thread_caps

    apply_opencv_thread_cap()
    raw = os.environ.get("AUTOPTZ_ORT_INTRA_THREADS", "").strip()
    if not raw:
        return
    try:
        apply_thread_caps(max(1, int(raw)))
    except ValueError:
        pass


def _parent_is_gone(original_ppid: int) -> bool:
    """True once this process's parent has died.

    On Unix the child is reparented (to launchd/init) when the parent dies, so
    ``getppid()`` no longer matches the pid recorded at start — the cheap primary check.
    Windows does NOT reparent, so ``getppid()`` stays put there; fall back to a process-
    liveness probe so the watchdog still fires cross-platform.
    """
    if os.getppid() != original_ppid:
        return True
    try:
        import psutil  # noqa: PLC0415

        return not psutil.pid_exists(original_ppid)
    except Exception:  # noqa: BLE001 — psutil missing/unsupported → trust getppid only
        return False


def _install_parent_death_watchdog(
    poll_s: float = 1.0, stop_event: threading.Event | None = None
) -> threading.Thread:
    """Force-exit this child when its parent (the app/supervisor process) dies.

    daemon=True children are only reaped on a CLEAN parent exit (multiprocessing's
    atexit). A parent killed by signal (SIGTERM/SIGKILL) or a crash would otherwise
    orphan the model-server / per-camera workers, leaking RAM + the accelerator. This
    watchdog polls the parent pid and ``os._exit``-s the moment it goes away, so a child
    never outlives the app regardless of how it died.
    """
    original_ppid = os.getppid()

    stop = stop_event or threading.Event()

    def _watch() -> None:
        while not stop.wait(poll_s):
            try:
                if _parent_is_gone(original_ppid):
                    os._exit(0)
            except Exception:  # noqa: BLE001 — never let the watchdog raise
                os._exit(0)

    thread = threading.Thread(target=_watch, name="parent-death-watchdog", daemon=True)
    thread.start()
    return thread


def _configure_child_logging() -> None:
    """Make a child's WARNING+ logs visible to the operator (best-effort).

    A spawned child does not inherit the parent's handlers, so its setup/crash
    warnings would otherwise go nowhere.  Install a single stderr handler at
    WARNING (the child's *telemetry*, not its logs, is the primary channel — but
    a crash must still be visible somewhere) and leave the level at WARNING so the
    child stays quiet on the hot path.
    """
    import sys

    from autoptz.logsetup import suppress_noisy_dependency_warnings

    # Children run face alignment on the hot path; without this every child
    # floods stderr with insightface's skimage FutureWarning.
    suppress_noisy_dependency_warnings()
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)


def run_camera_process(
    spec: WorkerSpec,
    cmd_q: Any,
    telemetry_q: Any,
    identity_q: Any,
    infer_req_q: Any = None,
    infer_resp_q: Any = None,
    infer_down_ev: Any = None,
    infer_failed_ev: Any = None,
) -> None:
    """Child-process entrypoint: build + run a CameraWorker, driven by ``cmd_q``.

    Top-level function so the *spawn* start method can import + pickle it.  Never
    re-raises — a child that fails to build should exit cleanly so the supervisor
    can surface/respawn it, not hang.
    """
    # A child does not inherit the parent's handlers; install our own so setup /
    # crash WARNINGs are visible, kept at WARNING so the hot path stays quiet.
    try:
        _configure_child_logging()
    except Exception:  # noqa: BLE001
        pass

    # Never outlive the app: if the parent is killed by signal/crash (so its clean
    # teardown never runs), exit instead of orphaning this worker.
    _install_parent_death_watchdog()

    # Re-apply the full per-camera thread budget in this child.  It inherited the
    # supervisor's env, but the OpenCV and torch caps are *runtime* calls no env
    # performs — so each camera process must do them itself or it imports cv2/torch
    # at cores-wide and several of them oversubscribe the machine.
    _apply_child_thread_caps()

    worker = None
    try:
        from autoptz.engine.camera_worker import CameraWorker

        def _emit_telemetry(msg: Any) -> None:
            _safe_put(telemetry_q, msg)

        def _emit_identity(rec: Any) -> None:
            _safe_put(identity_q, rec)

        source = _SyntheticSource() if spec.synthetic else None
        worker = CameraWorker(
            spec.camera_id,
            spec.config,
            _emit_telemetry,
            frame_source=source,
            on_identity=_emit_identity,
        )

        # Model-server mode: this child does NOT load the detector — it delegates
        # detection to the ONE shared model-server process via the IPC client, so
        # there's a single model set across all cameras (no per-process RAM cliff).
        # The tracker is still built locally per camera (it holds per-camera state).
        _infer_writer = None
        if infer_req_q is not None and infer_resp_q is not None:
            from autoptz.engine.pipeline.inference_server import (
                SERVER_FRAME_H,
                SERVER_FRAME_W,
                InferenceClient,
                RemotePool,
                shm_name_for,
            )
            from autoptz.engine.runtime.shm import ShmWriter

            _infer_writer = ShmWriter(shm_name_for(spec.camera_id), SERVER_FRAME_H, SERVER_FRAME_W)
            client = InferenceClient(
                spec.camera_id, infer_req_q, infer_resp_q, _infer_writer, server_down=infer_down_ev
            )

            # Local-fallback factory (R-3): only used if the supervisor ever sets
            # infer_failed_ev (model-server restart budget exhausted). Built lazily
            # and cached by RemotePool so a healthy model-server never pays for it.
            def _build_local_detector(_spec: WorkerSpec = spec) -> Any:
                from autoptz.engine.pipeline.pool import build_inference_pool

                pool = build_inference_pool(
                    detector_tier=_spec.detector_tier,
                    unified_pose=_spec.unified_pose,
                    allow_model_download=False,
                )
                return pool.detector() if pool is not None else None

            worker.set_inference_pool(
                RemotePool(client, failed=infer_failed_ev, build_local_fn=_build_local_detector)
            )
            worker._infer_shm_writer = _infer_writer  # keep the shm alive for the worker's life
            # Only DETECTION is delegated to the server — this child still owns its
            # face matching, so it needs the DB-backed gallery like any other worker.
            # Without it the face stack falls back to an empty in-memory gallery:
            # enrolled names never load ("Person N" forever) and the sibling
            # ingest_identity relay no-ops (it targets the injected service).
            _wire_identity(worker, spec)
        elif not spec.synthetic:
            _wire_models_and_identity(worker, spec)

        if spec.features:
            worker.set_features(dict(spec.features))
        if spec.defer_inference and hasattr(worker, "set_inference_start_paused"):
            worker.set_inference_start_paused(True)

        worker.start()
        _drain_commands(worker, cmd_q)
    except Exception:  # noqa: BLE001 — a child must fail visibly, never hang
        log.warning("camera process %s crashed during setup/run", spec.camera_id, exc_info=True)
    finally:
        if worker is not None:
            try:
                worker.stop()
            except Exception:  # noqa: BLE001
                log.debug("camera process %s stop failed", spec.camera_id, exc_info=True)
        if _infer_writer is not None:
            # Explicitly close+unlink the detection shm slot — relying on GC misses the
            # SIGTERM/terminate() teardown path and would leak the segment in /dev/shm.
            try:
                _infer_writer.close()
            except Exception:  # noqa: BLE001
                log.debug("camera process %s infer-shm close failed", spec.camera_id, exc_info=True)


def _wire_models_and_identity(worker: Any, spec: WorkerSpec) -> None:
    """Build this child's OWN inference pool + identity gallery and inject them.

    Mirrors what the supervisor does per-worker in threaded mode, but the objects
    are constructed here (they can't cross the process boundary).  Best-effort:
    a missing pool/gallery degrades to live-preview/no-identity, exactly like the
    threaded path's ``None`` fallbacks.
    """
    try:
        from autoptz.engine.pipeline.pool import build_inference_pool

        pool = build_inference_pool(
            detector_tier=spec.detector_tier,
            unified_pose=spec.unified_pose,
            allow_model_download=False,
        )
        if pool is not None and hasattr(worker, "set_inference_pool"):
            worker.set_inference_pool(pool)
    except Exception:  # noqa: BLE001 — pool is an optimisation, never load-bearing
        log.warning("camera process %s: inference pool init failed", spec.camera_id, exc_info=True)

    _wire_identity(worker, spec)


def _wire_identity(worker: Any, spec: WorkerSpec) -> None:
    """Build this child's DB-backed identity gallery and inject it (both modes)."""
    try:
        from pathlib import Path

        from autoptz.config.store import ConfigStore
        from autoptz.engine.identity.service import IdentityService

        # ``spec.db_path`` crosses the process boundary as a plain str (pickle); the
        # ConfigStore wants a Path, so passing the str crashed identity init in the
        # child with ``'str' object has no attribute 'parent'`` — leaving the camera
        # process with NO identity gallery (faces/reid silently dead).
        store = ConfigStore(Path(spec.db_path)) if spec.db_path else ConfigStore()
        service = IdentityService(store)
        if hasattr(worker, "set_identity_service"):
            worker.set_identity_service(service)
    except Exception:  # noqa: BLE001 — identity stack must never break the child
        log.warning("camera process %s: identity init failed", spec.camera_id, exc_info=True)


def _drain_commands(worker: Any, cmd_q: Any) -> None:
    """Apply ``(method, args, kwargs)`` commands to *worker* until the stop sentinel.

    The supervisor-side handle proxies every method call the threaded supervisor
    makes (enable_tracking, set_target, ptz_nudge, set_features, update_config, …)
    as a command tuple; here we just re-dispatch it to the real worker, so the
    worker code is identical to the threaded path.
    """
    # A child has no Qt event loop. Core Media IO delivers changes to the
    # device list on its main run loop, even if the sender is a worker thread.
    cf = None
    while True:
        ptz = getattr(getattr(worker, "config", None), "ptz", None)
        native = sys.platform == "darwin" and getattr(ptz, "native_camera_out", False)
        if native:
            if cf is None:
                import CoreFoundation as cf
            cf.CFRunLoopRunInMode(cf.kCFRunLoopDefaultMode, 0.0, False)
        try:
            name, args, kwargs = cmd_q.get(timeout=0.05) if native else cmd_q.get()
        except queue.Empty:
            continue
        except Exception:  # noqa: BLE001 — queue closed → shut down
            return
        if name == _STOP:
            return
        method = getattr(worker, name, None)
        if not callable(method):
            log.debug("camera process: unknown command %r", name)
            continue
        try:
            method(*args, **kwargs)
        except Exception:  # noqa: BLE001 — a bad command must not kill the process
            log.warning("camera process command %s failed", name, exc_info=True)


class ProcessWorkerHandle:
    """Supervisor-side stand-in for a :class:`CameraWorker` running in a child process.

    Exposes the **same method surface** the supervisor calls on an in-process
    worker, but each call is serialized onto the child's command queue instead of
    executed inline — so ``Supervisor`` needs only a different factory, not new
    routing.  Telemetry + identity events flow back over queues and are forwarded
    to the same callbacks the threaded path uses, via a small daemon drain thread.
    """

    # Marks a worker as living in its own process so the supervisor's identity
    # relay targets ONLY these (cross-process siblings) and stays a true no-op for
    # the threaded default path, where every worker already shares one gallery.
    _is_process_worker = True

    def __init__(
        self,
        camera_id: str,
        config: CameraConfig,
        on_telemetry: Any,
        *,
        db_path: str,
        detector_tier: str = "auto",
        unified_pose: bool = False,
        infer_req_q: Any = None,
        infer_resp_q: Any = None,
        infer_down_ev: Any = None,
        infer_failed_ev: Any = None,
    ) -> None:
        self.camera_id = camera_id
        self.config = config
        # Model-server IPC handles (model-server mode): the shared request queue and
        # this camera's response queue. None → the child builds its own detector.
        self._infer_req_q = infer_req_q
        self._infer_resp_q = infer_resp_q
        # R-3 crash recovery: shared gates set by the supervisor. ``infer_down_ev``
        # makes the child's InferenceClient fast-fail while the server is being
        # respawned; ``infer_failed_ev`` tells RemotePool to fall back to a local
        # detector once the restart budget is exhausted. Both None → no recovery
        # wiring (matches today's behavior).
        self._infer_down_ev = infer_down_ev
        self._infer_failed_ev = infer_failed_ev
        self.shm_name = f"cam_{camera_id[:8]}_preview"  # must match CameraWorker's
        self._on_telemetry = on_telemetry
        self._on_identity: Any | None = None
        self._db_path = db_path
        self._detector_tier = detector_tier
        self._unified_pose = unified_pose

        # Buffered pre-start config (applied via WorkerSpec so the child sees it
        # BEFORE it builds inference stacks); post-start changes go via commands.
        self._features: dict[str, bool] = {}
        self._defer_inference = False
        self._started = False

        self._proc: Any | None = None
        self._cmd_q: Any | None = None
        self._telemetry_q: Any | None = None
        self._identity_q: Any | None = None
        self._drain_thread: threading.Thread | None = None
        self._drain_stop = threading.Event()

    # ── supervisor-facing injection setters (pre-start config) ──────────────────
    # The shared in-process pool/service can't cross to a child — it builds its
    # own — so these are no-ops; the data they'd carry is reconstructed there.

    def set_inference_pool(self, _pool: Any) -> None:
        return None

    def set_identity_service(self, _service: Any) -> None:
        return None

    def set_identity_callback(self, callback: Any) -> None:
        self._on_identity = callback

    def set_features(self, features: dict[str, bool] | None) -> None:
        feats = dict(features or {})
        if not self._started:
            self._features = feats
        else:
            self._send("set_features", (feats,))

    def set_inference_start_paused(self, paused: bool) -> None:
        if not self._started:
            self._defer_inference = bool(paused)
        else:
            self._send("set_inference_start_paused", (bool(paused),))

    # ── lifecycle ───────────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._started:
            return
        spec = WorkerSpec(
            camera_id=self.camera_id,
            config=self.config,
            db_path=self._db_path,
            detector_tier=self._detector_tier,
            unified_pose=self._unified_pose,
            features=dict(self._features),
            defer_inference=self._defer_inference,
        )
        ctx = mp.get_context("spawn")
        self._cmd_q = ctx.Queue()
        self._telemetry_q = ctx.Queue()
        self._identity_q = ctx.Queue()
        self._proc = ctx.Process(
            target=run_camera_process,
            args=(
                spec,
                self._cmd_q,
                self._telemetry_q,
                self._identity_q,
                self._infer_req_q,
                self._infer_resp_q,
                self._infer_down_ev,
                self._infer_failed_ev,
            ),
            name=f"camproc-{self.camera_id[:8]}",
            daemon=True,
        )
        # Ensure the child's stderr is line-unbuffered so a crash log isn't lost
        # in the pipe buffer when it exits abnormally (opt-in mode only). Spawn
        # inherits the env at fork time.
        os.environ.setdefault("PYTHONUNBUFFERED", "1")
        self._proc.start()
        self._started = True
        self._drain_stop.clear()
        self._drain_thread = threading.Thread(
            target=self._drain_events,
            name=f"camproc-drain-{self.camera_id[:8]}",
            daemon=True,
        )
        self._drain_thread.start()

    def is_alive(self) -> bool:
        return bool(self._proc is not None and self._proc.is_alive())

    @property
    def is_running(self) -> bool:
        return self.is_alive()

    def stop(self, timeout: float = 5.0) -> None:
        self._drain_stop.set()
        if self._cmd_q is not None:
            try:
                self._cmd_q.put((_STOP, (), {}))
            except Exception:  # noqa: BLE001
                pass
        proc = self._proc
        if proc is not None:
            try:
                # 1) Bounded graceful join: the child should exit on the _STOP sentinel.
                proc.join(timeout=timeout)
                # 2) Escalate to terminate() if it's still alive past the deadline.
                if proc.is_alive():
                    log.debug(
                        "camera process %s did not stop on sentinel — terminating",
                        self.camera_id,
                    )
                    proc.terminate()
                    proc.join(timeout=2.0)
                # 3) Truly unclean: survived terminate(). Surface it.
                if proc.is_alive():
                    log.warning("camera process %s did not exit after terminate()", self.camera_id)
            except Exception:  # noqa: BLE001
                log.debug("camera process %s join/terminate failed", self.camera_id, exc_info=True)
        # Join the event-drain thread so it doesn't outlive the handle (best-effort).
        drain = self._drain_thread
        if drain is not None and drain is not threading.current_thread():
            try:
                drain.join(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
        # Release the queues now that nothing reads/writes them: each mp.Queue owns
        # a background feeder thread + OS pipe FDs, so dropping the refs without
        # close() leaks both until GC — which accumulates on a flapping camera that
        # respawns a fresh handle each restart.  cancel_join_thread() first so close
        # never blocks on an undelivered _STOP put when the child is already gone.
        for q in (self._cmd_q, self._telemetry_q, self._identity_q):
            if q is None:
                continue
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:  # noqa: BLE001
                pass
        self._cmd_q = None
        self._telemetry_q = None
        self._identity_q = None
        self._drain_thread = None
        self._proc = None
        self._started = False

    # ── command proxying (every method the supervisor calls on a worker) ────────

    def _send(self, name: str, args: tuple = (), kwargs: dict | None = None) -> None:
        q = self._cmd_q
        if q is None:
            return
        try:
            q.put((name, tuple(args), dict(kwargs or {})))
        except Exception:  # noqa: BLE001 — child gone / queue closed
            log.debug("camera process %s: command %s dropped", self.camera_id, name)

    def enable_tracking(self, enabled: bool) -> None:
        self._send("enable_tracking", (bool(enabled),))

    def set_target(self, track_id: Any) -> None:
        self._send("set_target", (track_id,))

    def set_target_identity(self, identity_id: Any) -> None:
        self._send("set_target_identity", (identity_id,))

    def ingest_identity(self, record: Any) -> None:
        """Relay an identity harvested in another process into this child's gallery."""
        self._send("ingest_identity", (record,))

    def delete_identity(self, identity_id: str) -> None:
        """Drop an identity deleted in the UI from this child's gallery."""
        self._send("delete_identity", (identity_id,))

    def enroll_track(self, *args: Any) -> None:
        self._send("enroll_track", args)

    def ptz_nudge(self, pan: float, tilt: float, zoom: float) -> None:
        self._send("ptz_nudge", (float(pan), float(tilt), float(zoom)))

    def ptz_home(self) -> None:
        self._send("ptz_home")

    def ptz_menu(self) -> None:
        self._send("ptz_menu")

    def set_target_fps(self, fps: float) -> None:
        self._send("set_target_fps", (float(fps),))

    def save_ptz_preset(self, slot: int) -> None:
        self._send("save_ptz_preset", (int(slot),))

    def recall_ptz_preset(self, slot: int) -> None:
        self._send("recall_ptz_preset", (int(slot),))

    def update_config(self, config: CameraConfig) -> None:
        self.config = config
        self._send("update_config", (config,))

    def refresh_detector_from_pool(self) -> None:
        self._send("refresh_detector_from_pool")

    def reload_inference_models(self, *, include_face: bool = False) -> None:
        # include_face must reach the child verbatim: the child rebuilds its OWN
        # local face stack (_wire_identity / _build_face_stack) — it is not the
        # shared pool's face session, so Supervisor's generic
        # `reload(include_face=include_face)` call needs this kwarg accepted here,
        # not silently swallowed by the caller's `except TypeError` fallback.
        self._send("reload_inference_models", (), {"include_face": bool(include_face)})

    def release_inference_models(self, *, wait: float = 0.0, include_face: bool = False) -> None:
        # Best-effort across the process boundary (the on-disk model-cache mutation
        # retry in models.py covers any residual lock); the wait is not honoured.
        # include_face IS honoured — it must reach the child's own
        # release_inference_models so a face-pack op drops ITS OWN FaceRecognizer
        # session (see reload_inference_models above for why).
        self._send(
            "release_inference_models", (), {"wait": 0.0, "include_face": bool(include_face)}
        )

    # ── child → parent event pump ───────────────────────────────────────────────

    def _drain_events(self) -> None:
        """Forward telemetry + identity events from the child to the parent callbacks."""
        import queue as _queue

        while not self._drain_stop.is_set():
            got = False
            tq = self._telemetry_q
            if tq is not None:
                try:
                    msg = tq.get(timeout=0.1)
                    got = True
                    if self._on_telemetry is not None:
                        try:
                            self._on_telemetry(msg)
                        except Exception:  # noqa: BLE001
                            log.debug("telemetry forward failed", exc_info=True)
                except _queue.Empty:
                    pass
                except Exception:  # noqa: BLE001 — queue closed on stop
                    return
            iq = self._identity_q
            if iq is not None:
                try:
                    rec = iq.get_nowait()
                    got = True
                    if self._on_identity is not None:
                        try:
                            self._on_identity(rec)
                        except Exception:  # noqa: BLE001
                            log.debug("identity forward failed", exc_info=True)
                except _queue.Empty:
                    pass
                except Exception:  # noqa: BLE001
                    pass
            if not got:
                continue


def model_server_workers_enabled() -> bool:
    """Whether camera workers run as model-server child processes.

    True only when the shared detection server (``AUTOPTZ_MODEL_SERVER``) is on;
    each camera process then delegates detection to that one server instead of
    loading its own model set.  The default threaded path returns False.
    """
    from autoptz.engine.runtime.flags import env_model_server

    return env_model_server()
