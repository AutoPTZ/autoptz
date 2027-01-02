"""Tests for the model-server process-worker infrastructure.

Covers the IPC/lifecycle plumbing that CAN be validated without a real camera or
models: WorkerSpec pickle-safety, the supervisor-side handle proxying method calls
to the command queue, and one end-to-end spawn of a child process driving a
synthetic frame source (frames must reach shared memory and telemetry must flow
back), then a clean stop.
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import uuid

from autoptz.config.models import CameraConfig, SourceConfig
from autoptz.engine.process_worker import (
    _STOP,
    ProcessWorkerHandle,
    WorkerSpec,
    model_server_workers_enabled,
)


def _config(camera_id: str) -> CameraConfig:
    return CameraConfig(
        id=camera_id,
        name="ProcCam",
        source=SourceConfig(type="usb", address="usb://0"),
    )


def _cleanup_shm(name: str) -> None:
    from multiprocessing.shared_memory import SharedMemory

    for n in (name, f"{name}__idx"):
        try:
            s = SharedMemory(name=n, create=False)
            s.close()
            s.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


class TestWorkerSpec:
    def test_spec_is_picklable(self) -> None:
        # spawn (macOS default) pickles the spec to the child — it must round-trip.
        cid = "proc-" + uuid.uuid4().hex[:8]
        spec = WorkerSpec(
            camera_id=cid,
            config=_config(cid),
            db_path="/tmp/x.db",
            detector_tier="fast",
            features={"detection": False},
        )
        restored = pickle.loads(pickle.dumps(spec))
        assert restored.camera_id == cid
        assert restored.config.source.address == "usb://0"
        assert restored.features == {"detection": False}
        assert restored.detector_tier == "fast"


class TestEnabledFlag:
    def test_disabled_by_default(self, monkeypatch) -> None:
        monkeypatch.delenv("AUTOPTZ_PROCESS_PER_CAMERA", raising=False)
        monkeypatch.delenv("AUTOPTZ_MODEL_SERVER", raising=False)
        assert model_server_workers_enabled() is False

    def test_standalone_process_flag_is_retired(self, monkeypatch) -> None:
        for val in ("1", "true", "on", "YES"):
            monkeypatch.setenv("AUTOPTZ_PROCESS_PER_CAMERA", val)
            monkeypatch.delenv("AUTOPTZ_MODEL_SERVER", raising=False)
            assert model_server_workers_enabled() is False

    def test_model_server_enables_process_workers(self, monkeypatch) -> None:
        for val in ("1", "true", "on", "YES"):
            monkeypatch.delenv("AUTOPTZ_PROCESS_PER_CAMERA", raising=False)
            monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", val)
            assert model_server_workers_enabled() is True

    def test_no_process_per_camera_alias_left(self) -> None:
        """The retired process-per-camera naming is fully gone from the codebase."""
        import autoptz.engine.process_worker as pw
        import autoptz.engine.runtime.flags as flags

        assert not hasattr(flags, "env_process_per_camera")
        assert not hasattr(pw, "process_per_camera_enabled")


class TestRelayIdentityLockFree:
    """_relay_identity_to_siblings must be a lock-free no-op in threaded (default) mode."""

    def _make_supervisor(self, qapp):  # noqa: ANN001
        from autoptz.engine.supervisor import Supervisor
        from autoptz.ui.engine_client import EngineClient

        client = EngineClient()
        sup = Supervisor(client, store=None)
        sup._ensure_identity_service = lambda: None  # type: ignore[method-assign]
        sup._ensure_inference_pool = lambda: None  # type: ignore[method-assign]
        return sup

    def test_relay_is_noop_when_disabled(self, qapp, monkeypatch) -> None:
        """With process workers disabled the relay returns immediately without
        touching any worker, confirming the lock-free early-return path."""
        from unittest.mock import MagicMock, patch

        monkeypatch.delenv("AUTOPTZ_PROCESS_PER_CAMERA", raising=False)
        monkeypatch.delenv("AUTOPTZ_MODEL_SERVER", raising=False)
        sup = self._make_supervisor(qapp)

        # Add a fake process worker so we can confirm it is never called.
        fake_worker = MagicMock()
        fake_worker._is_process_worker = True
        sup._workers["cam-other"] = fake_worker

        sentinel = object()
        # Patch at the source module so the local import inside the method picks up the mock.
        with patch(
            "autoptz.engine.process_worker.model_server_workers_enabled",
            return_value=False,
        ) as mock_gate:
            sup._relay_identity_to_siblings("cam-source", sentinel)
            mock_gate.assert_called_once()

        # The fake worker must never have been touched.
        fake_worker.ingest_identity.assert_not_called()

    def test_relay_skips_threaded_workers(self, qapp, monkeypatch) -> None:
        """Even if model-server process mode is enabled, threaded CameraWorkers are skipped
        (they have no ``_is_process_worker`` flag) — relay is a structural no-op for them."""
        monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", "1")
        sup = self._make_supervisor(qapp)

        # Install a fake threaded worker (no _is_process_worker attr).
        class _FakeThreadedWorker:
            ingest_calls: list = []

            def ingest_identity(self, record):  # noqa: ANN001
                self.ingest_calls.append(record)

        fake = _FakeThreadedWorker()
        sup._workers["cam-other"] = fake

        sentinel = object()
        sup._relay_identity_to_siblings("cam-source", sentinel)
        # Threaded worker must NOT have received the relay.
        assert fake.ingest_calls == [], (
            "relay incorrectly forwarded identity to a threaded CameraWorker"
        )


class TestChildIdentityWiring:
    """``spec.db_path`` crosses the process boundary as a str; identity init must
    rebuild a ``ConfigStore`` from a Path, not the raw str (which crashed the child's
    identity gallery with ``'str' object has no attribute 'parent'`` → faces/reid
    silently dead in spawned camera processes)."""

    def test_builds_configstore_with_path_not_str(self, monkeypatch) -> None:
        from pathlib import Path

        import autoptz.config.store as store_mod
        import autoptz.engine.identity.service as svc_mod
        import autoptz.engine.pipeline.pool as pool_mod
        from autoptz.engine import process_worker as pw

        captured: dict[str, object] = {}

        class _FakeStore:
            def __init__(self, db_path=None, **_kw) -> None:  # noqa: ANN001
                captured["db_path"] = db_path

        monkeypatch.setattr(store_mod, "ConfigStore", _FakeStore)
        monkeypatch.setattr(svc_mod, "IdentityService", lambda _store: object())
        monkeypatch.setattr(pool_mod, "build_inference_pool", lambda **_k: None)

        class _FakeWorker:
            def set_inference_pool(self, _p) -> None:  # noqa: ANN001
                pass

            def set_identity_service(self, _s) -> None:  # noqa: ANN001
                captured["wired"] = True

        spec = WorkerSpec(camera_id="cam", config=_config("cam"), db_path="/tmp/ident.db")
        pw._wire_models_and_identity(_FakeWorker(), spec)

        assert isinstance(captured.get("db_path"), Path)
        assert captured["db_path"] == Path("/tmp/ident.db")
        assert captured.get("wired") is True


class TestChildThreadCaps:
    """A spawned camera child must re-apply the per-camera thread budget itself.

    It inherits the supervisor's env, but ``torch.set_num_threads`` / OpenCV caps
    are *runtime* calls no env performs — without them each camera process imports
    torch/cv2 at cores-wide and several oversubscribe the machine (the "each new
    process eats a lot of CPU" headroom)."""

    def test_applies_inherited_budget_to_torch_and_opencv(self, monkeypatch) -> None:
        from autoptz.engine import process_worker as pw
        from autoptz.engine.runtime import flags

        seen: dict[str, object] = {}
        monkeypatch.setattr(
            flags, "apply_opencv_thread_cap", lambda *a, **k: seen.setdefault("cv2", True)
        )
        monkeypatch.setattr(flags, "apply_thread_caps", lambda n: seen.__setitem__("torch", n))
        monkeypatch.setenv("AUTOPTZ_ORT_INTRA_THREADS", "3")

        pw._apply_child_thread_caps()

        assert seen.get("cv2") is True
        assert seen.get("torch") == 3

    def test_skips_torch_cap_when_no_budget_published(self, monkeypatch) -> None:
        from autoptz.engine import process_worker as pw
        from autoptz.engine.runtime import flags

        seen: dict[str, object] = {}
        monkeypatch.setattr(
            flags, "apply_opencv_thread_cap", lambda *a, **k: seen.setdefault("cv2", True)
        )
        monkeypatch.setattr(flags, "apply_thread_caps", lambda n: seen.__setitem__("torch", n))
        monkeypatch.delenv("AUTOPTZ_ORT_INTRA_THREADS", raising=False)

        pw._apply_child_thread_caps()

        # OpenCV cap (reads its own env) still runs; the torch budget cap is skipped.
        assert seen.get("cv2") is True
        assert "torch" not in seen


class TestHandleProxy:
    """The handle must serialize each supervisor method call onto the command queue
    (post-start), and buffer pre-start feature/defer config into the spec."""

    def _handle(self) -> ProcessWorkerHandle:
        cid = "proc-" + uuid.uuid4().hex[:8]
        return ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")

    def test_pre_start_set_features_buffers_not_sends(self) -> None:
        h = self._handle()
        h.set_features({"detection": False, "pose": False})
        # Buffered (no queue yet), applied via the spec at start().
        assert h._features == {"detection": False, "pose": False}
        assert h._cmd_q is None

    def test_post_start_methods_enqueue_commands(self) -> None:
        h = self._handle()

        class _FakeQ:
            def __init__(self) -> None:
                self.items: list = []

            def put(self, item) -> None:
                self.items.append(item)

        q = _FakeQ()
        h._cmd_q = q
        h._started = True

        h.ptz_nudge(0.5, -0.2, 0.1)
        h.enable_tracking(True)
        h.set_features({"pose": False})
        h.set_target("track-7")

        assert ("ptz_nudge", (0.5, -0.2, 0.1), {}) in q.items
        assert ("enable_tracking", (True,), {}) in q.items
        assert ("set_features", ({"pose": False},), {}) in q.items
        assert ("set_target", ("track-7",), {}) in q.items

    def test_release_and_reload_forward_include_face(self) -> None:
        """Supervisor.release_model_sessions/rebuild_model_sessions call
        worker.release_inference_models(wait=1.0, include_face=...) and
        worker.reload_inference_models(include_face=...) — a model-server camera
        child's handle must accept + relay ``include_face`` too, or a face-pack
        download/remove never reaches the child's own face stack (it silently
        falls back to the TypeError branch that omits include_face entirely)."""
        h = self._handle()

        class _FakeQ:
            def __init__(self) -> None:
                self.items: list = []

            def put(self, item) -> None:
                self.items.append(item)

        q = _FakeQ()
        h._cmd_q = q
        h._started = True

        h.release_inference_models(wait=1.0, include_face=True)
        h.reload_inference_models(include_face=True)

        # wait is deliberately NOT honoured across the process boundary (matches
        # the existing "wait=0.0" behavior) — only include_face is new here.
        assert ("release_inference_models", (), {"wait": 0.0, "include_face": True}) in q.items
        assert ("reload_inference_models", (), {"include_face": True}) in q.items

    def test_release_and_reload_default_include_face_false(self) -> None:
        """A plain detector/pose cache op (the default) must not force
        include_face=True onto the child — an unrelated op must never disturb
        the face session."""
        h = self._handle()

        class _FakeQ:
            def __init__(self) -> None:
                self.items: list = []

            def put(self, item) -> None:
                self.items.append(item)

        q = _FakeQ()
        h._cmd_q = q
        h._started = True

        h.release_inference_models()
        h.reload_inference_models()

        assert ("release_inference_models", (), {"wait": 0.0, "include_face": False}) in q.items
        assert ("reload_inference_models", (), {"include_face": False}) in q.items

    def test_injection_setters_are_noops(self) -> None:
        # The shared pool/service can't cross to a child; these must not raise.
        h = self._handle()
        h.set_inference_pool(object())
        h.set_identity_service(object())
        h.set_identity_callback(lambda _r: None)
        assert h._on_identity is not None

    def test_shm_name_matches_camera_worker_format(self) -> None:
        cid = "abcd1234ef"
        h = ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")
        assert h.shm_name == f"cam_{cid[:8]}_preview"


class TestHandleIsAlive:
    """is_alive() must mirror the child process's liveness for the health scan."""

    def _handle(self) -> ProcessWorkerHandle:
        cid = "proc-" + uuid.uuid4().hex[:8]
        return ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")

    def test_false_before_start(self) -> None:
        h = self._handle()
        assert h._proc is None
        assert h.is_alive() is False

    def test_true_when_proc_alive(self) -> None:
        class _FakeProc:
            def is_alive(self) -> bool:
                return True

        h = self._handle()
        h._proc = _FakeProc()
        assert h.is_alive() is True

    def test_false_when_proc_dead(self) -> None:
        class _FakeProc:
            def is_alive(self) -> bool:
                return False

        h = self._handle()
        h._proc = _FakeProc()
        assert h.is_alive() is False

    def test_is_running_mirrors_is_alive(self) -> None:
        class _FakeProc:
            def is_alive(self) -> bool:
                return True

        h = self._handle()
        h._proc = _FakeProc()
        assert h.is_running is True


class TestHandleStop:
    """stop() must escalate join -> terminate -> join and log an unclean exit."""

    def _handle(self):  # noqa: ANN202
        cid = "proc-" + uuid.uuid4().hex[:8]
        return ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")

    def test_stop_terminates_when_join_times_out(self) -> None:
        h = self._handle()

        class _StuckProc:
            """Joins never finish; terminate() makes it die."""

            def __init__(self) -> None:
                self.alive = True
                self.terminated = False

            def is_alive(self) -> bool:
                return self.alive

            def join(self, timeout=None) -> None:  # noqa: ANN001
                return None  # never transitions on its own

            def terminate(self) -> None:
                self.terminated = True
                self.alive = False

        proc = _StuckProc()
        h._proc = proc  # type: ignore[assignment]
        h._cmd_q = None  # exercise the no-queue branch
        h._started = True

        h.stop(timeout=0.01)

        assert proc.terminated, "a child that won't join must be terminated"
        assert h._proc is None
        assert h._started is False

    def test_stop_warns_when_child_survives_terminate(self, caplog) -> None:  # noqa: ANN001
        h = self._handle()

        class _ZombieProc:
            def is_alive(self) -> bool:
                return True  # never dies, even after terminate

            def join(self, timeout=None) -> None:  # noqa: ANN001
                return None

            def terminate(self) -> None:
                return None

        h._proc = _ZombieProc()  # type: ignore[assignment]
        h._started = True
        import logging

        with caplog.at_level(logging.WARNING):
            h.stop(timeout=0.01)
        assert any("did not exit" in r.message.lower() for r in caplog.records), (
            "an unclean child exit must surface as a WARNING"
        )
        assert h._proc is None

    def test_stop_closes_queues_and_drops_refs(self) -> None:
        """stop() must release the three mp.Queues (close + cancel feeder join) and
        drop the references, so a respawned/flapping camera doesn't leak feeder
        threads + pipe FDs on every restart.
        """
        h = self._handle()

        class _FakeQ:
            def __init__(self) -> None:
                self.closed = False
                self.cancelled = False

            def put(self, _item) -> None:  # noqa: ANN001
                return None

            def cancel_join_thread(self) -> None:
                self.cancelled = True

            def close(self) -> None:
                self.closed = True

        cmd_q, tel_q, ident_q = _FakeQ(), _FakeQ(), _FakeQ()
        h._cmd_q = cmd_q  # type: ignore[assignment]
        h._telemetry_q = tel_q  # type: ignore[assignment]
        h._identity_q = ident_q  # type: ignore[assignment]
        h._proc = None  # no child to join
        h._started = True

        h.stop(timeout=0.01)

        for q in (cmd_q, tel_q, ident_q):
            assert q.cancelled, "each queue's feeder-join must be cancelled"
            assert q.closed, "each queue must be closed to release its pipe FDs"
        assert h._cmd_q is None
        assert h._telemetry_q is None
        assert h._identity_q is None


class TestIngestIdentityProxy:
    def test_ingest_identity_enqueues_command(self) -> None:
        cid = "proc-" + uuid.uuid4().hex[:8]
        h = ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")

        class _FakeQ:
            def __init__(self) -> None:
                self.items: list = []

            def put(self, item) -> None:  # noqa: ANN001
                self.items.append(item)

        q = _FakeQ()
        h._cmd_q = q
        h._started = True

        from autoptz.config.models import IdentityRecord

        rec = IdentityRecord(name="Person 3", enabled=False, labeled=False)
        h.ingest_identity(rec)
        assert any(name == "ingest_identity" for (name, _a, _k) in q.items)

    def test_ingest_identity_noop_before_start(self) -> None:
        cid = "proc-" + uuid.uuid4().hex[:8]
        h = ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")
        from autoptz.config.models import IdentityRecord

        # No queue yet -> must not raise.
        h.ingest_identity(IdentityRecord(name="Person 4", enabled=False, labeled=False))


def test_child_drain_routes_ingest_identity() -> None:
    import queue as _queue

    from autoptz.config.models import IdentityRecord
    from autoptz.engine.process_worker import _STOP, _drain_commands

    ingested: list = []

    class _FakeWorker:
        def ingest_identity(self, record) -> None:  # noqa: ANN001
            ingested.append(record.id)

    rec = IdentityRecord(name="Person 9", enabled=False, labeled=False)
    q: _queue.Queue = _queue.Queue()
    q.put(("ingest_identity", (rec,), {}))
    q.put((_STOP, (), {}))
    _drain_commands(_FakeWorker(), q)
    assert ingested == [rec.id]


def test_child_drain_routes_release_and_reload_with_include_face() -> None:
    """End-to-end: ProcessWorkerHandle enqueues (name, args, kwargs); _drain_commands
    re-dispatches it verbatim onto the child's real CameraWorker via getattr — so
    once the handle forwards include_face, the child's own
    release_inference_models/reload_inference_models receive it too."""
    import queue as _queue

    from autoptz.engine.process_worker import _STOP, _drain_commands

    calls: list = []

    class _FakeWorker:
        def release_inference_models(
            self, *, wait: float = 0.0, include_face: bool = False
        ) -> None:
            calls.append(("release", wait, include_face))

        def reload_inference_models(self, *, include_face: bool = False) -> None:
            calls.append(("reload", include_face))

    q: _queue.Queue = _queue.Queue()
    q.put(("release_inference_models", (), {"wait": 0.0, "include_face": True}))
    q.put(("reload_inference_models", (), {"include_face": True}))
    q.put((_STOP, (), {}))
    _drain_commands(_FakeWorker(), q)
    assert ("release", 0.0, True) in calls
    assert ("reload", True) in calls


class TestIdentityRelay:
    def test_harvested_identity_relays_to_sibling_not_source(self, qapp, monkeypatch) -> None:  # noqa: ANN001
        from autoptz.config.models import IdentityRecord
        from autoptz.engine.supervisor import Supervisor
        from autoptz.ui.engine_client import EngineClient

        # Model-server mode uses process workers, so the relay's early-return guard passes.
        monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", "1")

        ingested: dict[str, list[str]] = {}

        class _FakeHandle:
            # Marks this as a process worker so the relay treats it like a real
            # ProcessWorkerHandle (cross-process sibling), not a threaded worker.
            _is_process_worker = True

            def __init__(self, camera_id, config, on_telemetry) -> None:  # noqa: ANN001
                self.camera_id = camera_id
                self.shm_name = f"cam_{camera_id[:8]}_preview"
                self._cb = None
                ingested[camera_id] = []

            def is_alive(self) -> bool:
                return True

            def set_identity_service(self, _s) -> None: ...  # noqa: ANN001
            def set_identity_callback(self, cb) -> None:  # noqa: ANN001
                self._cb = cb

            def set_inference_pool(self, _p) -> None: ...  # noqa: ANN001
            def set_features(self, _f) -> None: ...  # noqa: ANN001
            def ingest_identity(self, record) -> None:  # noqa: ANN001
                ingested[self.camera_id].append(record.id)

            def start(self) -> None: ...
            def stop(self) -> None: ...

        client = EngineClient()
        cid_a = client.addCamera("usb://0", "RelayA")
        cid_b = client.addCamera("usb://0", "RelayB")
        client.drain_commands()
        sup = Supervisor(client, store=None, worker_factory=_FakeHandle)
        sup.start()
        try:
            src = sup._workers[cid_a]
            rec = IdentityRecord(name="Person 1", enabled=False, labeled=False)
            src._cb(rec)  # child A harvested -> parent callback fires
            assert ingested[cid_b] == [rec.id], "sibling must receive the relay"
            assert ingested[cid_a] == [], "source must NOT receive its own relay"
        finally:
            sup.stop()

    def test_threaded_default_path_does_not_relay(self, qapp) -> None:  # noqa: ANN001
        """Threaded (in-process) workers share one gallery, so the relay must be a
        true no-op for them — even though ``CameraWorker`` now exposes
        ``ingest_identity``.  Relaying would needlessly take the supervisor lock and
        re-ingest a record every sibling already sees.
        """
        from autoptz.config.models import IdentityRecord
        from autoptz.engine.supervisor import Supervisor
        from autoptz.ui.engine_client import EngineClient

        ingested: dict[str, list[str]] = {}

        class _FakeThreadedWorker:
            """Mimics the threaded ``CameraWorker`` surface (no process marker)."""

            def __init__(self, camera_id, config, on_telemetry) -> None:  # noqa: ANN001
                self.camera_id = camera_id
                self.shm_name = f"cam_{camera_id[:8]}_preview"
                self._cb = None
                ingested[camera_id] = []

            def is_alive(self) -> bool:
                return True

            def set_identity_service(self, _s) -> None: ...  # noqa: ANN001
            def set_identity_callback(self, cb) -> None:  # noqa: ANN001
                self._cb = cb

            def set_inference_pool(self, _p) -> None: ...  # noqa: ANN001
            def set_features(self, _f) -> None: ...  # noqa: ANN001
            def ingest_identity(self, record) -> None:  # noqa: ANN001
                ingested[self.camera_id].append(record.id)

            def start(self) -> None: ...
            def stop(self) -> None: ...

        client = EngineClient()
        cid_a = client.addCamera("usb://0", "ThreadA")
        cid_b = client.addCamera("usb://0", "ThreadB")
        client.drain_commands()
        sup = Supervisor(client, store=None, worker_factory=_FakeThreadedWorker)
        sup.start()
        try:
            src = sup._workers[cid_a]
            rec = IdentityRecord(name="Person 2", enabled=False, labeled=False)
            src._cb(rec)  # threaded worker harvested -> parent callback fires
            assert ingested[cid_b] == [], "threaded sibling must NOT be relayed to"
            assert ingested[cid_a] == [], "source must NOT receive its own relay"
        finally:
            sup.stop()


class TestMakeWorkerGuidance:
    def test_guidance_log_at_four_cameras(self, qapp, monkeypatch, caplog) -> None:  # noqa: ANN001
        import logging

        from autoptz.engine.supervisor import Supervisor
        from autoptz.ui.engine_client import EngineClient

        monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", "1")
        client = EngineClient()
        cids = [client.addCamera("usb://0", f"Guide{i}") for i in range(4)]
        client.drain_commands()
        sup = Supervisor(client, store=None)  # default factory -> process path is eligible
        sup._infer_req_q = object()
        sup._infer_resp_qs = {cids[0]: object()}

        with caplog.at_level(logging.INFO):
            sup._make_worker(cids[0], _config(cids[0]))
        assert any("model-server process mode" in r.message.lower() for r in caplog.records), (
            "expected a model-server process guidance log at >=4 cameras"
        )


class TestChildLogging:
    def test_child_log_setup_installs_warning_handler(self) -> None:
        import logging

        from autoptz.engine.process_worker import _configure_child_logging

        root = logging.getLogger()
        saved_handlers = list(root.handlers)
        saved_level = root.level
        try:
            root.handlers = []
            _configure_child_logging()
            assert root.handlers, "child must install at least one log handler"
            assert root.level <= logging.WARNING
        finally:
            root.handlers = saved_handlers
            root.setLevel(saved_level)


class TestEndToEndSpawn:
    """Spawn a real child process with a synthetic source (no camera, no models):
    frames must reach shared memory and telemetry must flow back, then stop cleanly."""

    def test_child_delivers_frames_and_telemetry_then_stops(self, wait_until) -> None:
        from autoptz.engine.camera_worker import _PREVIEW_H, _PREVIEW_W
        from autoptz.engine.process_worker import run_camera_process
        from autoptz.engine.runtime.shm import ShmReader

        cid = "proc-" + uuid.uuid4().hex[:8]
        shm_name = f"cam_{cid[:8]}_preview"
        _cleanup_shm(shm_name)

        spec = WorkerSpec(
            camera_id=cid,
            config=_config(cid),
            db_path="",
            features={  # all off → pure capture/preview, no model loading in the child
                "detection": False,
                "tracking": False,
                "face_recognition": False,
                "pose": False,
                "reid": False,
            },
            synthetic=True,
        )
        ctx = mp.get_context("spawn")
        cmd_q = ctx.Queue()
        tel_q = ctx.Queue()
        idn_q = ctx.Queue()
        proc = ctx.Process(
            target=run_camera_process,
            args=(spec, cmd_q, tel_q, idn_q),
            daemon=True,
        )
        proc.start()
        try:
            # Telemetry should arrive once the child finishes its (heavy) imports;
            # generous timeout so a slow CI runner spawning + importing the full
            # stack doesn't flake.
            msg = tel_q.get(timeout=45.0)
            assert getattr(msg, "camera_id", None) == cid

            # A real frame should land in the child's shm preview ring.
            reader = None

            def _latest_child_frame():
                nonlocal reader
                try:
                    if reader is None:
                        reader = ShmReader(shm_name, _PREVIEW_H, _PREVIEW_W)
                    result = reader.latest()
                    if result is not None:
                        return result[1]
                except Exception:
                    reader = None
                return None

            frame = wait_until(
                _latest_child_frame,
                timeout=15.0,
                interval=0.1,
                message="no frame reached shared memory from the child process",
            )
            assert frame is not None, "no frame reached shared memory from the child process"
            assert frame.shape == (_PREVIEW_H, _PREVIEW_W, 3)
            assert int(frame.mean()) == 123  # the synthetic source's solid colour
            if reader is not None:
                reader.close()
        finally:
            cmd_q.put((_STOP, (), {}))
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3.0)
            _cleanup_shm(shm_name)

        assert not proc.is_alive(), "child process did not stop on the _STOP sentinel"


# ── model-server children must keep a DB-backed identity gallery ─────────────


class TestModelServerChildIdentity:
    """Model-server-mode children must still get a DB-backed identity gallery.

    PR #139 regression: the model-server branch of ``run_camera_process`` replaced
    the whole ``_wire_models_and_identity`` call (to skip the local detector), which
    silently dropped the identity half — every child matched faces against an empty
    in-memory gallery, so enrolled names never loaded ("Person N" forever), face-DB
    edits were invisible until restart, and the sibling ``ingest_identity`` relay
    no-op'd (it targets the injected service).
    """

    def test_model_server_child_wires_db_backed_identity(self, monkeypatch) -> None:
        from pathlib import Path

        import autoptz.config.store as store_mod
        import autoptz.engine.camera_worker as cw_mod
        import autoptz.engine.identity.service as svc_mod
        import autoptz.engine.pipeline.inference_server as inf_mod
        import autoptz.engine.runtime.shm as shm_mod
        from autoptz.engine import process_worker as pw

        captured: dict[str, object] = {}
        sentinel_service = object()

        class _FakeStore:
            def __init__(self, db_path=None, **_kw) -> None:  # noqa: ANN001
                captured["db_path"] = db_path

        monkeypatch.setattr(store_mod, "ConfigStore", _FakeStore)
        monkeypatch.setattr(svc_mod, "IdentityService", lambda _s: sentinel_service)

        class _FakeWorker:
            def __init__(self, *_a, **_k) -> None:
                pass

            def set_inference_pool(self, pool) -> None:  # noqa: ANN001
                captured["pool"] = pool

            def set_identity_service(self, svc) -> None:  # noqa: ANN001
                captured["service"] = svc

            def set_features(self, _f) -> None:  # noqa: ANN001
                pass

            def start(self) -> None:
                captured["started"] = True

            def stop(self) -> None:
                pass

        class _FakeShm:
            def __init__(self, *_a, **_k) -> None:
                pass

            def close(self) -> None:
                pass

        monkeypatch.setattr(cw_mod, "CameraWorker", _FakeWorker)
        monkeypatch.setattr(shm_mod, "ShmWriter", _FakeShm)
        monkeypatch.setattr(inf_mod, "InferenceClient", lambda *_a, **_k: object())
        monkeypatch.setattr(inf_mod, "RemotePool", lambda *_a, **_k: object())
        monkeypatch.setattr(pw, "_install_parent_death_watchdog", lambda *_a, **_k: None)
        monkeypatch.setattr(pw, "_apply_child_thread_caps", lambda: None)
        monkeypatch.setattr(pw, "_configure_child_logging", lambda: None)

        class _StopQ:
            def get(self):  # noqa: ANN201
                return (_STOP, (), {})

        class _NullQ:
            def put_nowait(self, _item) -> None:  # noqa: ANN001
                pass

        spec = WorkerSpec(camera_id="cam-ms", config=_config("cam-ms"), db_path="/tmp/ident.db")
        pw.run_camera_process(
            spec,
            _StopQ(),
            _NullQ(),
            _NullQ(),
            infer_req_q=object(),
            infer_resp_q=object(),
        )

        assert captured.get("started") is True, "sanity: the fake worker must have run"
        assert captured.get("service") is sentinel_service, (
            "a model-server-mode child must wire a DB-backed IdentityService "
            "(otherwise faces match an empty in-memory gallery forever)"
        )
        assert captured.get("db_path") == Path("/tmp/ident.db")


# ── UI identity CRUD must reach process-mode children live ───────────────────


class TestIdentityCrudBroadcast:
    """Rename/label/delete in the UI must converge every child's gallery live.

    The supervisor used to drop RENAME_IDENTITY / DELETE_IDENTITY on the floor
    ("UI/store concerns"), so process-mode children only learned about face-DB
    edits on restart.
    """

    class _FakeHandle:
        _is_process_worker = True

        registry: dict[str, TestIdentityCrudBroadcast._FakeHandle] = {}

        def __init__(self, camera_id, config, on_telemetry) -> None:  # noqa: ANN001
            self.camera_id = camera_id
            self.shm_name = f"cam_{camera_id[:8]}_preview"
            self.ingested: list = []
            self.deleted: list = []
            type(self).registry[camera_id] = self

        def is_alive(self) -> bool:
            return True

        def set_identity_service(self, _s) -> None: ...  # noqa: ANN001
        def set_identity_callback(self, _cb) -> None: ...  # noqa: ANN001
        def set_inference_pool(self, _p) -> None: ...  # noqa: ANN001
        def set_features(self, _f) -> None: ...  # noqa: ANN001

        def ingest_identity(self, record) -> None:  # noqa: ANN001
            self.ingested.append(record)

        def delete_identity(self, identity_id: str) -> None:
            self.deleted.append(identity_id)

        def start(self) -> None: ...
        def stop(self) -> None: ...

    def _build(self, qapp, monkeypatch):  # noqa: ANN001, ANN201
        from autoptz.engine.supervisor import Supervisor
        from autoptz.ui.engine_client import EngineClient

        monkeypatch.setenv("AUTOPTZ_MODEL_SERVER", "1")
        self._FakeHandle.registry = {}
        client = EngineClient()
        cid_a = client.addCamera("usb://0", "CrudA")
        cid_b = client.addCamera("usb://0", "CrudB")
        client.drain_commands()
        sup = Supervisor(client, store=None, worker_factory=self._FakeHandle)
        sup.start()
        return sup, cid_a, cid_b

    def test_rename_relays_updated_record_to_all_process_workers(self, qapp, monkeypatch) -> None:  # noqa: ANN001
        from autoptz.config.models import IdentityRecord
        from autoptz.engine.runtime.messages import RenameIdentityCmd

        sup, cid_a, cid_b = self._build(qapp, monkeypatch)
        try:
            service = sup._ensure_identity_service()
            rec = IdentityRecord(name="Person 1", enabled=True, labeled=True)
            service.ingest_record(rec)

            sup._route(RenameIdentityCmd(identity_id=rec.id, new_name="prince"))

            assert service.get(rec.id).name == "prince"
            for cid in (cid_a, cid_b):
                handle = self._FakeHandle.registry[cid]
                assert [r.name for r in handle.ingested] == ["prince"], (
                    f"worker {cid} must receive the renamed record"
                )
        finally:
            sup.stop()

    def test_delete_broadcasts_to_all_process_workers(self, qapp, monkeypatch) -> None:  # noqa: ANN001
        from autoptz.config.models import IdentityRecord
        from autoptz.engine.runtime.messages import DeleteIdentityCmd

        sup, cid_a, cid_b = self._build(qapp, monkeypatch)
        try:
            service = sup._ensure_identity_service()
            rec = IdentityRecord(name="Joey", enabled=True, labeled=True)
            service.ingest_record(rec)

            sup._route(DeleteIdentityCmd(identity_id=rec.id))

            assert service.get(rec.id) is None
            for cid in (cid_a, cid_b):
                handle = self._FakeHandle.registry[cid]
                assert handle.deleted == [rec.id], (
                    f"worker {cid} must be told to drop the deleted identity"
                )
        finally:
            sup.stop()


class TestDeleteIdentityProxy:
    def test_delete_identity_enqueues_command(self) -> None:
        cid = "proc-" + uuid.uuid4().hex[:8]
        h = ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")

        class _FakeQ:
            def __init__(self) -> None:
                self.items: list = []

            def put(self, item) -> None:  # noqa: ANN001
                self.items.append(item)

        q = _FakeQ()
        h._cmd_q = q
        h._started = True
        h.delete_identity("ident-1")
        assert any(
            name == "delete_identity" and args == ("ident-1",) for (name, args, _k) in q.items
        )

    def test_delete_identity_noop_before_start(self) -> None:
        cid = "proc-" + uuid.uuid4().hex[:8]
        h = ProcessWorkerHandle(cid, _config(cid), on_telemetry=lambda _m: None, db_path="")
        h.delete_identity("ident-1")  # no queue yet -> must not raise


def test_camera_worker_delete_identity_removes_from_gallery() -> None:
    from autoptz.config.models import IdentityRecord
    from autoptz.engine.camera_worker import CameraWorker
    from autoptz.engine.identity.service import IdentityService

    worker = CameraWorker("cw-del", _config("cw-del"), lambda _m: None)
    service = IdentityService()
    worker.set_identity_service(service)
    rec = IdentityRecord(name="Person 1", enabled=False, labeled=False)
    service.ingest_record(rec)

    worker.delete_identity(rec.id)

    assert service.get(rec.id) is None
    # A worker with no injected service must not raise (identity features off).
    bare = CameraWorker("cw-del2", _config("cw-del2"), lambda _m: None)
    bare.delete_identity("whatever")


def test_webcam_child_dispatches_main_loop_while_waiting_for_commands():
    """Core Media IO publishes newly created devices on the main run loop."""
    import queue
    import threading
    from types import SimpleNamespace

    import pytest

    from autoptz.engine.process_worker import _STOP, _drain_commands

    cf = pytest.importorskip("CoreFoundation")
    commands = queue.Queue()
    delivered = threading.Event()
    worker = SimpleNamespace(config=SimpleNamespace(ptz=SimpleNamespace(native_camera_out=True)))

    def on_device():
        delivered.set()
        commands.put((_STOP, (), {}))

    cf.CFRunLoopPerformBlock(cf.CFRunLoopGetMain(), cf.kCFRunLoopDefaultMode, on_device)
    watchdog = threading.Timer(0.6, commands.put, args=((_STOP, (), {}),))
    watchdog.start()
    try:
        _drain_commands(worker, commands)
        assert delivered.is_set()
    finally:
        watchdog.cancel()
