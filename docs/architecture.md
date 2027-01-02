# Architecture

AutoPTZ 2.2 targets one production runtime: the Qt Widgets UI plus supervised
camera workers using shared model ownership, source-agnostic latest-wins frames,
and fixed-zoom tracking by default. Workers publish telemetry and the latest preview separately. UI calls can still wait during shutdown. See the [operating guide](live-cameras.md).

The standalone process-per-camera/model-per-child experiment is retired: the
`AUTOPTZ_PROCESS_PER_CAMERA` env var is ignored and the supervisor will not spawn
camera children unless the shared model-server queues are live. `AUTOPTZ_MODEL_SERVER`
remains an explicit release-gated architecture candidate, not a normal product
mode. See `docs/engineering/retired-experiments.md` and
`docs/release/2.2.0-reliability-gates.md` before promoting or deleting it.

```
┌────────────────────────── UI process (PySide6, GUI thread) ──────────────────────────┐
│  app.run()  →  MainWindow  ──┬── EngineClient (typed command/telemetry bridge)         │
│                              ├── ShmFrameSource (reads preview frames from SHM)         │
│                              ├── UpdateManager (GitHub Releases check, off-thread)      │
│                              └── ConfigStore (SQLite settings + cameras)                │
│        ▲ telemetry / preview                              │ commands                    │
└────────┼─────────────────────────────────────────────────┼─────────────────────────────┘
         │                                                  ▼
┌────────┴───────────────────── Supervisor (owns + supervises workers) ──────────────────┐
│  start() → applies hardware prefs to env → starts one CameraWorker per camera           │
└────────┬───────────────────────────────────────────────────────────────────────────────┘
         ▼  (capture + inference/control threads per camera; shared model ownership)
┌────────────────────────────── CameraWorker ─────────────────────────────────────────────┐
│  capture → latest frame for inference + preview + independent virtual camera / NDI       │
│  inference → detect → track → pose → aim → PTZ controller → backend                       │
│  background appearance → ReID and face recognition → guarded camera-local updates        │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

The in-process pool shares detector sessions, serializes each face and pose model independently and shares the ReID network behind camera-local matchers. One camera never waits for another to supply a frame. Native calls still contend for the same compute hardware. The normal UI keeps one queued telemetry update per camera. Mark and explicit recording observers receive every sample. The experimental scheduler needs a timestamp-aware tracker and is inactive in normal BoxMOT operation.

## Where changes belong

| Responsibility | Owner | Contract |
| --- | --- | --- |
| Camera settings | `config/models.py` | Preserve existing settings on reload. Keep display labels separate from stored values. |
| Commands and status | `engine/runtime/messages.py` | Transfer values across threads. Keep Qt objects on the UI thread. |
| Worker lifecycle | `engine/worker/lifecycle.py` and `engine/supervisor.py` | Report source health independently. Stop the old owner before reusing a camera. |
| Shot composition | `engine/composition.py` and `engine/pipeline/digital_framer.py` | Compute one clean shot before sharing with output routes. Preview drawings stay local. |
| Delivery | `engine/pipeline/output_sender.py` | Treat BGR frames as read-only. Each destination has one replaceable pending frame. Close native devices on the sender thread. |
| Per-camera controls | `ui/widgets/properties_panel.py` and `camera_controls.py` | Build each group separately. Keep delivery independent of repaint frequency. |

A successful driver write measures submission. Measure reception separately. On macOS repeated accepted writes request latency-sensitive scheduling while allowing system sleep. Backpressure or shutdown releases the activity. The companion checks OS activation and the producer checks device availability.

## Per-frame data flow

```
BGR frame
  └─ PersonDetector.detect()      detect.py     YOLO11 ONNX via ONNX Runtime (best EP)
     └─ Tracker.update()          track.py      BoT-SORT/ByteTrack (boxmot) or IoU fallback
        └─ BodyReID.recover()     reid.py       OSNet appearance re-bind of the target
        └─ PoseEstimator + framing pose.py/framing.py   torso/upper-body aim anchor
           └─ aim fusion + smoothing  (camera_worker)   pose anchor ⊕ bbox, EMA smoothing
              └─ PTZController.step()  ptz/controller.py  predict → deadzone → one-euro →
                                                          PD + velocity FF → response curve
                 └─ backend.move_velocity()  ptz/*.py     VISCA-USB / VISCA-IP / ONVIF / NDI
```

## Package map

| Path | Responsibility |
| --- | --- |
| `autoptz/config/` | Immutable pydantic models (`models.py`) + SQLite-backed `ConfigStore` (`store.py`). |
| `autoptz/engine/runtime/` | `inference.py` (EP selection + tuned ORT sessions), `models.py` (model fetch/export), `messages.py` (typed commands/telemetry), `shm.py` (shared-memory frame ring). |
| `autoptz/engine/pipeline/` | `detect.py`, `track.py`, `reid.py`, `pose.py`, `framing.py`, `identify.py`, `ingest.py`, `avf_capture.py`, `pool.py`. |
| `autoptz/engine/ptz/` | `controller.py` (smoothing/PD/zoom state machine) + backends `visca_usb.py`, `visca_ip.py`, `onvif_ptz.py`, `ndi_ptz.py`, `factory.py`. |
| `autoptz/engine/discovery/` | USB/network/NDI camera discovery. |
| `autoptz/engine/identity/` | Identity gallery service (faces/ReID embeddings). |
| `autoptz/engine/worker/` | Worker support modules extracted from `camera_worker`: `frame_source.py` (FrameSource + fps pacing + source construction) and `stacks.py` (ML capability probes + detector/face stack builders). |
| `autoptz/engine/camera_worker.py` | The `CameraWorker` itself — capture + inference threads, command handling, telemetry. |
| `autoptz/engine/supervisor.py` | Starts/supervises one worker (threads) per camera; publishes hardware prefs to the environment before start. |
| `autoptz/ui/` | `app.py` (entry), `engine_client.py` (Qt bridge) + `list_models.py` (camera/identity/layout models), `branding.py`, `update_manager.py`, `theme.py`, `frames.py`, `log_bridge.py`, `widgets/` (main window, camera wall/tiles, panels, dialogs; pure helpers split into `tile_helpers.py` / `properties_helpers.py`). |
| `autoptz/update/` | `checker.py` parses GitHub Releases; `installer.py` downloads and launches the matching OS asset. |

## Key conventions

- **Cameras are addressed by stable UUID** everywhere — never by list position.
- **Config objects are frozen** pydantic models, safe to pass between processes.
- **Nothing hard-fails on a missing model/dep** — the pipeline degrades to
  live-preview-only and logs an actionable one-time message.
- **Hardware prefs reach workers via environment** (`AUTOPTZ_FORCE_EP`,
  `AUTOPTZ_PRECISION`, `AUTOPTZ_ORT_INTRA_THREADS`), set by the supervisor and
  read by `inference.prefs_from_env()` — production worker threads read them
  in-process, and explicit Labs process modes inherit them.
- **EP selection is centralized** in `engine/runtime/inference.py`; see
  [Performance](performance.md).
