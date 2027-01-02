# Architecture

## Start here

- **First run** lives in `ui/widgets/dialogs/setup_guide.py`. The guide calls existing window actions. Reset uses a list of allowed fields so it cannot overwrite source addresses or motor limits.
- **New cameras** start with a single discovery request. The worker reports the result through PTZ telemetry. EngineClient stores the mode once. Missing telemetry during startup never counts as a failed probe.
- **Digital zoom** uses the selected shot to size the crop. The zoom ceiling limits magnification. A close subject can push the crop out to the sensor edges. Fixed zoom uses a constant size.

## Runtime

A normal desktop launch runs one Qt application and a supervisor with a threaded worker for each camera. A service switch controls a feature across cameras. It does not imply a separate daemon. The model server is an [optional experiment](flags.md).

```text
Qt controls → EngineClient → Supervisor → CameraWorker per camera
                                              │
Capture → latest source frame ────────────────┤
            ├─ detector → local tracker → pose and aim → motor controller
            ├─ background face and appearance matching → local identity checks
            └─ shot composition → clean video ─┬─ preview → Qt overlays
                                               └─ output senders → drivers or network
```

Each worker reads the latest available image. No camera waits for another to complete a batch. The shared pool limits model duplication. Cameras can still contend for compute and model locks. Face, pose and appearance inference have separate locks. Track IDs, target history and motor control belong to the individual camera.

Normal UI updates keep one pending telemetry sample per camera. Mark and explicit recording observers can consume every sample. Preview painting runs independently from output delivery. Shutdown can still wait for native drivers. See [measurement guidance](performance.md) and [retired designs](engineering/retired-experiments.md).

## Where changes belong

| Responsibility | Owner | Contract |
| --- | --- | --- |
| Camera settings | `config/models.py` | Preserve existing settings on reload. Keep display labels separate from stored values. |
| Commands and status | `engine/runtime/messages.py` | Transfer values across threads. Keep Qt objects on the UI thread. |
| Worker lifecycle | `engine/worker/lifecycle.py` and `engine/supervisor.py` | Report source health independently. Stop the old owner before reusing a camera. |
| Shot composition | `engine/composition.py` and `engine/pipeline/digital_framer.py` | Compute one clean shot before sharing with output routes. Preview drawings stay local. |
| Delivery | `engine/pipeline/output_sender.py` | Treat BGR frames as read-only. Each destination has one replaceable pending frame. Close native devices on the sender thread. |
| Per-camera controls | `ui/widgets/properties_panel.py` and `camera_controls.py` | Build each group separately. Keep delivery independent of repaint frequency. |

A successful driver write measures submission. Measure reception separately. On macOS repeated accepted writes request latency-sensitive scheduling while allowing system sleep. Backpressure or shutdown releases the activity. The main app checks macOS approval. The sender checks device availability.

## Framing and control

1. `pipeline/track.py` maintains tracks between detections. `framing_target.py` selects the person or group. `pipeline/framing.py` estimates the selected body region. Recognition is independent of pose.
2. `composition.py` defines shot placement and hold geometry. `pipeline/digital_framer.py` positions the crop in source pixels. The PTZ controller receives source-relative error. Feeding the cropped preview back into inference would hide subject movement from the motor.
3. The shot guide stays in output coordinates. `ui/widgets/framing_guides.py` projects the motor threshold through the current crop only when tuning outlines are visible. A moving gold outline in Hybrid reflects that coordinate transform.
4. `pipeline/head_recovery.py` uses consecutive pose evidence to request a bounded upward correction on a clipped lower body. It sends no commands directly. Normal control still owns manual overrides, movement thresholds and software limits.
5. `ptz/factory.py` selects the backend. Both VISCA IP profiles reuse socket, reconnect and packet handling in `ptz/visca_ip.py`. Traditional sends the full pan/tilt and zoom pair and supports inquiries. Direct compares encoded speeds independently on each channel. The cache clears on Stop, socket loss, presets and home. Direct cannot enforce software travel limits.

## Output boundaries

`pipeline/output_sender.py` isolates slower destinations. `native_camera.py` routes per-source webcams and `mac_camera.py` bridges the Mac producer. The signed app embeds a Core Media I/O extension. Qt sends the activation request through `Activation.m`. The extension registers a device per source. `obs_browser.py` serves loopback MJPEG for local viewers. `vcam.py` handles shared virtual-camera output and `ndi_send.py` handles network video. See the [platform guide](mac-webcams.md) and [output costs](live-cameras.md#sending-video-to-obs).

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
