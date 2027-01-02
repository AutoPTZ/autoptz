# Real-time video and PTZ redesign

Updated: 2026-07-11

## Decision

Do not make “remove Python’s GIL” the primary architecture goal. The failure is
an unbounded-latency pipeline and a control loop consuming observations as if
they were current. A free-threaded Python build is worth benchmarking later,
but Python documents that native extensions may re-enable the GIL and that the
mode can increase memory use. It is not a reliable foundation for this product
until cyndilib, OpenCV, NumPy, ONNX Runtime, Qt, and BoxMOT are validated together.

The target architecture is mixed-stack:

1. Native blocking capture/decode, with a one-frame latest-wins boundary.
2. One accelerator-owning inference service per device, not one model per camera.
3. Per-camera tracking and control state, timestamped from capture through actuation.
4. A fixed-rate PTZ command pump independent of capture and inference cadence.
5. A calibrated camera-motion model plus deterministic virtual-camera tests.

```mermaid
flowchart LR
    N["Native source receive"] --> Q["Latest frame, capacity 1"]
    Q --> P["Preprocess / batch scheduler"]
    P --> I["One inference owner per accelerator"]
    I --> O["Timestamped observations"]
    O --> T["Per-camera visual tracker"]
    T --> E["Time-aware target estimator"]
    E --> C["Fixed-rate PTZ controller"]
    C --> M["Camera plant"]
    M --> N
```

## Why this matches shipping systems

- NDI’s receive documentation says the sender and receiver may run on different
  clocks. Direct receive (`NDIlib_recv_capture_v3`) yields actual frames, while
  FrameSync is explicitly a time-correction layer that may return the same frame
  repeatedly. That makes direct receive the correct primitive for analytics and
  truthful drop accounting. [NDI receive documentation](https://docs.ndi.video/all/developing-with-ndi/sdk/ndi-recv)
- GStreamer exposes bounded appsink queues and leaky behavior specifically to
  prevent raw video queues from consuming unbounded memory when consumers fall
  behind. AutoPTZ should maintain the same capacity-one/latest-wins contract at
  every asynchronous boundary. [GStreamer appsink](https://gstreamer.freedesktop.org/documentation/app/appsink.html)
- NVIDIA DeepStream batches frames and tracking work across streams. Its NvDCF
  tracker can localize targets on frames where detection did not run, rather
  than replaying old detector boxes. This is the correct semantic distinction:
  “no observation” is not “the old observation again.”
  [DeepStream tracker documentation](https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvtracker.html)
- Triton’s dynamic batcher combines requests for throughput while exposing
  maximum delay, queue limits, and timeouts. A production inference service
  needs the same explicit latency budget; FIFO without a deadline is unsuitable
  for camera control. [Triton batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)
- Sony’s commercial PTZ Auto Framing describes skeleton, head, clothing/detail,
  and face signals, plus quick rediscovery and multiple framing modes. This
  supports separating identity/target selection from the high-rate motion
  estimator instead of asking one bounding-box tracker to solve both jobs.
  [Sony SRG-A40](https://pro.sony/ue_US/products/ptz-network-cameras/srg-a40),
  [Sony PTZ range](https://pro.sony/s3/2023/12/27081001/PTZ-Camera-Range_Brochure_EN.pdf)
- ONNX Runtime documents that each CPU session can create an intra-op pool across
  physical cores and that spinning consumes CPU. Multiple independent sessions
  therefore multiply thread pools and contention. AutoPTZ already disables
  spinning; the remaining step is central ownership and measured batching.
  [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

## Findings in the current application

### Capture

- NDI used FrameSync as a latest-snapshot API and then paced reads in Python.
  FrameSync can duplicate or skip samples by design, so application drop metrics
  could report a healthy stream while source frames disappeared.
- Full-frame color conversion and copies occur before the camera worker receives
  the frame. At 1080p30, one BGR stream is about 178 MiB/s of pixel traffic before
  previews, inference resize, shared memory, and overlays.
- Several queue boundaries are latest-wins, which is good, but the contract was
  not consistent or observable end to end.

### Inference and process topology

- Threaded workers share model sessions, avoiding model duplication, but Python
  preprocessing, conversions, callbacks, and orchestration still contend.
- Per-camera processes escape interpreter contention but replicate trackers,
  Python runtimes, buffers, and—without the model server—model sessions.
- The model-server client is synchronous. A camera’s inference thread blocks on
  every request, and the server is a single FIFO detector with no request age or
  deadline policy. It solves model memory, but not latency scheduling.
- CPU sessions can oversubscribe cores if multiple sessions each create their own
  execution pools. The existing low-idle ORT settings are correct and should stay.

### Tracking and control

- Detector-skipped frames replayed the last boxes into the tracker. During PTZ
  motion this marks old image coordinates as a fresh observation, producing the
  characteristic screen-pinning, teleport, reacquisition, and over-correction.
- Tracker velocity and coast behavior were based on update count. A temporary
  30-to-5 fps collapse therefore changed the physical meaning of velocity and
  coast duration by roughly six times.
- PTZ command cadence was coupled to inference unless an experimental pump was
  enabled. Variable inference cadence is unacceptable for a feedback controller.
- NDI absolute pan applied the speed-command sign inversion even though the SDK’s
  absolute position convention is different.
- The controller has no per-camera measured relationship among PTZ command,
  image displacement, zoom/FOV, transport delay, motor delay, backlash, and
  acceleration. Fixed gains cannot be stable across all cameras and zoom levels.

## Changes implemented in this branch

- NDI now uses `Receiver.receive()` with a single `VideoRecvFrame` buffer and
  falls back only for compatibility. SDK performance/connection/queue counters
  are parsed from the real cyndilib API.
- Scheduled detector gaps now pass an empty observation to the tracker; old boxes
  are never asserted as fresh detections.
- Tracker prediction uses monotonic capture timestamps internally. The existing
  pixels/frame API remains compatible, and an explicit pixels/second velocity is
  available for new control code.
- The fixed-rate PTZ pump is on by default. Worker telemetry mirrors the command
  actually sent by the pump, not merely the last inference-loop proposal.
- NDI absolute pan sign is corrected and covered independently from velocity sign.
- A deterministic virtual PTZ backend models command latency, motor inertia,
  normalized limits, presets, zoom-dependent field of view, and world-to-image
  projection.

## Remaining implementation sequence

### 1. Bounded inference scheduler

Replace synchronous `detect(frame)` RPC with `submit(frame_id, capture_ts)` and
`poll()`. Permit at most one executing and one replacement frame per camera.
Discard requests that exceed the control latency budget before inference starts.
Return the capture timestamp and frame identity with every result. On GPU systems,
batch only frames whose batching delay stays within that budget.

Do not feed a late bounding box directly into the current image. Either update a
tracker on its original frame and predict it to command time, or compensate the
observation through the measured camera transform. This requirement is why an
async wrapper around the existing blocking function alone is insufficient.

### 2. Separate visual tracking from identity

Run a lightweight visual localizer on every usable frame for the selected target;
run person detection less frequently; run face/ReID only for selection and
rediscovery. NvDCF is the strongest ready-made option on NVIDIA. On other
platforms, evaluate a small correlation/segmentation tracker or optical-flow
localizer against the virtual and recorded PTZ datasets.

### 3. Camera calibration

For each camera and zoom band, run safe low-speed pulses and estimate:

- normalized command to degrees/second;
- command-to-first-visible-motion delay;
- acceleration/deceleration time constants;
- horizontal/vertical pixels per degree;
- pan/tilt sign and cross-axis coupling;
- minimum effective command, backlash, and stop distance.

Store calibration by camera identity and firmware. Refuse aggressive gains when
calibration is missing or stale.

### 4. Two-layer framing control

Use mechanical pan/tilt only outside a wider “mechanical” dead band. Inside it,
use a digital crop/virtual camera to remove small errors without motor reversals.
Apply hysteresis before changing mechanical direction. This is the most direct
way to eliminate visible bobbing while keeping framing tight.

### 5. Acceptance gates

For every supported source/backend combination, record p50/p95/p99 for capture
age, inference age, command-send time, and observed actuation delay. Fail a build
if any of these regress:

- no 1-second interval below 24 delivered fps for a healthy 30 fps NDI source;
- inference queues remain bounded at all times;
- zero stale detector observations accepted as current;
- no PTZ direction reversal more than twice per second near the target;
- reacquisition produces no command above the calibrated acceleration envelope;
- steady-state target error and overshoot stay inside camera-specific limits.

## Technology choice

Keep Python/Qt for configuration, orchestration, identity workflows, and UI.
Move source receive, pixel-format conversion, bounded queues, batching, and
high-rate target estimation behind native interfaces when profiling proves they
are hot. Prefer GStreamer for RTSP/UVC and a small C++ NDI receiver using the
official SDK when cyndilib cannot sustain the required load. Use ONNX Runtime as
the cross-platform inference API; use TensorRT/DeepStream on NVIDIA deployments
where multi-stream scale justifies a specialized backend.

Free-threaded CPython should be an experimental benchmark lane, not the main
plan. Python’s own documentation notes that incompatible extension modules may
turn the GIL back on and that free-threaded builds may consume more memory.
[Python free-threading guide](https://docs.python.org/3/howto/free-threading-python.html)
