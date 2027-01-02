# Changelog

All notable changes to AutoPTZ are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project aims to
follow [Semantic Versioning](https://semver.org/).

## 2.3.0-rc2 — 2027-01-02

### Tracking and framing

- New cameras switch to **Auto Crop** when no motor is found. Saved camera settings stay in place.
- Auto Crop and Hybrid now ease into pans, zooms and direction changes. If someone ducks out, the crop holds for about a second before widening. It waits for a steady detection before following again.
- **Full body** fits the visible person. With body pose and **Ignore raised arms** enabled, head and shoulder landmarks help keep gestures from shifting the shot, even at a desk.
- **Maximum zoom** limits how close automatic framing can get. **Current zoom** shows the actual crop. Choose **Fixed zoom** to keep one magnification.
- Active digital and Hybrid previews can now run at up to 30 fps.

### Setup and controls

- The one-screen guide stays dismissed after you finish or close it. Reopen it from **Help → Setup guide**. The optional reset keeps camera connections and outputs.
- Double-click a slider to restore its default. Hybrid resets only the selected zone. Frame rate respects the camera limit.
- Basic tracking works without BoxMOT. See [optional body matching](docs/installation.md#optional-body-matching). RC installs check for newer candidates unless you saved another preference.

### Webcam outputs

- The signed Mac app includes the camera extension. Enable **Outputs → Create webcam** and approve it once. Use **Outputs → Manage** or **Engine → Mac webcams** to stop all feeds or remove the extension.
- Windows and Linux still need [platform drivers](docs/mac-webcams.md). OBS is optional.

### Known issues

- After first approval on Mac, you may need to reopen AutoPTZ and the receiving app. Extension removal was tested with simulated macOS responses.
- An earlier five-feed Mac test showed rising resident memory and an inference error during shutdown. Long-session stability remains under investigation.

## 2.3.0-rc1

**Since 2.2.0**, this release changes how cameras share inference, how the motor follows a person and how each shot gets to other apps.

### Tracking and performance

- Camera capture, shared inference, appearance updates, previews and output delivery run on separate schedules. Slow destinations can skip stale pending frames. Camera Info reports output writes separately from preview FPS.
- Motor follow starts disarmed. The controller accounts for pending motion, filters abrupt target jumps and waits for sustained tilt before correcting. A clipped head can trigger an upward correction.
- Face matching checks which body owns a face. The quality governor changes detection cadence less often when load fluctuates.
- Apple Silicon uses an updated ONNX Runtime for CPU inference memory growth. Long-session resident memory still needs investigation. See [measurements and limitations](docs/research/live-hardware.md).

### Camera setup and framing

- Direct VISCA IP supports TCP and UDP with independent transport preferences. Traditional VISCA IP remains available for compatibility and position feedback.
- The shot guide and movement zones are separate. Single-person shots support horizontal placement and headroom. Lower-body recovery checks repeated pose evidence.
- Manual release workflows build installers without publishing. Mac bundle versions follow the app version.

### Outputs and language

- [Brazilian Portuguese interface and documentation](README.pt-BR.md) from [#167](https://github.com/AutoPTZ/autoptz/pull/167). Choose **View → Language** and restart. Some newer hints and engine messages still appear in English.

- Hybrid framing combines motor movement and a digital crop. Auto Crop is the new name for Center Stage. Both use one preview per camera.
- Local browser links per camera and a side-by-side framing replay. OBS is optional. See the [live camera guide](docs/live-cameras.md).
- [Per-source webcams](docs/mac-webcams.md) in preview. macOS uses a signed companion, Linux uses v4l2loopback and Windows can select installed Unity Capture devices.
- VISCA over UDP from [#156](https://github.com/AutoPTZ/autoptz/pull/156). Existing VISCA over IP connections keep TCP by default.
- People can pause new face suggestions without disabling recognition of saved people.

### Controls

- PTZ connection suggests a control method for the current input and explains TCP and UDP. Auto shows the selected backend. [Compare connections](docs/live-cameras.md#choosing-motor-control) with the same video feed.

- Tracking, overlays and output monitoring come first. Sliders show the framing guide during adjustment. Manual PTZ is conditional on the motor backend.
- New fixed Mac camera profiles start in Auto Crop. Existing profiles keep their settings.

### Fixed

- On macOS, network cameras can start without local camera permission. Updated SciPy for startup compatibility. Updated Pillow, certifi and msgpack.

- Raw VISCA now separates motion acknowledgments from position replies. Missing feedback no longer disconnects the raw socket on timeout. Automated movement with configured travel limits pauses when feedback is missing and checks physical directions after inversion.

- Camera URL credentials in generated camera names, displayed addresses and in-app logs.
- Removed identities lingering on live tracks and late identity callbacks restoring deleted rows.
- Face preview selection during a moving crop and scrolling jumps when expanding Properties.


## [2.2.0] — 2026-07-03

> Stable release. Headline: **predictive tracking through occlusion** (the camera
> now follows a briefly-occluded moving subject instead of freezing and whipping
> on re-acquire), **self-healing reliability** (a dead inference thread or a
> crashed shared model-server now recovers automatically instead of silently
> killing detection forever), and **pose-stable Center Stage framing** (the
> on-screen crop now composes the tracking dot itself, arm-invariant, instead of
> chasing the raw arm-inflated detection box). Every change below was TDD'd
> RED-first and passed an adversarial per-task review before merge; the release
> was gated on a fresh 30-minute 8×1080p30 NDI full-profile model-server soak
> with a **live mid-run model-server kill** to prove recovery on real hardware,
> plus live validation on real cameras across multiple sessions.

### Added

- **Tracking-state and degradation chips on camera tiles.** Operators finally see
  what tracking is doing: LOCKED (green, actively following), SELECTED (neutral —
  target picked but auto-tracking off), STANDBY/COASTING/MANUAL/DEGRADED
  (amber/neutral, honest labels), plus an amber ×2/×4 chip with the reason when
  the auto quality ladder relaxes detect cadence. Chip colors derive from the
  engine's own severity field, so a benign state can never render red — and an
  unknown future state falls back non-alarming (pinned by a vocabulary test).
- **SHA-256 verification for model downloads**, mirroring the updater's verified
  pattern: mismatches delete the file and error; releases without a `SHA256SUMS`
  manifest log a warning and proceed (hard-fail comes once all published releases
  carry manifests). Locally generated files (INT8 quantization, exports) are exempt.
- **First-class face-pack management** in Model Manager: download/remove the
  insightface recognition pack directly from the UI, with a completeness check
  before it's reported "present."
- **Per-camera NDI output** for the Center Stage feed, and a per-camera
  **group-framing** checkbox (Properties → PTZ) so the digital crop can widen to
  keep multiple confident people in shot instead of following a single target.

### Changed

- **Experimental Features dialog is reachable again** (Engine → Experimental
  Features…, also linked from the Services panel), now including the **shared
  detection server** toggle; dead `AUTOPTZ_INFERENCE_SCHEDULER` references were
  removed and the full `AUTOPTZ_*` flag surface is documented in `docs/flags.md`.
- **Center Stage now composes the tracking dot, not the detection box.** The
  digital crop used to be placed from the framing box's centre (roughly the
  hips for a standing person) — moving your head while your torso stayed still
  barely moved the crop. The crop is now **dot-anchored**: the box only sizes
  it; position is computed every tick so the same engine-smoothed, pose-fused
  aim point drawn on screen rides at a fixed point of the output (e.g. the
  upper third for Face framing). Center Stage also only crops while tracking is
  actually enabled — it no longer keeps following the last target with the
  Track toggle off.

### Fixed

- **Pose-stable framing was silently dead whenever the shared detection server
  was on** (`AUTOPTZ_MODEL_SERVER=1`). The camera child's pool never implemented
  a pose estimator, so every pose-derived behavior — the arm-invariant aim, the
  stable torso framing box, the skeleton overlay, head recovery — silently
  degraded to the raw detection bbox: an extended arm could visibly drag the
  tracking dot and the Center Stage crop. Fixed by building a local pose
  estimator in the camera child; corrected two follow-on gaps found during
  validation (the torso framing box also needs to degrade gracefully when hips
  are out of frame — a desk/webcam shot — instead of falling back to the raw
  box, and a stale anthropometric constant).
- **Camera bounce through occlusion (root cause).** LOST tracks used to freeze
  their box and emit zero velocity; the first re-detection after an N-frame gap
  then reported the whole gap as one frame of motion (measured 40 px/frame for a
  3-frame gap at a true 10 px/frame). Tracks now coast along a damped smoothed
  velocity (decaying to 10% after 1 s, frame-clamped), and re-acquire emits the
  smoothed velocity — no spike, no whip.
- **The camera now follows the coasted prediction briefly.** The worker publishes
  the locked target's coasted track and drives PTZ while its coast velocity is
  ≥1 px/frame — a mover is followed ≲1 s through occlusion, then behavior falls
  back to today's hold→coast→search exactly; a subject occluded in place is never
  chased (velocity ≈ 0).
- **Half-dead workers heal.** A dead or stalled inference thread (capture alive,
  detection silently gone) is now detected by the supervisor and the worker is
  restarted with the existing backoff. Stall is only counted while a newer frame
  is pending unprocessed, so camera-source outages (NDI/USB drops) never churn
  healthy self-recovering workers.
- **Model-server crash recovery** (opt-in `AUTOPTZ_MODEL_SERVER=1` scale mode).
  The supervisor respawns a dead shared-detector process with the standard
  backoff, reusing the same queues and shared-memory slots; clients fast-fail
  (return no detections immediately) during the outage instead of stalling
  2 s/frame; after the restart budget is exhausted, a queryable failed-flag is
  set and workers rebuild local detectors so detection continues degraded.
  Respawn is non-blocking on the GUI thread — including a late-camera-attach
  server restart, previously the one respawn path that could still freeze the
  UI for up to ~3.5 s, and the failed-flag now correctly clears once a fresh
  respawn is confirmed healthy (it used to latch permanently, wasting an
  already-recovered server).
- **Model-server children now actually receive Manage Models changes.** A
  face-pack or pose-model swap used to silently never reach a running
  model-server camera child's own cached session — it kept serving the stale
  model until a full app restart.
- **Model-server children get the real face database** instead of an empty
  in-memory gallery (enrolled names no longer show as "Person N" forever), with
  live identity add/rename/remove synced to every running camera; adding or
  re-adding a camera no longer leaves the shared model-server deaf to it; a
  dead or stalled capture source now reopens instead of staying dead until an
  engine restart.
- **A long registered identity name** assigned as the tracking target could
  render hard-clipped in the Properties panel with no way to see the full
  value — it now shows on the tooltip.
- **Windows-only layout clipping** in the Properties, Services, and Camera Info
  panels and the Experimental Features dialog: their minimum-width floors were
  hardcoded pixel constants tuned once against macOS/Linux font metrics, with
  no headroom for Windows' wider default UI font. Floors are now computed from
  the real, font-metric-driven layout minimum on whatever platform is running.

### Internal

- The wsdiscovery-unavailable test no longer performs a live WS-Discovery scan
  on LANs where the real package is installed.
- A `BoxSmoother` (the pose-derived framing box's continuous smoothing) snapped
  instead of holding when two updates landed on an identical timestamp —
  Windows' coarser default clock resolution makes this common; a genuine
  correctness fix, caught by Windows-only CI on this release's own PR.
- A `_torso_box_smoother` race between the capture and inference threads (no
  lock protecting a shared compound read-modify-write) is now guarded; found by
  adversarial review and pinned with a deterministic interleaving test after a
  raw thread-hammer failed to reliably reproduce it.

## [2.2.0-rc9] — 2026-06-30

> Pre-release for testing. Headline: an **AutoPTZ 2.2 reliability overhaul** plus
> two fixes validated by driving the real AutoPTZ Mark GUI over **8×1080p30 NDI**.
> On an M4 Pro that run holds **all 8 cameras at ~30 fps with zero app-induced
> capture drops** (≈38% system headroom). Two bugs are fixed: Mark's ramp no longer
> reports a healthy 8-camera NDI run as "1 camera" (it graded against a zero-jitter
> 30.0 floor, which normal 29.8 fps NDI jitter — with zero dropped frames — always
> tripped), and the tracker no longer collapses its lost-track window at startup
> (which caused id-switches / PTZ "bounce" after the briefest occlusion).
> **Please validate on your machine and cameras.**

### Added

- **AutoPTZ Mark NDI reliability gates and per-source evidence.** Mark's NDI path
  now fails preflight loudly when a fake source can't be resolved, samples NDI
  buffer/conversion/copy cost and queue/drop counters (sampled, not per-frame),
  classifies add/remove-source churn under a source-mutation drop grace so it is
  never folded into the steady-state pass/fail bucket, and reports a conservative
  per-source drop estimate distinct from app-induced capture drops.

### Changed

- **Persisted services restore exactly as saved on startup/restart.** Stale queued
  commands from a previous stopped session can no longer override the persisted
  service map when the engine comes back online.
- **Simplified experimental surfaces.** Research switches are dev/benchmark inputs
  only; the visible center safe-zone overlay was removed (the hidden anti-bobbing
  deadband remains). The failed-face-recognizer state is now surfaced in the
  Services panel instead of failing silently.
- Enrollment clicks are mapped through the active crop, and Intel macOS DMG
  checksum aliases are accepted by the update-integrity manifest.

### Fixed

- **Mark NDI grading tolerates sub-fps jitter.** A real "30 fps" NDI source reads
  29.7–29.9 fps with **zero** dropped frames (rolling-fps estimate + source pacing
  noise). The ramp graded each step against a hard `min_fps ≥ target` floor, so it
  stopped at the first step and reported an 8-camera run that dropped nothing as "1
  camera sustained". Grading now allows a 1.0 fps jitter tolerance; the zero-drops
  gate stays strict, the score (which weights min fps) is unchanged, and genuine
  under-delivery still fails. Real Mark GUI: 8×1080p30 NDI now reports **8/8
  cameras sustained, 0 app-induced drops**.
- **Tracker lost-track window no longer collapses at startup.** The BoT-SORT
  tracker is built lazily on the first frame, when ingest fps is still unmeasured,
  which froze its lost-track survival (`max_time_lost`) to **0** for the whole
  session — any single missed detection dropped the track and the reappearing
  person got a new id (id-switch / target-loss / PTZ "bounce" after the briefest
  occlusion). The creation rate is now floored to a sane default so lost tracks
  survive the intended ~1.5 s coast and are re-associated on reappearance.
- Target lock no longer refreshes off unusable boxes; bbox framing is stabilized
  against sharp shape changes; Mark teardown and enrollment crops are stabilized.

## [2.2.0-rc8] — 2026-06-29

> Pre-release for testing. Headline: the **scalable shared model-server**
> (`AUTOPTZ_MODEL_SERVER`, experimental) — the architecture that finally escapes
> the Python GIL under many NDI streams **without** the per-process RAM cliff: each
> camera runs in its own process and delegates detection to ONE shared detector. On
> real NDI 1080p30 it cut end-to-end latency from ~1.6 s (threaded, the cause of
> "bouncing" aim) to **54 ms at 16 cameras** with no RAM cliff. Also: the Phase-0
> streaming/tracking instrumentation (per-source frame-drop estimate, true
> end-to-end latency probe), per-process reliability fixes, and signal/crash-safe
> teardown. **Experimental and off by default — please validate on your machine.**

### Added

- **Scalable shared model-server (Help → Experimental Features → "Shared
  model-server"; `AUTOPTZ_MODEL_SERVER`, off by default).** A multi-process
  architecture for many NDI cameras: the engine spawns ONE model-server process
  holding the single detector, and each camera runs in its OWN process (escaping the
  GIL for capture/track/control) and delegates detection to the server over a
  torn-read-safe shared-memory ring + queues. One model set across all cameras →
  GIL-free **without** the per-process RAM cliff. Measured on real NDI 1080p30
  (Apple Silicon): at 16 cameras it holds ~24 fps with **54 ms** end-to-end latency
  and ~11 GB RAM, where the naive one-process-per-camera path collapses to ~4 fps /
  ~14 GB. Detection-only delegation in v1 (face/pose still run per-camera); smooth
  aim at high camera counts still needs the predictive-tracking work to follow.
  Health is observable via `AUTOPTZ_MS_DIAG=1` (served detections/sec). (#139)
- **Phase-0 streaming/tracking instrumentation.** New per-source telemetry to
  diagnose the multi-stream perf cliff: an estimated frame-drop count (source vs
  delivered fps over a rolling window, since NDI's FrameSync never signals "no new
  frame"), a true end-to-end latency decomposition (capture age + command send +
  configured actuation estimate, surfaced in Camera Info ▸ Performance), and a
  latency-aware tracking evaluation harness. (#136)
- **NDI multi-camera scaling benchmark** (`tools/bench/scaling/`) — drives the real
  Supervisor over N independent NDI sources and reports delivered fps, steady-state
  drops, end-to-end latency, App/System CPU + RAM, **and detection-health**
  (served/sec) so a silently-empty pipeline can't pass as a win. (#139)
- **Streaming + tracking redesign research report** (`docs/research/`) — the
  verified root-cause analysis (NDI drops = consumer back-pressure > GIL; bounce =
  whole-pipeline dead time, not the NDI link) and a cross-platform redesign plan. (#135)

### Changed

- **Logs panel: colored levels + resizable columns.** Log rows are now colored by
  level and the title/columns are user-resizable. (#134)
- **Experimental Features: clearer Apply.** Applying a flag shows immediate "applied"
  feedback and prompts to restart the app so the change takes effect. (#134)
- **Per-process camera CPU accounting.** The status bar now accounts for spawned
  camera-process CPU instead of reporting only the parent (which made
  process-per-camera look misleadingly cheap). (#134)

### Fixed

- **Process-per-camera reliability.** A spawned camera child built its identity
  gallery from a pickled string path (`'str' has no attribute 'parent'` → no
  identity in children) — wrapped in `Path`; and the CoreML on-disk model cache made
  the CoreML provider fail to build in a spawned child — omit the cache under
  process-per-camera so children still use the accelerator. (#137)
- **Model-server teardown is signal/crash-safe.** Spawned model-server + per-camera
  worker processes no longer orphan (holding RAM/accelerator) when the app is killed
  by a signal or crash: each child runs a parent-death watchdog that exits when the
  app goes away, a SIGINT/SIGTERM handler routes through a clean quit with a
  hard-exit backstop, and detection shared-memory is unlinked on stop. (#139)

## [2.2.0-rc7] — 2026-06-28

> Pre-release for testing. Headline: the new **AutoPTZ Mark** visual benchmark
> graduates from a synthetic toy into a realistic, scene-driven demo — a bundled
> clip library (24/30/60 fps × 720p/1080p/4K) tagged by the AI it exercises,
> per-camera quality metrics with JSON/CSV export, a plain-language score rating,
> and a polished lifecycle (theme toggle, completion dialog, clean exit on every
> path). Also: an **Experimental Features** window for the `AUTOPTZ_*` flags, and
> a **sharded CI** that finally runs the native suite green on all three OSes.
> **Please validate on your machine** before this becomes stable 2.2.0.

### Added

- **AutoPTZ Mark — selectable scene library + capability scenes.** A pre-flight
  "Scene" picker over bundled real-people clips at 24/30/60 fps × 720p/1080p/4K;
  an on-demand transcode cache builds the native variant and the FPS/Resolution
  menus show only the combos a scene supports (tagging synthetic upscaled /
  interpolated ones). Scenes are tagged by the AI they exercise — Pedestrians /
  Crowd (tracking, re-ID), Cinematic People (Center-Stage), and a dedicated Faces
  scene (face recognition). Bundled clips are license-safe (OpenCV pedestrians
  BSD, Shibuya crossing CC-BY-SA, Tears of Steel CC-BY, Public-Domain White House
  faces; attributed in `NOTICE.md`).
- **AutoPTZ Mark — realistic quality metrics + CSV export.** Each run records
  per-camera time-to-acquire, total / longest lost duration, lost-event &
  re-acquire counts, ID-switch count, target-hold %, mean confidence, fps and
  dropped frames (engine-reported), plus ground-truth accuracy (miss-rate /
  ID-switch-rate / MOTP) on synthetic scenes. Results export to JSON **or CSV**.
- **AutoPTZ Mark — score rating + completion dialog.** The verdict shows a human
  rating — Needs work / Fair / Good / Great / Excellent — with a transparent
  reason (`score = cameras × (fps ÷ 30 target) × profile weight`). On finish a
  dialog offers **Return to AutoPTZ / Quit AutoPTZ / Open results / Save results**.
- **Experimental Features window (Help → "Experimental Features…").** A curated,
  persisted UI for the `AUTOPTZ_*` engine flags and new-camera tracking defaults
  (e.g. process-per-camera Path A), applied at startup. (#132)
- **AutoPTZ Mark 1.0.0 — polished, self-contained GUI benchmark (Help → "Run
  AutoPTZ Mark…").** A 3DMark-style mode rebuilt around an **in-process swap**: a
  confirm dialog explains it will suspend AutoPTZ, then the main window hides and a
  dedicated **AutoPTZ Mark** window takes over — no subprocess relaunch. The Mark
  window subclasses the main shell (reusing the camera wall, tiles, theme, and
  docks) but drives a **fully isolated** engine stack (its own temp-file
  `ConfigStore` + `EngineClient` + `Supervisor`, populated with ONLY fake
  clip / NDI cameras), so real cameras never appear and closing Mark never kills the
  app. It visibly ramps simulated cameras running the real detection →
  tracking → Center-Stage pipeline on the selected bundled clip, with
  a live ramp chart, a `MarkControlPanel` (live "sustaining N cams @ X fps" verdict
  + Stop + Exit Mark), a per-tile `MarkDetailsPanel` (resolution /
  fps / source / people / stage-ms), and an embedded logs panel. On exit you choose
  **Return to AutoPTZ** (resumes the app and restores the prior engine state) or
  **Quit**; the OS close button routes through Return and never silently quits.
  Version lives in a new **About AutoPTZ Mark** dialog (with a guide, FPS targets,
  and do/don't notes), not the title. Results are saved to `benchmarks/`. The
  existing headless `--benchmark` is unchanged; the old `--mark` subprocess flag is
  now a deprecated no-op.

### Fixed

- **AutoPTZ Mark theme toggle re-themes the whole window.** A `ThemeController` now
  runs on Mark's *isolated* client, so **View → Appearance** flips the entire shell
  (wall, tiles, docks, menus) during a run — not just the HUD widgets.
- **AutoPTZ Mark lifecycle / exit routing.** One idempotent, correctly-ordered
  teardown (pump → controller-wait → engine → logs) plus a `QApplication`
  `aboutToQuit` hook, so every exit path (red-X, Exit Mark, ⌘Q, Return, Quit)
  tears down cleanly and routes correctly; "closed unexpectedly" fires at most once.
- **Headless update-check / model-setup crashes + stray network call.** The startup
  auto-update check and model-setup prompt no longer run in offscreen/headless mode,
  and the update worker guards its result-emit against a torn-down window — fixing
  an intermittent CI crash and an unwanted network request.
- **AutoPTZ Mark blank tiles — the isolated engine now renders.** The Mark engine
  factory owned no frame source and the window bound its wall to the *main* app's
  `ShmFrameSource` (attached to the main engine's shared memory), so the Mark
  synthetic workers wrote frames nothing read — every tile stayed blank at 0 fps.
  `MarkEngineFactory` now owns its own `ShmFrameSource` and wires the isolated
  client's provider attach/detach to it (mirroring `app.py`), and the window binds
  its wall to that isolated source.

### Changed

- **AutoPTZ Mark sources are now the bundled clip + real NDI** (the synthetic
  "drawn people" source is **removed**; a legacy "synthetic" session normalises to
  clip). **NDI mode broadcasts the selected clip** at the chosen resolution/fps over
  real NDI, and the full profile **activates tracking + Center-Stage on every
  camera** — including newly-grown tiles. The benchmark target follows the clip's
  native fps.
- **CI runs the unit suite sharded per file, with crashed/failed files retried up to
  3×.** A single-process `pytest tests/` accumulated native state (Qt offscreen +
  torch + cv2 + AVFoundation + cyndilib) and crashed late on **every** OS; per-file
  isolation + retry makes the native suite reliably green on macOS / Windows / Linux.
- **AutoPTZ Mark ramps cameras one at a time (3DMark-style) instead of showing all
  N blank up front.** The wall starts at a single camera and grows as each ramp
  step sustains, via `MarkEngineFactory.add_next_camera()` (which spawns just the
  new worker on the running supervisor). The pre-flight now carries **resolution**
  (720p/1080p/4k → synthetic frame size) and **model** (auto/nano/small → detector
  tier), and the full profile **auto-tracks a seeded target per camera** so Center
  Stage visibly engages. The headless `--benchmark` path is unchanged.
- **AutoPTZ Mark UX overhaul — auto-start, simpler controls, friendlier pre-flight.**
  The Mark window now **auto-starts the ramp** on show (no Start button) and opens
  maximized so the wall + panels fit. `MarkControlPanel` is trimmed to a verdict
  line + **Stop** + **Exit Mark…** (the redundant Source/Cameras re-ask is gone —
  the pre-flight is the single source of truth). The menu bar keeps **View →
  Appearance** (theme) / UI Scale / Panels and **Help → About AutoPTZ Mark**, and
  hides the camera/engine-management menus. The right-click **tile context menu is
  disabled** in Mark so the demo viewer can't mutate the throwaway engine. The
  **pre-flight** is rewritten in plain language with **dropdowns** (Max cameras,
  Target FPS, Time per step, Resolution, Model) instead of spinboxes/jargon, and its
  **Start asks a confirm** ("This suspends AutoPTZ and runs the simulation.
  Continue?") before entering Mark.

## [2.2.0-rc6] — 2026-06-26

> Pre-release for testing. Headline: a **major multi-camera CPU reduction**
> (validated on real cameras at ~2.3×) plus colored logging and two camera-handling
> fixes, on top of the reliability/PTZ/install work from the rc5 line. **Please
> validate on your real cameras** and report back before this becomes stable 2.2.0.
> Known next step: with several cameras the engine is now CPU-light but still
> Python-GIL-bound on per-frame work (some inference frames are skipped) — a
> process-per-camera path and an on-device benchmark are in progress.

### Performance

- **Multi-camera CPU cut ~2.3× — the dominant cost was ONNX Runtime thread-pool
  spin-wait, not inference.** Profiling a live 4-camera session showed ORT worker
  threads *busy-spinning* between intermittent runs (detect every Nth frame,
  pose/face a few Hz) as the single largest CPU consumer. Spinning is now disabled
  on every model session, and the insightface (face) sessions — which bypassed the
  thread cap and ran cores-wide — are capped and de-spun too. Measured on an M4 Pro
  with 4 real cameras and all services on: **~930% → ~411% CPU (≈66% → ≈29% of the
  machine)**, and the second-to-second CPU *bursts* are gone.
- **CPU/BLAS thread pools are bounded to the per-camera budget** (OMP / OpenBLAS /
  MKL / NumExpr / torch), so several camera workers no longer oversubscribe the CPU.

### Added

- **Colored logging.** The console colors each level (info green, warning yellow,
  errors bold red) and gives every camera a stable color so multi-camera output is
  easy to scan; the in-app Logs panel tints messages per-camera too. Auto-disables
  when output is piped/redirected (honors `NO_COLOR`).
- **Synthetic camera source** (`source type: synthetic`) for headless multi-camera
  testing with no physical camera or OS camera permission, plus `AUTOPTZ_DB_PATH`
  (isolated profile) and `AUTOPTZ_SKIP_CAMERA_PREFLIGHT` (start the engine with no
  local camera, for NDI/RTSP/synthetic or headless runs).
- **Unified "Tracking Speed" preset** (Calm / Normal / Fast / Sport) with a
  nonlinear dead-band for steadier framing.
- **Center Stage** gained multi-person **group framing** (auto-widens to keep
  everyone in shot), shot-size-aware headroom and subtle lead-room, plus a
  dead-zone hold, calmer zoom, sharper upscale, and a 30 fps virtual-camera output.
- **Off-thread PTZ command pump** (opt-in via `AUTOPTZ_PTZ_PUMP`) that emits motion
  at a fixed rate off the inference hot path, with a stop-on-loss heartbeat.
- **OpenVINO is auto-selected for Intel CPU / iGPU / Arc** systems at install.

### Changed

- **Torch-free default install.** The heavy tracking (boxmot) and export
  (ultralytics) stacks are now opt-in extras (`--with-tracking` / `--with-export`
  / `--full`); the default install is leaner.

### Fixed

- **USB cameras are identified by their stable device id, not the volatile
  `usb://<index>`** — fixes enabling/disabling or deleting the *wrong* camera after
  the USB enumeration order shifts.
- **Center Stage now zooms in on far subjects** instead of leaving a distant person
  small in frame (the minimum-crop floor is now per-framing).
- **PTZ stop-on-loss:** an ONVIF dead-man's-switch timeout and a VISCA
  halt-on-reconnect stop a runaway pan when the target/transport drops.
- **Crash-safe worker threads** — a failed capture/inference thread is surfaced and
  auto-restarted instead of dying silently, and hot-path errors are visible.
- **Honest precision reporting** per execution provider / host (no more misleading
  "fp16" where the host runs fp32).
- Accelerator auto-selection is deterministic from detected host info (fixes a
  Linux-only CI failure).

### Security

- **The updater verifies the downloaded installer (SHA-256) over a pinned-TLS
  connection before launching it.**

## [2.2.0-rc5] — 2026-06-25

> Pre-release for testing — PTZ tracking responsiveness + USB-PTZ and updater fixes.

### Added

- **Auto-detect USB (VISCA-over-serial) PTZ cameras** with a configurable baud rate,
  so a UVC camera with a companion VISCA serial port is driven without manual setup.
- **Dynamic, error-proportional catch-up tracking speed** — the controller speeds up
  to close a large framing error and eases off as it closes, for snappier yet stable
  following.

### Fixed

- Update flow: distinct check states, a loading indicator, and Intel-Mac TLS +
  architecture safety.

## [2.2.0-rc4] — 2026-06-25

> Pre-release for testing — fixes the three issues reported on rc3 (safe-zone
> centering, PTZ pan jitter, and Windows face-recognition diagnosability +
> offline model bundling). **Please validate on your real cameras** — especially
> physical-PTZ panning and Windows face enrollment — and report back before this
> becomes the stable 2.2.0.

### Fixed

- **Safe zone now centers the subject (was: froze them at the oval edge).** The
  PTZ controller's framing setpoint is the safe-zone **center**, not the frame
  center: a subject inside the zone is now gently eased toward the middle (Center
  Stage-style) instead of being held wherever they happened to enter the oval. A
  **frame-edge guard** keeps a wide zone from ever stranding the subject at the
  screen edge, and a configured **square** zone now respects its corners (the
  `Roundness` control) instead of always behaving like an ellipse.
- **Smoother PTZ tracking while the camera pans.** Ego-motion compensation is now
  window-matched, so the controller no longer injects the camera's own pan speed
  into its feed-forward on the frames between ego measurements (the main cause of
  hunting). A brief target loss now resumes from the pre-loss speed instead of
  cold-restarting the motion ramp (the "find" lurch). Note: this fixes the
  control-loop side of the jitter; a detector/tracker dropping the box during very
  fast pans is a separate item still under investigation.
- **Windows face recognition failures are now diagnosable, and the model can ship
  offline.** A failed insightface/model load no longer fails silently — the
  Services panel reports the real reason (and "model not downloaded" when the
  `buffalo_l` weights are absent) instead of a misleading "ok". The face pack is
  now provisioned via `python -m tools.fetch_models` and bundled into installers,
  so a fresh **offline** machine can enroll faces. (If face recognition is failing
  for a non-network reason — e.g. a dependency/ABI break — the Services panel now
  surfaces it so it can be fixed directly.)

## [2.2.0-rc3] — 2026-06-24

> Pre-release for testing — adds **Center Stage** software auto-framing on top of
> the rc2 CPU-performance and tracking work. Please validate on your real cameras
> and report back before this becomes the stable 2.2.0.

### Added

- **Center Stage** — software auto-framing (digital PTZ) for cameras without
  motorised PTZ: a single **Center Stage** toggle in the PTZ panel digitally
  crops, zooms, and pans to keep the selected target framed — a head-and-shoulders
  shot that follows them and holds steady through normal track re-association
  instead of snapping back to the full frame. Set how tightly it frames with the
  **Framing** dropdown (Face / Head & shoulders / Upper body / Full body), live.
  An optional **Virtual camera output** publishes the framed crop to Zoom/OBS
  (needs a system virtual-camera driver) and disconnects cleanly when turned off.
  The raw PTZ transport selector now lives under PTZ → Advanced, since most users
  use Center Stage or the auto-probe.

### Changed

- **Less CPU oversubscription from OpenCV** — OpenCV's internal thread pool
  (resize/letterbox and the per-frame ego-motion optical flow) is now capped to
  the same per-camera budget as the ONNX Runtime sessions instead of defaulting
  to every core. On Linux/Windows the exact count is honoured; on macOS's GCD
  OpenCV backend (which ignores a positive count) the cap forces single-threaded
  only under heavy multi-camera load.
- **ReID runs on the GPU** — OSNet appearance ReID now uses the Apple GPU (`mps`)
  or CUDA when available instead of always the CPU, cutting the per-frame
  appearance cost (and the GIL stall it caused on Macs). Set
  `AUTOPTZ_REID_DEVICE=cpu` to force the previous behaviour.
- **Verify/force the CoreML GPU path** — `AUTOPTZ_COREML_UNITS`
  (`ALL` / `CPUAndGPU` / `CPUOnly`) lets Intel + AMD Macs (e.g. iMac Pro Xeon +
  Vega 56) check whether CoreML is actually using the discrete GPU or silently
  falling back to the CPU: run `--bench` with `CPUOnly` and again with `ALL` and
  compare. Defaults to `ALL`.

### Fixed

- **Named-target tracking no longer drifts to the wrong person** — a target
  selected by identity (name), once lost, could be re-bound by appearance ReID to
  the next visually-similar person, then any track. It now re-binds only to a
  face-confirmed match of the *same* identity; otherwise it keeps searching.
- **The camera no longer chases an occluded subject** — when the target is
  suddenly covered, its box collapses to the visible part (e.g. the legs); the
  drive loop now coasts on a sudden box-height collapse instead of following the
  shrinking box down, and resumes when the subject reappears at full size.

### Removed

- Removed the per-camera **"Confirm with face recognition"** toggle
  (`tracking.face_confirm`). It was never wired to engine behaviour — face
  recognition is controlled by the global **Face recognition** module switch
  (Services) — so the checkbox only persisted and displayed itself. Existing
  configs that still carry the key load fine (it is ignored).

### Internal

- Consolidated the `AUTOPTZ_UNIFIED_POSE` env flag into a single resolver
  (`autoptz.engine.runtime.flags.env_unified_pose`); the inference pool and the
  worker stacks now share one source of truth instead of two duplicate readers.

## [2.2.0-rc2] — 2026-06-24

> Pre-release for testing — builds on rc1 with CPU-performance, tracking, and
> diagnostics work. Please validate on your real cameras and report back before
> this becomes the stable 2.2.0.

### Added

- **Live GPU-acceleration verdict in the Services panel** — the detector row now
  shows whether your GPU/accelerator is actually beating the CPU (e.g. *CoreML ·
  1.24× CPU (accelerated)*), measured once in the background at startup.
- **OpenVINO auto-install for Intel** — `tools/install.py` now auto-selects the
  OpenVINO ONNX Runtime wheel on Intel CPU/iGPU Linux machines (faster than the
  stock CPU provider).
- **Opt-in fused target-association** — a new `TargetAssociator` fuses motion,
  ReID, pose, and identity into one confidence-scored keep/switch/hold decision
  with explicit anti-ID-switch hysteresis. **Off by default**
  (`tracking.use_target_associator`); enable it to try the new logic and report back.
- **Batched detector inference** primitive (`detect_batch`) — foundation for a
  future multi-camera GPU batching path.

### Changed

- **Lower CPU usage and fewer CPU spikes with all subservices running** — face,
  ReID, and pose no longer fire on the same tick (phase-staggered), and their
  cadence eases off automatically when the machine is over its frame budget.
- **CoreML compile-cache** — the CoreML model compiles once per machine and is
  cached, cutting cold-start and per-camera warmup on Apple Silicon and Intel Macs.
- **Lighter preview path** — the camera-tile preview is capped at ~20 fps (it's a
  monitoring view), saving a per-frame resize on higher-fps sources.
- **Scene-adaptive ReID** — the recovery match threshold tightens automatically
  when people in frame look alike (reducing wrong re-locks); it never loosens
  below your configured value.

### Fixed

- CI test reliability: deflaked the macOS app-memory test, the Qt widget-smoke
  subprocess tests, and the ReID-throttle test.

## [2.2.0-rc1] — 2026-06-24

> Pre-release for testing — please validate on your real cameras and report back
> before this becomes the stable 2.2.0.

### Added

- **GPU acceleration check (`--bench`)** — run `python -m autoptz --bench` to see
  whether your GPU/accelerator is actually faster than the CPU, with a plain verdict
  (*accelerated* / *no-benefit* / *cpu-only*). It times the auto-selected execution
  provider (CoreML, CUDA/TensorRT, DirectML, OpenVINO) against a CPU baseline, so you
  can tell when, e.g., CoreML on an Intel Mac is silently running on the CPU.
- **CoreML compile-cache** — the CoreML model is compiled once per machine and cached,
  cutting cold-start on Apple Silicon and Intel Macs (and per-camera warmup when
  running several cameras).
- **Inference-hang watchdog** — if detection inference stalls, the camera now holds
  position and shows a *degraded — inference stalled* status instead of driving the
  PTZ toward a frozen target; it recovers automatically when inference resumes.
- **Automatic camera recovery** — if a camera's processing thread crashes, the engine
  detects it and restarts that camera automatically (with backoff) instead of letting
  it go silently dark.
- **PTZ auto-reconnect** — VISCA over IP and USB now reconnect automatically after a
  network blip or a USB re-enumeration, instead of staying dead until you restart.

### Fixed

- CI reliability: deflaked the macOS app-memory test and the Qt widget-smoke subprocess
  tests so continuous integration is no longer intermittently red.

## [2.1.0] — 2026-06-23

### Added

- **Models ship inside the installer** — the detector tiers (Fast / Balanced /
  Accurate) and the pose model are now bundled with the app, so detection and
  pose work on first launch with **no download, network, or setup**. They appear
  in the Model Manager as *Included* and can't be removed.
- **Model Manager** (Engine → Models) — review every AutoPTZ-managed model with
  per-row status, download or remove the ones you want, pick the active detector
  tier (un-downloaded tiers are greyed out), with live download progress.
- **Seamless in-app updates** — the updater shows a **download progress bar**, and
  on Windows installs with **no setup wizard** (just a progress window) then
  **relaunches AutoPTZ automatically**, the closest to a "it just updated"
  experience.
- **Copy selected log lines** — select a range of rows in the Logs panel and copy
  just those with `Ctrl`/`Cmd`+`C` or right-click → *Copy Selected*; the toolbar
  button is now *Copy All*.
- **Quick-collapse side panels** — hide/show the left (Properties) and right
  (Camera Info / People / Services) panels from the View menu, the status-bar
  ◧ / ◨ buttons, or `Ctrl+Alt+[` / `Ctrl+Alt+]`.
- **Startup banner** — a progress banner steps through engine/camera startup.
- **Signed + notarized macOS builds** — opt-in locally via `MACOS_SIGN_IDENTITY`
  (and notary credentials), and automatic in the release workflow once the signing
  secrets are configured; unsigned otherwise.
- **Inference EP is shown again** — the status bar and Camera Info display the
  active execution provider (CoreML / DirectML / CPU …); it was previously blank
  on every platform because the value was never populated from telemetry.
- **Module state badges** — each Services module shows an **ON / OFF /
  UNAVAILABLE** badge (the bare checkbox was too easy to misread), with an
  **Enable all** reset.
- **Low-latency manual PTZ** — joystick/D-pad nudges apply on the capture thread
  instead of waiting for the next inference pass, so manual moves feel immediate.
- **Opt-in acceleration-aware PTZ lead** — `predict_accel_gain` (default off, in
  PTZ tuning) anticipates a subject *starting or stopping* for sharper following.

### Changed

- **Module switches persist and skip loading when off** — Detection / Tracking /
  Face / Pose / ReID choices are remembered across launches, and a disabled
  module's model is **never built at startup**, so turning one off genuinely
  reclaims its CPU and memory instead of resetting to all-on every launch.
- **Auto detector tier always works** — Auto is never greyed out or shown as "not
  downloaded" (it uses the bundled Fast model and auto-upgrades to a heavier tier
  once you download one), with clearer labels; if a selected heavier tier's file
  goes missing at runtime the engine falls back to the bundled default instead of
  going silent.
- **Lighter preview path** — the live video repaints with the cheap transform
  (smoothing/anti-aliasing only on HUD overlays), the preview converter does one
  fewer full-frame copy per frame (`Format_BGR888`), and ORT reserves a core for
  the capture/UI threads.
- **NDI cameras decode lighter on the CPU** — the receiver now requests the
  source's native format (usually 8-bit UYVY) instead of asking the NDI SDK to
  convert every frame to BGRA, so AutoPTZ does a single YUV→BGR pass instead of
  the SDK's conversion *plus* an alpha strip. The frame reader dispatches on the
  actual format (UYVY/UYVA/NV12/I420/YV12/BGRA/RGBA…) and falls back to the old
  universal BGRA path automatically for the rare 16-bit sources. Set
  `AUTOPTZ_NDI_COLOR_FORMAT=bgra` to force the previous behaviour.
- **Idle preview costs almost nothing** — each camera tile now repaints only when
  a new frame arrives or its state changes, instead of on every timer tick. On an
  Apple-Silicon Mac an idle / no-signal tile dropped from ~12% CPU to ~2–3%; live
  streams still update every frame.
- **Stalled cameras stop spinning the CPU** — when a source goes offline or
  returns no frames, the capture loop backs its retry off (up to 0.5 s) instead of
  polling at ~100 Hz, while a manual PTZ command still wakes it instantly so the
  joystick stays responsive during a reconnect.
- **Tracking-off cameras spin up less work** — the inference loop ran camera
  ego-motion (per-frame optical flow) and woke the appearance thread on *every*
  frame even with nothing to track. Both are now gated on what's actually on
  (ego-motion only while tracking, appearance only with Face/ReID on), so a camera
  with services off no longer burns a chunk of a core computing values nothing
  reads. Measured on a synthetic 1080p60 source with services off, the worker's
  idle CPU dropped from ~47% to ~29% of one core, with no change to follow
  behaviour.
- **Experimental: process-per-camera mode** (`AUTOPTZ_PROCESS_PER_CAMERA=1`, off by
  default) — runs each camera in its own OS process for true multi-core
  parallelism (GIL bypass) under many cameras, instead of threads in the UI
  process. Frames already cross via shared memory; commands/telemetry/identity
  cross via process queues. Each process loads its own models, so it trades RAM
  for parallelism — hence opt-in. Marked experimental: the plumbing is tested, but
  the throughput/RAM/real-camera behaviour wants validation on a multi-camera rig.
- **Face recognition uses far less memory** — it now runs on CPU and loads only
  the two models AutoPTZ uses (SCRFD detection + ArcFace embedding) instead of the
  full insightface pack on CoreML. Measured on macOS, AutoPTZ's real memory for two
  live cameras with all AI on dropped from ~1.1 GB to ~440 MB. Face runs only a few
  Hz on one target, so CPU costs nothing perceptible.

- **Torch-free model acquisition** — when a model isn't bundled, AutoPTZ downloads
  a prebuilt ONNX from the project's `models-v1` release instead of exporting via
  ultralytics. ultralytics is now a source-only fallback and is no longer shipped
  in installers (smaller builds; fixes the "ultralytics not installed" failure on
  packaged Windows/macOS/Linux).
- **Disabling a subsystem frees its model** — turning off Detection / Face / Pose /
  ReID (or removing a model) now unloads the in-memory session and reclaims its
  memory, instead of leaving it running until a restart.
- **The detector is the foundation** — face/pose/ReID and tracking are gated on a
  present detector model (greyed with a clear reason when it's missing), and a
  missing model degrades to live preview instead of silently still drawing boxes.
- Services panel: compact, higher-contrast model summary + read-only active tier.
- Model Manager dialog: flat list rows, dynamic tier enable/disable, bigger window.
- Detector-tier UI labels simplified to **Auto / Fast / Balanced / Accurate**.
- Menu bar consolidated from six top-level menus to four — Panels and Layouts moved
  under **View**; update controls grouped under **Help → Updates** (with a new
  startup auto-check toggle).
- Removed the unused per-camera `model_tier` and the redundant `aim_region` config
  fields; the worker reads the unified `framing` control directly.

### Fixed

- **Windows updates are visible and relaunch the app** — the silent install used
  `/VERYSILENT` (no window at all) and the installer's launch step was flagged
  `skipifsilent`, so an in-app update showed no installer/progress *and* never
  reopened AutoPTZ — you couldn't tell it had finished. It now installs with
  `/SILENT` (a progress window, still no wizard) and the installer relaunches
  AutoPTZ itself when done.
- **UI no longer hangs while cameras launch** — service probes use `find_spec`
  instead of importing boxmot/torch on the GUI thread, worker startup runs off the
  GUI thread (no lock held during camera open), and the detector never silently
  downloads/exports on the inference thread.
- **Detection/ReID stop when you delete models or disable them** — the shared
  inference sessions are released, so boxes stop being drawn and ReID stops; a
  re-downloaded model resumes automatically.
- Enabling Detection no longer triggers a surprise model download when automatic
  downloads are off.
- Linux CI no longer fails when a native library aborts at interpreter shutdown
  after the tests have already passed.
- **Deleting and downloading models works on Windows** — model files are no longer
  held open by onnxruntime when you remove or re-download them (the engine releases
  its sessions first, then mutates the cache, with a short retry for transient
  antivirus/handle locks). This previously failed on Windows while working on
  macOS/Linux, because only Windows refuses to delete an open file.
- **Pose "downloaded but not working" now explains itself** — a pose model that's
  present but whose runtime session fails to load is reported with the concrete
  reason (and a bundled pose model is recognized), instead of silently producing
  no keypoints.
- **USB camera menu stays current** — the device list refreshes in the background
  so a plugged/unplugged camera appears the first time you open the menu, and each
  row's checkmark now reflects the live camera list (it read a stale scan cache, so
  it lagged when toggling and could show cameras checked with none on the wall).
- **Accurate camera-permission message when running from source** (macOS) — a
  source run can't trigger the camera consent prompt (the bare Python binary has no
  usage entitlement; macOS attributes camera use to the launching terminal), so the
  message now says to grant the terminal or use the packaged app, instead of the
  misleading "denied" that only applies to the packaged build.
- **"App Mem" now reflects real memory** (macOS) — the status bar reported RSS,
  which counts memory-mapped model/framework files that are clean and reclaimable
  and inflated the figure ~3× (it looked like AutoPTZ was eating gigabytes it
  wasn't). It now reports `phys_footprint` — the same number Activity Monitor's
  "Memory" column shows — falling back to RSS off-macOS.
- **Selecting log lines is visible again** — selected rows in the Logs panel had no
  highlight (a per-item style was overriding the selection colour), so "select rows
  → Copy Selected" looked broken; selected rows now highlight properly.
- **Smoother Properties section expand/collapse** — the collapsible sections no
  longer stutter mid-motion or pop at the start/end: the content is pinned to one
  exact height per frame and animated to its true measured size.

### Dependencies

- onnxruntime 1.20.1 → 1.24.1 (required to load the IR v13 models onnx 1.21 writes),
  onnx 1.17.0 → 1.21.0, pytest 8.3.5 → 9.0.3, Pillow 11.2.1 → 12.2.0,
  msgpack 1.1.0 → 1.2.1.
- Installers no longer bundle `ultralytics` (and the `matplotlib`/`pandas` it
  dragged in); models are bundled or downloaded prebuilt instead.

## [2.0.0] — 2026-06-21

First stable release of the v2 architecture: a native Qt Widgets app with a
multi-threaded, multi-camera real-time tracking engine.

### Added

- **Multi-camera engine** — one threaded worker per camera (capture + inference
  threads), supervised, with shared-memory preview and typed command/telemetry.
- **Vision pipeline** — YOLO11 person detection (ONNX Runtime), BoT-SORT/ByteTrack
  tracking with an IoU fallback, OSNet appearance ReID re-acquisition, YOLO11
  pose, and face-recognition identity binding.
- **PTZ control** — motion prediction, one-euro smoothing, PD + velocity
  feed-forward, adjustable framing safe-zone, auto-zoom, and loss recovery, over
  VISCA-USB, VISCA-IP, ONVIF, and NDI backends.
- **Cross-platform acceleration** — automatic execution-provider selection with
  per-EP tuning: CoreML MLProgram (Apple ANE/GPU incl. AMD on Intel Macs),
  TensorRT FP16 + persistent engine cache, CUDA, DirectML, OpenVINO, CPU; full
  graph optimization and CPU-oversubscription-aware thread capping. Optional
  `gpu-nvidia` / `gpu-directml` / `openvino` requirement sets. Opt-in INT8
  detector quantization and drop-in RT-DETR support.
- **In-app updates** — checks GitHub Releases on startup and via
  **Help → Updates**; when a newer build exists it can download the matching OS
  asset and launch the installer. Stable releases by default, with an opt-in for
  pre-releases (beta/RC) and a skip-this-version option.
- **Installers** — macOS `.dmg`, Windows Inno Setup `.exe`, Linux AppImage, built
  and published by a tag-triggered release workflow.
- **Tooling** — `tools/bench/ep_compare.py` (per-EP latency) and `track_clip.py`
  (pipeline + ID-stability metrics); `packaging/make_icons.py`.

### Changed

- UI rebuilt as native Qt Widgets (PySide6), replacing the QML interface.
- Single source of truth for the version (`autoptz.__version__`); `pyproject.toml`
  and the UI read it dynamically.
- Documentation rewritten from scratch (README + `docs/` + CONTRIBUTING).

### Removed

- All config schema-migration and legacy-value compatibility code — 2.0.0 starts
  from a clean config schema (delete any old app-data database).

### Developer

- Repo-wide `ruff` lint + format; CI on macOS/Windows/Linux with a strict mypy
  gate on the typed core; pre-commit hooks.
- The four largest modules split into focused submodules:
  `camera_worker` → `engine/worker/{frame_source,stacks}`, `engine_client` →
  `ui/list_models`, `camera_tile` → `ui/widgets/tile_helpers`, `properties_panel`
  → `ui/widgets/properties_helpers`.

[2.0.0]: https://github.com/AutoPTZ/autoptz/releases/tag/v2.0.0
