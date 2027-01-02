# Configuration

Settings live in a per-user SQLite database in the platform app-data dir
(`~/Library/Application Support/AutoPTZ` on macOS, `%APPDATA%\AutoPTZ` on Windows,
`~/.config/AutoPTZ` on Linux). Per-camera settings (source, tracking, PTZ) are edited
in the **Properties** panel; app-wide settings (hardware/EP and the shared detector
model) are in the **Services** panel. This page documents what each knob does.
Saved camera settings override the defaults below.

## Source

| Setting | Default | Notes |
| --- | --- | --- |
| `type` | `usb` | `usb`, `rtsp`, `onvif`, or `ndi`. |
| `address` | — | USB index, RTSP/ONVIF URL, or NDI name. |
| `fps` | `30` | Target capture rate; cap it to what the camera + accelerator sustain. |

## Tracking & detection

| Setting | Default | Notes |
| --- | --- | --- |
| `tracker` | `botsort` | `botsort`, `deepocsort`, or `bytetrack` (falls back to a built-in IoU tracker if boxmot is absent). |
| `tracking_mode` | `stable` | `stable` holds the target through occlusions via appearance ReID; `responsive` follows the freshest track with less delay. |
| `detect_interval` | `1` | Run detection every N frames; the tracker interpolates in between. Higher = cheaper. |
| `quality_floor` | `auto` | **Scan rate**. Auto adapts to load, High follows the configured interval, Balanced scans at most every second frame and Low every third. See [Camera Info](live-cameras.md). |
| `reid_threshold_hi` / `lo` | `0.60` / `0.35` | Hysteresis for appearance re-acquisition (enter / maintain lock). |
| `coast_window_ms` | `300` | How long a lost track is coasted before it's dropped. |
| `framing` | `upper_body` | The single "shot composition" control. Sets the vertical aim point and (mirrored into `zoom_framing`) the auto-zoom tightness: `face`, `head_shoulders`, `upper_body`, `full_body`. |
| `aim_body_mode` | `torso` | `torso` ignores arms/limbs (steadier aim); `full_silhouette` uses the whole box. |
| `min_detection_size_frac` | `0.05` | Drop people smaller than this fraction of frame height (ignore distant specks). |
| `face_confirm` | `false` | Require a face match before binding a target. |

## PTZ control

| Setting | Default | Notes |
| --- | --- | --- |
| `max_pan_speed` / `max_tilt_speed` / `max_zoom_speed` | `0.7` / `0.7` / `0.3` | Internal per-axis ceilings (0–1). Normal users do not tune tracking speed; the controller adapts speed from target error, velocity, and measured latency. |
| `kp` / `kd` / `kv` | `0.6` / `0.05` / `0.1` | Proportional, derivative, and velocity feed-forward gains. |
| `lead_time_s` | `0.15` | Motion prediction: project the aim point forward by this much using measured velocity. |
| `aim_smoothing` | `0.5` | 0 = snappiest, 1 = smoothest (maps to the one-euro filter cutoff). |
| `safe_zone_enabled` | `true` | Hold inside zone. While the target stays inside it, PTZ holds still to avoid jitter-driven bobbing. |
| `safe_zone_x/y/w/h` | centred, `0.15`×`0.22` | Motor zone centre and half-extents relative to the half-frame. The inspector displays total width and height as percentages. |
| `safe_zone_roundness` | `1.0` | Shared shape for motor and crop holds. The default is an oval. |
| `deadzone_x` / `deadzone_y` | `0.05` | Per-axis circular deadzone (used when the safe zone is off). |
| `auto_zoom` | `false` | Optional motorized zoom in Properties → Framing + PTZ. Keep it off for fixed optical zoom. |
| `visca_transport` | `tcp` | Traditional VISCA IP (`visca_ip`). Raw TCP or UDP, default port 52381. |
| `direct_transport` | `tcp` | Direct VISCA IP (`visca_direct`). Raw TCP or UDP, default port 5678. Older profiles stay on TCP. No position queries or software limits. |
| `hybrid_framing` | `false` | Combine a moving digital crop with a motor. The source stays full size for detection. |
| `motor_backend` | `auto` | Motor choice remembered while Auto Crop alone is active. |
| `framing_guide` | `false` | Fixed shot pointer and headroom guide on the monitor. |
| `show_movement_zones` | `false` | Optional motor and crop outlines, independent of the shot guide. |
| `shot_x` | `0.5` | Position of a single subject from the left edge, 0.2 to 0.8. |
| `head_framing` / `headroom` | `false` / `0.11` | Place the top of the subject box at the selected margin. |
| `shot_height` | `0` | Vertical placement of the tracked point in the crop. Zero follows the framing preset. |
| `crop_zone_w/h` | `0.08` × `0.08` | Digital quiet area, relative to the crop size. |
| `digital_auto_zoom` | `true` | Switch between adaptive crop size and a fixed scale. |
| `digital_max_zoom` | `0` | Maximum digital magnification, or the exact zoom with automatic adjustment off. New cameras start at 2×, known fixed Mac cameras at 1.5×. Legacy zero uses the selected shot and 1× leaves no room to pan at the same aspect ratio. |
| `zoom_framing` | `upper_body` | Auto-zoom target height: `face`, `head_shoulders`, `upper_body`, `full_body`, or `wide`. Mirrors `framing`; `wide` is the one extra (looser) option. |
| `group_framing` | `false` | Per-camera checkbox in **Properties → Framing + PTZ** (next to Auto Crop): with several people in view and no locked target, frame the whole group instead of one subject. Applies to BOTH Auto Crop and physical PTZ (they share one framing-target selector). Locking a person always overrides it. |
| `ndi_out` | `false` | Publish the framed feed as an **NDI network source** (Properties → Outputs) so any computer on the LAN can receive it with a free NDI receiver (OBS, vMix, NDI Tools). Advertised as `<host> (AutoPTZ <camera name>)`; override the name with `ndi_output_name`. Reuses the NDI SDK already shipped for input — no extra dependency. Recommended for using the feed on OTHER computers. |
| `ndi_output_name` | `""` | Optional override for the NDI source name (empty → `AutoPTZ <camera name>`). |
| `native_camera_out` | `false` | Create one [local webcam](mac-webcams.md) for this source or use its assigned Unity Capture filter on Windows. |
| `unity_device` | `""` | Exact installed Windows Unity Capture device name. Use a different device for each source. |
| `browser_out` | `false` | Share a local browser link. Properties generates a private `browser_key` on first enable. Keep it out of logs. |
| `vcam_out` | `false` | Use one shared OBS virtual camera on Mac or Windows, or an existing Linux loopback. Switching sources transfers this output. |
| `loss_zoom_out` / `reacquire_window_s` | `0.0` / `4.0` | Loss defaults to hold/stop. Zoom-out search is Labs-only until tracking is stable. |
| `soft_limits` | none | Optional tracking limits applied after inversion. Tracking holds movement when required position feedback is unavailable. These limits do not cover manual control or presets. |

## Hardware

| Setting | Default | Notes |
| --- | --- | --- |
| `force_ep` | auto | Pin an execution provider (e.g. `CoreMLExecutionProvider`); falls back to auto if unavailable. |
| `precision` | `auto` | `auto`/`fp32`/`fp16`/`int8`. Accelerator EPs use FP16 unless forced to fp32; CPU is always fp32; `int8` runs a quantized detector (see [Performance](performance.md)). |
| `detector_model_tier` | `auto` | Detector model shared by all cameras (Services panel). `auto` picks Fast (YOLO11n); `fast`/`balanced`/`medium` map to YOLO11n/s/m — bigger detects better but costs more. Shown in the UI as Auto / Fast / Balanced / Accurate. |
| `max_workers` | `4` | Parallel camera workers (also informs the per-worker thread cap). |
| `intra_op_threads` | auto | Override ORT intra-op threads per worker (auto = cores ÷ cameras). |

See [Performance](performance.md) for how these interact with your accelerator.

## Environment overrides

| Variable | Effect |
| --- | --- |
| `AUTOPTZ_MODEL_PATH` | Use this detector ONNX verbatim (skip download/export). |
| `AUTOPTZ_MODEL_URL` / `AUTOPTZ_MODEL_URL_<STEM>` | Mirror to fetch a prebuilt ONNX (air-gapped/offline). |
| `AUTOPTZ_NO_MODEL_EXPORT` | Disable Ultralytics/Torch ONNX export fallback; useful for CI and locked-down installs. |
| `AUTOPTZ_POSE_MODEL_PATH` | Use this pose ONNX verbatim. |
| `AUTOPTZ_FORCE_EP` / `AUTOPTZ_PRECISION` / `AUTOPTZ_ORT_INTRA_THREADS` | Hardware prefs (set automatically from config by the supervisor). |
| `AUTOPTZ_UPDATE_REPO` | Override the GitHub repo the updater checks. |

The full `AUTOPTZ_*` flag surface — including the experimental flags managed by
**Help → Experimental Features…** — is documented in [flags.md](flags.md).

## Engine autostart

The engine's on/off state is remembered across launches (default **on**), so the
app comes back up the way you left it. Pressing **Stop** and quitting keeps it off
next launch; leaving it running keeps it on. Running **Help → Run AutoPTZ Mark**
suspends the engine for the benchmark and restores your pre-Mark state on return —
and quitting from inside Mark preserves that pre-Mark state too, so a Mark run
never leaves the engine off on the next launch.
