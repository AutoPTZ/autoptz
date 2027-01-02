# Troubleshooting

## VISCA motor is idle or moves inconsistently

Check **Camera Info → Control** and confirm the address and motor port match the camera. Direct and Traditional both use raw IP commands. USB requires a serial endpoint. Pause tracking before changing the connection. If Direct misses movement, try Traditional with the same host, port and transport. For software limits, use Traditional and verify position replies. A UDP status alone cannot confirm a camera is receiving commands. See [motor setup](live-cameras.md#choosing-motor-control).

## Diagnostics

Start with **Camera Info** for capture, tracking and output rates. Open **Logs** for recent warnings. To also see messages in a terminal, run

```bash
python -m autoptz --log-level INFO
```

## OBS shows black or slow video

1. Open **Clean preview**. If it is black, check the source and **Capture fps** before changing outputs.
2. For **Create webcam**, open the matching **Video Capture Device** in OBS. **Waiting for a reader** is normal until an app opens that device. Compare **Sending** with the input rate. OBS's canvas rate can be high while a source repeats frames.
3. After a Mac extension update, reopen OBS. For a browser link, use a **Browser** source and refresh it. Copy the current URL if the port changed. See [output choices](live-cameras.md#sending-video-to-obs).

## Memory or storage keeps growing

Compare the same cameras, models and viewers after warm-up. On macOS, record physical footprint and resident size separately. In a source checkout, use the [minimized test](research/live-hardware.md#five-webcams-in-obs) with a fixed duration. Check the app data directory, temporary database and any enabled telemetry files independently. Include elapsed time, model and camera count when reporting growth. Remove camera addresses, private links and credentials from logs before sharing.

## No detection boxes / "live-preview-only"

The detector model couldn't be loaded. The log says why. Common causes:

- **Missing detector** — open **Services → Manage Models** and install Fast. Check the active filename in Camera Info. A missing selected tier can fall back to Fast. For offline use, prepare the files in advance with `python -m tools.fetch_models`, or set `AUTOPTZ_MODEL_PATH` to an
  existing ONNX, or `AUTOPTZ_MODEL_URL` to a mirror.
- **`onnxruntime`/`cv2` missing** — you installed `requirements/ui.txt` only.
  Run `python tools/install.py --editable`.

Tracking still works once a model is present; boxmot is optional (the tracker
falls back to a built-in IoU tracker).

## No face boxes / face enrollment does nothing

Face recognition is optional, but when enabled the Services panel should show
where the InsightFace `buffalo_l` pack is being loaded from. If it reports a
missing model path, open **Services → Manage Models** and click **Download** on the
"Face recognition pack" row (or, headlessly / for offline installers, run
`python -m tools.fetch_models`).

Packaged builds bundle the pack under `autoptz/models/insightface`. Source/dev
runs can also set `INSIGHTFACE_HOME` to a directory containing
`models/buffalo_l/*.onnx`. The Model Manager can **remove** the pack only when it
lives in the AutoPTZ app-data cache — a bundled or `~/.insightface` copy is never
deleted. Manual click-to-track still works without face recognition.

## Running on CPU when a GPU is present

`make_session` logs the requested vs actual EP and any downgrade. Usual fixes:

- You have the wrong `onnxruntime` wheel. Only one can be installed — see
  [Installation](installation.md) and reinstall the right accelerator wheel.
- **NVIDIA** — the CUDA EP needs CUDA 12.x + cuDNN 9.x; the TensorRT EP needs
  TensorRT 10.x on the machine.
- Force/inspect with `AUTOPTZ_FORCE_EP=...` and confirm in **Camera Info**.

## First TensorRT launch is slow

TensorRT builds an engine on first run (can take minutes). It's cached
persistently afterward — the second launch is fast. Run
`python tools/bench/ep_compare.py` twice to confirm.

## Wrong camera opens / camera names are generic (macOS)

Run `python tools/install.py --editable` so the PyObjC AVFoundation packages from
`requirements/base.txt` are present. That lets cameras open by stable `uniqueID`
instead of OpenCV's divergent index order.

## Tracking is laggy or jittery

- Check **Capture fps**, **Detection rate** and frame age. Start with **Detection settings → Auto-set tracking rate**. Recheck a fast turn and a crossing before adding cameras.
- If the clean crop looks smooth but the motor hunts, check the selected target, motor protocol and **Framing adjustments**. Test one change at a time. Leave optical zoom off during diagnosis.
- If only the preview stutters, hide overlays and compare the receiver. See [performance tuning](performance.md).

## App menu shows "Python" (macOS, source run)

Cosmetic — only the packaged `.app` (with `CFBundleName=AutoPTZ`) fixes the menu
title. Build it with `bash packaging/build_macos.sh`.

## Test a clean profile

Quit AutoPTZ. Back up the whole AutoPTZ folder, including any SQLite side files. The default location is `~/Library/Application Support/AutoPTZ` on Mac, `%APPDATA%\AutoPTZ` on Windows or `$XDG_CONFIG_HOME/AutoPTZ` on Linux (usually `~/.config/AutoPTZ`). Keep this backup private.

For a source run, set `AUTOPTZ_DB_PATH` to a new database path before launching. Clear the variable after quitting to return to the original profile. This isolates the settings database. Installed models and system drivers can still be shared.
