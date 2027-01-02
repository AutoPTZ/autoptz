# Installation

## Pre-built installers (recommended)

Open [GitHub Releases](https://github.com/AutoPTZ/autoptz/releases). For the newest controls, pick the most recent **2.3 release candidate** marked *Pre-release*. For a live event, test first or keep [2.2.0 stable](https://github.com/AutoPTZ/autoptz/releases/tag/v2.2.0).

| Computer | File | Install |
| --- | --- | --- |
| Apple Silicon Mac | `macos-arm64.dmg` | Drag AutoPTZ into Applications and open it there. |
| Intel Mac | `macos-x86_64.dmg` | Drag AutoPTZ into Applications and open it there. |
| Windows x64 | `windows-x64-setup.exe` | Run the installer and open AutoPTZ from Start. |
| Linux x64 | `linux-x86_64.AppImage` | Allow execution in file properties, then open the file. |

## First session

In RC2, the setup guide opens once. Download the Fast detector if prompted, add a camera, then select a person and turn on **Track**. Sharing is optional. Click **Finish** or close the guide to dismiss it. Use **Help → Setup guide** to reopen it. RC1 users can follow the [camera guide](live-cameras.md).

When upgrading, we recommend **Reset tracking** before the first test. It stops tracking on all cameras and restores tracking, zoom, framing and experiment defaults. Camera addresses, passwords, motor connections, limits, presets, people and output choices stay saved. Restart afterward. Choose **Next** instead to leave everything alone.

Check **Help → Updates** for new builds. New RC installations check for later candidates. Stable installations stay on stable. Your saved preference wins.

## Optional body matching

**Basic tracking works out of the box.** BoxMOT helps the app recognize a person after someone walks in front of them. It adds a large PyTorch dependency, so desktop installers use the lighter built-in tracker.

If you need this feature, follow **From source** below. Replace the install command with `python tools/install.py --with-tracking --editable`. Then run `python -m autoptz` from that same environment and choose **Stable** tracking. Allow internet access for the first OSNet model download. Installing a Python package separately cannot change a packaged desktop app.

## From source

Requires **Python 3.12+**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz
python3.12 -m venv .venv            # at the repo root, NOT inside autoptz/
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python tools/install.py --editable
python -m autoptz
```

The default install uses the built-in tracker. Add `--with-tracking` for BoxMOT, `--with-export` for local model conversion or `--dev` to run tests. See [dependency choices](../requirements/README.md).

### Accelerators

The installer defaults to safe local choices: CoreML through the base wheel on
macOS, DirectML on Windows, NVIDIA on Linux when `nvidia-smi` is present, and
CPU otherwise. Review or override it with:

```bash
python tools/install.py --dry-run
python tools/install.py --accelerator cpu --editable
python tools/install.py --accelerator directml --editable   # Windows
python tools/install.py --accelerator nvidia --editable     # Windows/Linux
python tools/install.py --accelerator openvino --editable
```

Manual accelerator installs are still possible: install `requirements/base.txt`,
uninstall all `onnxruntime*` packages, then install exactly one of
`requirements/gpu-nvidia.txt`, `requirements/gpu-directml.txt`, or
`requirements/openvino.txt`.

### Platform notes

- **macOS** — `requirements/base.txt` installs PyObjC AVFoundation packages via
  markers, so native capture can bind cameras by stable uniqueID. NDI support is
  provided by the `cyndilib` package from `requirements/base.txt`.
- **Windows** — DirectML is the default GPU path because it works without CUDA.
  Force `--accelerator nvidia` only on machines with CUDA 12.x + cuDNN 9.x, and
  TensorRT 10.x if you want TensorRT.
- **Linux** — install Qt's system libs: `libegl1 libgl1 libxkbcommon0
  libdbus-1-3` and the `libxcb-*` set (see `docs/building.md`).

On Apple Silicon, use macOS 14 or newer for the pinned ONNX Runtime 1.32.0 wheel.
Update existing source environments with the same install command and options used originally. Restart AutoPTZ after updating. Compiled Core ML models are cached separately for this runtime.

### Model setup

In **Services → Manage Models**, check what is already included. One detector is enough. Try Fast first. Add Pose for body framing or the face pack to recognize saved people. Larger detectors can help with distant subjects but use more processing time.

Before going offline, check the model list or run `python -m tools.fetch_models` from source. The face pack can be shared with other apps. Check its location before removing it. See [model licenses](../NOTICE.md).

## Verify

```bash
python -m autoptz --selftest --log-level INFO
```

Prints the selected execution provider and exercises the shared-memory + message
plumbing.
