<div align="center">

<img src="autoptz/assets/AutoPTZLogo.png" alt="AutoPTZ" width="140" />

# AutoPTZ

**English** · [Português (Brasil)](README.pt-BR.md)

**Follow a person with a PTZ camera, a digital crop or both.**

[**Recommended download · latest 2.3 release candidate**](https://github.com/AutoPTZ/autoptz/releases) · [Stable 2.2.0](https://github.com/AutoPTZ/autoptz/releases/tag/v2.2.0)

Published by **Prince Labs LLC**

[Install](docs/installation.md) · [First session](docs/live-cameras.md) · [All guides](docs/README.md) · [Contribute](CONTRIBUTING.md)

</div>

AutoPTZ is a desktop app for macOS, Windows and Linux. Pick a person in the camera wall, choose a shot and watch the clean preview. Send video to a meeting app, a browser, OBS or another computer. OBS is optional.

Choose the newest **2.3.0-rc** marked *Pre-release* for the new controls. Test it before a live show. [RC1](https://github.com/AutoPTZ/autoptz/releases/tag/v2.3.0-rc1) predates the built-in Mac webcam setup and startup guide.

## First run

1. Open **Help → Setup guide** in RC2 or newer. If you are upgrading, you can reset tracking and experiments while keeping your camera connections.
2. Add one camera. If you see no people, check **Services → Manage Models** for a person detector. [BoxMOT is optional](docs/installation.md#optional-body-matching).
3. Select a person, turn on **Track** and check **Clean preview**. Walk closer to check framing. Test **Stop** before going live.

Change the interface language under **View → Language**, then restart. See [translations](docs/translations.md).

## Choose a shot

| Camera | Mode | What viewers see |
| --- | --- | --- |
| Motorized | PTZ | The camera physically follows the subject. You can use its original video feed. |
| Fixed | Auto Crop | AutoPTZ follows inside the image. Share the finished shot from Outputs. |
| Motorized with digital framing | Hybrid | The crop handles small shifts. The motor follows larger moves. Share one combined output. |

Use **Properties → Framing adjustments** to place the speaker and set headroom. **Show shot guide** marks the desired position. **Show movement zones** is for tuning. Both stay off the exported video.

- [Choose a motor connection](docs/live-cameras.md#choosing-motor-control). Start with Auto. Keep NDI PTZ if it moves and stops promptly. For raw VISCA, start with Direct TCP or use Traditional TCP for position feedback and travel limits. Choose UDP if the camera requires it or repeated tests show better response and reliable stops.
- [Choose services](docs/live-cameras.md#what-needs-to-run). Start with person detection, tracking and body framing. Face recognition and appearance recovery are optional.
- [Share video](docs/mac-webcams.md). Local links need no driver. Per-source webcams need platform support. Signed RC2 builds embed the Mac extension. Windows and Linux use external drivers.
- [Measure capacity](docs/performance.md). Each camera tracks its own subject. Workers share model sessions. Compare tracking age and detection rate while adding cameras.

## Quick start (from source)

Requires **Python 3.12+**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz

# Create a venv at the PROJECT ROOT (not inside autoptz/)
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Desktop app with BoT-SORT and body ReID. Omit --with-tracking for the lighter IoU tracker.
python tools/install.py --with-tracking --editable

python -m autoptz                # launch the app
python -m autoptz --selftest     # verify the foundations and exit
```

Try the wall with local clips and temporary settings. No camera or motor is required.

```bash
python -m tools.bench.live_wall --cameras 4 --preview
```

Use **General → Clean preview** to check the shot. **Outputs** routes it to other apps. OBS is optional. [Share a local link or set up a webcam on Mac, Windows or Linux](docs/mac-webcams.md).

[Choose services, tune camera count and send video to OBS](docs/live-cameras.md). [Live camera and hybrid framing tests](docs/research/live-hardware.md).
See the [measured latency and memory results](docs/research/live-capacity.md).

Open **Services → Manage Models** to install Fast for detection. Add pose for body framing. For a temporary three-mode comparison, run `python -m tools.bench.live_wall --guides` using the included clips.

### Picking your accelerator

`tools/install.py` detects the OS/GPU and prints every pip command before it
runs it. Use `--dry-run` to review the plan. Static requirements files cannot
inspect CUDA/TensorRT, so you can still force the ONNX Runtime wheel explicitly:

```bash
python tools/install.py --dry-run
python tools/install.py --accelerator nvidia --editable
python tools/install.py --accelerator openvino --editable
python tools/install.py --accelerator cpu --editable
```

Only one `onnxruntime*` wheel can be installed at a time — see
[Performance](docs/performance.md).

## Installers

Pre-built installers are published on the
[Releases page](https://github.com/AutoPTZ/autoptz/releases): a macOS `.dmg`, a
Windows installer (`.exe`), and a Linux `AppImage`. To build them yourself see
[docs/building.md](docs/building.md).

After install, **Help → Updates → Check Now…** downloads the matching OS asset,
starts it, and closes AutoPTZ so the update can finish. If a release is missing
your OS asset, AutoPTZ opens the release page instead.

## Development

See the [architecture and data flow](docs/architecture.md), [configuration reference](docs/configuration.md), [troubleshooting guide](docs/troubleshooting.md) and [build instructions](docs/building.md).

## License And Models

AutoPTZ is licensed under the GNU Affero General Public License v3.0. See
[LICENSE.md](LICENSE.md) and [NOTICE.md](NOTICE.md) for third-party model and
optional dependency notices.
