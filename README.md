<div align="center">

<img src="autoptz/assets/AutoPTZLogo.png" alt="AutoPTZ" width="140" />

# AutoPTZ

**English** · [Português (Brasil)](README.pt-BR.md)

**Follow a person with a PTZ camera, a digital crop or both.**

[Install](docs/installation.md) · [First session](docs/live-cameras.md) · [All guides](docs/README.md) · [Contribute](CONTRIBUTING.md)

</div>

AutoPTZ is a desktop app for macOS, Windows and Linux. Pick a person in the camera wall, choose a shot and watch the clean preview. Send video to a meeting app, a browser, OBS or another computer. OBS is optional.

**2.3.0-rc1** is a prerelease for testing. See the [release checklist](docs/review/next-release.md) for hardware validation and [GitHub Releases](https://github.com/AutoPTZ/autoptz/releases) for published installers.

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
- [Share video](docs/mac-webcams.md). Local links need no driver. Per-source webcams need platform support. The Mac camera extension is a separate developer preview.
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
