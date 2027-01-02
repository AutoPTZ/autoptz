# Use one webcam per camera

**OBS is optional.** In **Properties → General**, open **Clean preview** to see the shot. Auto Crop and Hybrid each produce a single framed image. Enable an output only to send that image to another app.

| What you need | In Properties → Outputs | Setup |
| --- | --- | --- |
| Watch on this computer | Share in a browser → Copy local link | Open in a local browser. Each source has its own link. No driver required. |
| Join a meeting on a Mac | Create webcam | Signed RC2 or later. Approve the built-in extension once. |
| Join a meeting on Windows | Use Unity Capture | Install a distinct [Unity Capture filter](https://github.com/schellingb/UnityCapture#installation) for each simultaneous output. Select an unused name. |
| Join a meeting on Linux | Create webcam | Load [v4l2loopback](https://github.com/v4l2loopback/v4l2loopback#dynamic-device-management) with dynamic device support. Install its command line tools and allow the user to create and open loopbacks. |
| Send to a different computer | Share via NDI | Choose a distinct feed name. Other computers on the network can receive the video. |
| Use an existing driver | Use OBS Virtual Camera or Use existing loopback | One shared destination. Enabling it on another source transfers the feed. |

Local links do not appear in webcam menus. A link works only on the computer running AutoPTZ. Keep it private. To use it in OBS, follow [Browser Source setup](live-cameras.md#sending-video-to-obs).

Per-source webcams send video only, up to 1280 × 720 at 30 fps. The full shot fits inside that rectangle with black bars if needed. Each source has its own sender. If a receiver stalls, that sender drops excess frames. Local apps with camera access may read the video. Enable only the shots you want to share.

## Stop or remove Mac webcams

- **One camera** — Turn off **Outputs → Create webcam** for that source.
- **All feeds in this profile** — Open **Outputs → Manage** and choose **Turn off all webcam feeds**. The extension stays installed.
- **Remove the extension from this Mac** — In the signed app, open **Engine → Mac webcams**, even if you have no cameras. Choose **Remove camera extension** and confirm. All apps using those webcams lose video. Approve the macOS request and restart only if asked. Your inputs and other outputs stay saved.

To set it up again, turn on **Create webcam** and approve the extension.

## Platform checks

- **Mac** — The extension and sender build for Intel and Apple Silicon. The extension targets macOS 13 or newer. The main app has [separate runtime requirements](installation.md). A notarized RC2 test build delivered [five simultaneous feeds on Apple Silicon](research/live-hardware.md#five-webcams-in-obs). The Intel package passed signature and notarization checks. We have not tested it on Intel hardware.
- **Windows** — The picker suggests the first unused installed filter on enable. You can also enter an exact name. Windows keeps the filter name when you rename the source. Install additional filters if you run out. AutoPTZ does not install a system driver.
- **Linux** — Each enabled source requests its own device with `v4l2loopback-ctl`. AutoPTZ checks the label before trying to delete a device it created. Close readers first if the kernel reports that a device is busy. For preconfigured systems without device creation access, use **Use existing loopback** for one shot.
- Windows and Linux routing have automated tests with simulated drivers. Hardware checks are pending. For source installs using Unity Capture, v4l2loopback or the OBS driver, run `python -m pip install pyvirtualcam==0.15.0` inside the project environment.

## Set up on Mac

RC1 has no built-in extension. Use a local browser link with RC1. For signed RC2 builds and later:

1. Open **AutoPTZ** from Applications. Turn on **Outputs → Create webcam**.
2. If **Enable webcams** appears, click it once. Approve AutoPTZ under **System Settings → General → Login Items & Extensions → Camera Extensions** or **Privacy & Security**.
3. Start video. Choose the new camera in your meeting app. Each name includes a short ID, for example **AutoPTZ Lobby · 53DF29**.
   If AutoPTZ still says it is waiting after approval, quit and reopen AutoPTZ. Then reopen the receiving app.
4. Repeat **Create webcam** for other sources. Reopen the receiving app after an extension update.

To try five local clips after installation, run the following command. This publishes the demo clips to local video apps while the window is open. Close the window to remove the devices.

```bash
python -m tools.bench.live_wall --cameras 5 --webcams --preview
```

There is no four-camera limit. Startup requests may retry while earlier devices connect. The actual number you can run depends on capture, inference, output and receiver load. The bridge uses Core Media buffers with no video files or network listener. The sink permits one writer per device. It does not authenticate the producer's identity.

| Status | Meaning |
| --- | --- |
| Preview only | No destination selected |
| Camera plug-in missing | Rebuild the macOS app or its producer library |
| Waiting for webcam setup | Check the approval prompt in AutoPTZ |
| Waiting for macOS | Waiting for the new device to appear. AutoPTZ retries automatically |
| Busy or unavailable | Another writer or a driver error prevented startup |
| Sending | The local queue accepted a sample. Check the receiving app to confirm delivery |
| Waiting for a reader | The queue is full. Open the webcam in a receiver or check whether that app stalled |

## Build and verify

Run these commands from the repo root with Xcode installed. The default build never requests credentials or installs an extension.

```bash
bash packaging/macos-camera/build.sh
python -m autoptz
```

This checks the sender queues and extension registration without installing anything. The Xcode test host is for development only. A [signed desktop build](building.md) embeds the extension in AutoPTZ.app and uses the app’s own activation request. An unsigned source run can send to an already enabled extension.

### Acceptance checks

- Run `systemextensionsctl list` and verify the AutoPTZ extension is enabled. Enable five outputs and confirm their names in a receiving app. Check that AutoPTZ excludes them from its own inputs.
- Send different moving clocks to each receiver. Measure frame rate and latency independently. Pause one reader while the others continue.
- Rename a source, switch off its sender, interrupt capture, restart the app and disconnect a camera. Check that stale video blanks and never appears on another source.
- Monitor the app, extension and receiving processes separately for at least an hour. Check memory after all clients disconnect. Verify removal and reactivation before release.
