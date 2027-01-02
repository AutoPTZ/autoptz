# Use one webcam per camera

**OBS is optional.** In **Properties → General**, open **Clean preview** to see the shot. Auto Crop and Hybrid each produce a single framed image. Enable an output only to send that image to another app.

| What you need | In Properties → Outputs | Setup |
| --- | --- | --- |
| Watch on this computer | Share in a browser → Copy local link | Open in a local browser. Each source has its own link. No driver required. |
| Join a meeting on a Mac | Create webcam | AutoPTZ Cameras companion, with macOS approval. Developer preview. |
| Join a meeting on Windows | Use Unity Capture | Install a distinct [Unity Capture filter](https://github.com/schellingb/UnityCapture#installation) for each simultaneous output. Select an unused name. |
| Join a meeting on Linux | Create webcam | Load [v4l2loopback](https://github.com/v4l2loopback/v4l2loopback#dynamic-device-management) with dynamic device support. Install its command line tools and allow the user to create and open loopbacks. |
| Send to a different computer | Share via NDI | Choose a distinct feed name. Other computers on the network can receive the video. |
| Use an existing driver | Use OBS Virtual Camera or Use existing loopback | One shared destination. Enabling it on another source transfers the feed. |

Local links do not appear in webcam menus. A link works only on the computer running AutoPTZ. Keep it private. To use it in OBS, follow [Browser Source setup](live-cameras.md#sending-video-to-obs).

Per-source webcams send video only, up to 1280 × 720 at 30 fps. The full shot fits inside that rectangle with black bars if needed. Each source has its own sender. If a receiver stalls, that sender drops excess frames. Local apps with camera access may read the video. Enable only the shots you want to share.

## Platform checks

- **Mac** — The companion, extension and sender build for Intel and Apple Silicon. The extension targets macOS 13 or newer. The main app has [separate runtime requirements](installation.md). A signed development installation delivered [five simultaneous feeds on Apple Silicon](research/live-hardware.md#signed-mac-webcam-test). Intel hardware and a distributable build still need testing.
- **Windows** — The picker suggests the first unused installed filter on enable. You can also enter an exact name. Windows keeps the filter name when you rename the source. Install additional filters if you run out. AutoPTZ does not install a system driver.
- **Linux** — Each enabled source requests its own device with `v4l2loopback-ctl`. AutoPTZ checks the label before trying to delete a device it created. Close readers first if the kernel reports that a device is busy. For preconfigured systems without device creation access, use **Use existing loopback** for one shot.
- Windows and Linux routing have automated tests with simulated drivers. Hardware checks are pending. For source installs using Unity Capture, v4l2loopback or the OBS driver, run `python -m pip install pyvirtualcam==0.15.0` inside the project environment.

## Activate the Mac companion

1. Install the provisioned **AutoPTZ Cameras.app** in Applications. Open it from **Properties → Outputs → Set up Mac webcams**.
2. Choose **Enable webcams**. Approve the extension when macOS asks. Look under **System Settings → General → Login Items & Extensions → Camera Extensions** or **Privacy & Security**.
3. Start video. Turn on **Create webcam** for each desired shot. The first frame requests a device named after the source, such as **AutoPTZ Lobby · 53DF29**. The suffix stays stable across renames. Old numbered assignments migrate to enabled outputs.
4. Pick that name in the receiving app. Reopen its camera list after adding or renaming a source. A stopped sender briefly leaves a black frame for connected readers. Restart the same source within 15 seconds to reuse that device. **Remove…** in the companion removes the extension for every source.

**After an update**, reopen the receiving app. The companion checks extension activation. Check **Outputs** in AutoPTZ for actual delivery. **Waiting for a reader** means the webcam is available. **Sending** shows the rate of accepted writes. If macOS says enabled and AutoPTZ still says **Enable AutoPTZ Cameras**, restart the Mac after saving work. An extension upgrade can interrupt the camera service.

To try five local clips after installation, run the following command. This publishes the demo clips to local video apps while the window is open. Close the window to remove the devices.

```bash
python -m tools.bench.live_wall --cameras 5 --webcams --preview
```

There is no four-camera limit. Startup requests may retry while earlier devices connect. The actual number you can run depends on capture, inference, output and receiver load. The bridge uses Core Media buffers with no video files or network listener. The sink permits one writer per device. It does not authenticate the producer's identity.

| Status | Meaning |
| --- | --- |
| Preview only | No destination selected |
| Camera plug-in missing | Rebuild the macOS app or its producer library |
| Enable AutoPTZ Cameras | Check companion installation and extension approval |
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

The script builds the native library, runs an eight-queue pixel and backpressure test, embeds the extension and checks registration inside a local process. To rebuild just the sender, run `bash packaging/macos-camera/build.sh --producer`. The macOS packaging script includes that library in AutoPTZ.

For development signing, sign into Xcode with the developer account and use its team ID. This command allows Xcode to register the identifiers and obtain profiles. Omit `CAMERA_PROVISION=1` to use existing profiles only.

```bash
CAMERA_TEAM=YOUR_TEAM_ID CAMERA_PROVISION=1 bash packaging/macos-camera/build.sh
```

If Xcode reports that the team has no devices, add `CAMERA_REGISTER_MAC=1` to the development build command to allow Xcode to register this Mac with the chosen team. Use it only for a Mac authorized for development.

The signed app is at `build/native-camera/signed/Release/AutoPTZ Cameras.app`. The project uses `com.autoptz.cameras` for the host and `com.autoptz.cameras.extension` for the system extension. Both share the team-prefixed app group. See [Apple’s camera extension setup](https://developer.apple.com/documentation/coremediaio/creating-a-camera-extension-with-core-media-i-o) and [provider API](https://developer.apple.com/documentation/coremediaio/cmioextensionprovider). Distribution also needs Developer ID signing and notarization. Keep system protections enabled.

### Acceptance checks

- Run `systemextensionsctl list` and verify the AutoPTZ extension is enabled. Enable five outputs and confirm their names in a receiving app. Check that AutoPTZ excludes them from its own inputs.
- Send different moving clocks to each receiver. Measure frame rate and latency independently. Pause one reader while the others continue.
- Rename a source, switch off its sender, interrupt capture, restart the app and disconnect a camera. Check that stale video blanks and never appears on another source.
- Monitor the app, extension and receiving processes separately for at least an hour. Check memory after all clients disconnect. Verify removal and reactivation before release.
