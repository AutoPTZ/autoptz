# Desktop release check

**2.3.0-rc2 · release candidate for testing.** Review [PR #168](https://github.com/AutoPTZ/autoptz/pull/168) and the [build procedure](../building.md#ci-release) before a stable release. Verify the signed app contains the camera extension and requests approval only when needed.

- Verify [Direct and Traditional VISCA IP](../live-cameras.md#choosing-motor-control) with compatible hardware. Exercise TCP and UDP, pan and zoom stops, preset recall, interrupted links and travel limits. The local socket replay measures traffic only.
- Check old Direct profiles remain on TCP even with a saved Traditional UDP preference.
- Recheck [GitHub dependency alerts](https://github.com/AutoPTZ/autoptz/security/dependabot) before stable distribution. This candidate pins Pillow 13.0.0, certifi 2026.10.18 and msgpack 1.2.3. GitHub still lists [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) for Pillow 13.0.0.

## Operator walkthrough

| Step | Evidence | Remaining check |
| --- | --- | --- |
| Install and launch | Core ML, shared memory, telemetry and command self-tests passed on the development Mac. | Run the signed package on a clean Mac, Windows and Linux. Check updates and recovery of a 2.2.0 profile. |
| Find cameras | Built-in, Continuity and OBS sources were exercised. Fixed Mac cameras now start with Auto Crop. | Verify Windows discovery and Copy All on the [reported Yealink setup](https://github.com/AutoPTZ/autoptz/issues/159). No Yealink was attached here. |
| Add a network source | Tested encoded credentials, new camera names, endpoint hints, log display and export text. | Check older profiles and device-specific authentication. The local configuration still stores the capture URI. Keep databases and diagnostic archives private. |
| Start tracking | Checked dependency hints, target selection, face crop, slider drag and exact entry. Deleted records are removed from live track bindings. | Check recovery across a crossing and a return after the original track expires. Suggestions can return on a new track. |
| Frame the shot | [Walk replay and resource measurements](../research/live-hardware.md#auto-crop-and-hybrid-comparison) cover a fixed crop and simulated pan. | Run the same walk with LEFT live. Compare target swaps, clipping, visible start delay and time to rest after Stop. Check disconnect during motion and limits before using optical zoom. |
| Deliver video | Two independent OBS links and five Mac webcam sources worked. Restarting the producer restored all five in OBS. | Check longer disconnects and driver updates. Reopen OBS after replacing the extension. Refresh a Browser Source if it opened while the app was offline. |
| Monitor and adjust | Tracking and overlays come first. Camera Info starts with live health, target and outputs. Conditional rows and narrow docks have regression tests. | Check light and dark themes in the final installers at 125% and 150% display scaling. |
| Stop and recover | Tab, dock, worker and configuration tests passed. The demo uses a temporary profile. | Repeat an extended multi-input test with physical disconnects. Track physical footprint and resident memory separately. The prior eight-input resident-memory increase remains unresolved. |

## Multiple system webcams

For OBS, use Video Capture Device per webcam or [one local Browser Source per camera](../live-cameras.md#sending-video-to-obs). These are independent video links. [The OBS virtual camera backend](https://github.com/letmaik/pyvirtualcam) exposes one system device.

The [Mac camera extension](../mac-webcams.md) builds for Intel and Apple Silicon. It registers a device per enabled source. Windows Unity Capture and Linux loopback routing still need real driver tests. A signed development build passed activation on Apple Silicon and [five concurrent AVFoundation readers](../research/live-hardware.md#signed-mac-webcam-test). Before shipping, verify distribution signing and notarization, installation on a clean Mac, Intel hardware, background performance, stale frames and a longer memory soak.
