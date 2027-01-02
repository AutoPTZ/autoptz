# Running a live camera wall

## First session

1. From the project root with the environment active, run `python -m autoptz`. For installation see [setup](installation.md). To try the actual UI without opening your cameras, run `python -m tools.bench.live_wall --cameras 4`. This uses temporary settings and real video clips. The demo stays open until you close it. For a timed run, add `--seconds 120`. Click **Keep open** in the status bar to cancel the countdown.
2. In **Services → Manage Models**, start with **Fast**. One detector is enough. **Auto** starts with YOLO11n. Larger downloads are optional. Use **Balanced** or **Accurate** when distant subjects are missed, then recheck frame age. Enabling automatic downloads permits downloading a missing tier you select.
3. Add the camera and confirm **Camera Info → Capture fps**, then **Detection rate**. Moving video alone only proves that capture works. If the selected detector was missing at startup, the engine tries Fast. Check **Services** and the active filename in **Camera Info**. If neither model is available, install Fast to restore person detection.
4. Click a person to select them. Clicking the same target again keeps the lock. Use **Stop** to pause following or **Clear** to release the target. Verify the target and control backend before enabling physical motion.
5. In **Properties → Framing + PTZ**, check the mode. New cameras try motor control first and switch to **Auto Crop** if none is found. Pick a shot under **Frame on**. Leave **Adjust zoom as people move** on. A **Maximum zoom** of 4× allows up to 4× at a distance and widens as you approach. **Fixed zoom** stays close even when you move forward. Physical auto-zoom is optional and defaults off.
6. Add one camera at a time. Test a crossing, an occlusion, a fast turn and a disconnected source before adding another. Watch for identity swaps, delayed reacquisition and rising frame age. **Detection settings → Auto-set tracking rate** restores adaptive scanning with an interval of one. It keeps the chosen model, source and outputs. Existing camera settings are retained on restart.

## Finding a setting

**Properties** contains changes for the selected camera. Start with **Tracking** and **Framing + PTZ**. Overlays are shared across previews and stay out of the video sent to other apps. **Framing adjustments** controls the guide, headroom and movement thresholds. **Video input** holds the address and frame rate. **Detection settings** holds the scan rate, interval and tracker. Choose a motor in **PTZ connection**. Manual controls appear below the connection once a physical backend is active.

**Camera Info** shows video health, target status and output delivery first. Expand the lower sections for model filenames, capture drops or time spent on each stage. **Services** applies to every camera.

## Framing + PTZ

Auto Crop is the new name for Center Stage in AutoPTZ. New cameras start in PTZ with automatic motor selection. Recognized Built-in, Desk View and Continuity inputs start with Auto Crop limited to 1.5×. Existing camera settings are retained.

**Auto Crop and Hybrid always make one local shot.** Open **Properties → General → Clean preview** for a resizable view without boxes, guides or controls. The wall and clean preview share the same monitor frame. The preview can run slower than the output. It goes blank if video stops. **Preview only** means no video destination is enabled.

- **PTZ** moves the physical camera. You can use its video directly.
- **Auto Crop** reframes digitally. The camera itself still sends the original image.
- **Hybrid** makes small adjustments digitally and moves the camera for larger ones. Without a motor connection it can only crop. Check **General → Control**. To see the combined shot elsewhere, use **Outputs** and pick one destination. You do not need two devices.

To check the new controls with temporary settings, run `python -m tools.bench.live_wall --cameras 3 --preview --distant --seconds 120`. The second clip uses **Detection settings → Find distant people**. This option is for BoT-SORT on wide shots. It lets weaker candidates start after three matching scans. Leave it off for close shots or if false matches increase. It does not switch the detector or loosen face matching.

Double-click a slider to restore its default. In Hybrid, Width and Height reset only the selected motor or crop zone. Frame rate resets to 30 fps or the camera limit, whichever is lower.

**Current zoom** shows the actual crop. If it reads 1.2× with a 2× limit, raising the limit will do nothing. Choose **Head & Shoulders** or **Face** for a closer shot. With body pose and Ignore raised arms on, Auto Crop uses the distance from the top of your head to your shoulders. If those landmarks disappear it falls back to the person box. **Full body** fits the entire visible person, leaving space above and below when possible. If your legs are outside the picture, Auto Crop cannot bring them back.

**When someone leaves the shot**, Auto Crop and the digital part of Hybrid hold the last view for about a second. Then they slowly widen around that spot. When the person returns, the crop waits about 0.16 seconds for a steady detection before moving. A person who returns on the opposite side may be briefly outside the crop. Stop tracking to go back to the wide view without waiting.

**Start with Upper body, Ignore raised arms, Show shot guide, and a 1.5× zoom limit.** The guides appear only on your monitor. Video sent to OBS stays clean. Check the shot with a full turn and a walk to each edge.

| Mode | What moves | When to use it |
| --- | --- | --- |
| PTZ | The physical camera and optionally its lens | Keep the full sensor view |
| Auto Crop | A crop within the picture | Fixed webcam or digital zoom only |
| Hybrid | Crop for small shifts, camera for larger moves | Follow a moving subject with a motorized camera |

### What the shapes mean

Turn on **Framing adjustments → Position → Show shot guide**. The white pointer stays fixed in the finished picture. With **Set space above the head** on, its tip marks where the top of the person should land. A headroom goal of 18% leaves the top 18% of the image above their head. With that setting off, the pointer marks where the tracking dot should sit.

| Mark | Meaning |
| --- | --- |
| Colored box and dot | The selected person and their current tracking point. Red means following, green means selected and idle. The dot can sit on the chest even when you set a headroom goal. |
| White dashed line | **Headroom goal** marks the requested gap. **Min. headroom** marks the crop preset's minimum. Plain PTZ shows a **Top gap** reading for the current box without a moving line. |
| Blue skeleton | Optional pose landmarks. Hiding them in Overlays keeps body framing running. |

**When to follow → Show movement zones** adds the two tuning outlines. You can also drag a width or height slider to briefly see just the outline you are changing. Hiding outlines leaves tracking unchanged.

- The **cyan outline** shows how far the subject can shift before the crop follows. An 8% width gives 4% on each side at mid-height.
- The **dashed gold outline** shows when the motor leaves a settled hold. It follows the physical sensor. In Hybrid it slides on screen when the crop pans and changes size when the crop zooms. A disconnected motor cannot move.

Run `python -m tools.bench.live_wall --guides` to compare three modes on the same recording. The demo uses a 34% horizontal position and 18% headroom with no motor connection. **Clean preview** shows what viewers get.

Both holds use the same shape. The default oval catches diagonal drift earlier than a rectangle. Older rectangular and blended shapes apply to both. The person box remains rectangular because it shows what the detector found.

**Framing adjustments → Subject position** places a single subject horizontally. For an interview, put a presenter facing right at 33% to leave room for their gaze. Try 67% for the reverse angle or 50% for a centered shot. A group stays centered. A saved 1× setting leaves no room to pan. Choose 1.5× to start.

In **Hybrid**, choose **Adjust → Camera motor** or **Digital crop**. Each has its own switch and size. The motor and crop can have different thresholds.

These outlines are movement guides. The crop compares desired and current crop centers. Head protection, subject size, smoothing and picture edges can keep the dot away from the cross. The motor's outer line includes the extra 25% travel required to leave a settled hold. A brief crossing can be ignored. The motor may continue until it settles near center, and edge protection can override a hold. Disabling the custom motor zone leaves a small central tolerance.

### Which settings overlap

- **Frame on** selects the same body region in all three modes. Face aims near the head even with Recognize faces off. **Target height** sets its desired output position for Auto Crop and Hybrid. The presets are 26% for face, 32% for head and shoulders, 38% for upper body and 50% for full body. PTZ alone centers the chosen region by default.
- **Ignore raised arms** uses reliable torso landmarks for a single subject. If Body framing is off or landmarks are unreliable, the person box is the fallback. Raised hands can still affect the top of that box.
- **Fit group** applies while nobody is locked. Multiple people use a combined box. A selected person takes priority. Selecting a shot size cannot guarantee a full body if the input already cuts off the legs.
- **Set space above the head** switches to a margin above the top of the person box. Try 12% headroom. A raised hand, a clipped head or the sensor edge can limit this estimate.
- **Adjust zoom as people move** changes the digital shot size within the limit. Turn it off to choose a fixed digital magnification. **Zoom the lens automatically** moves the physical lens and defaults off. In hybrid mode it aims wider and only tightens when the motor controller is holding. Leave it off when the subject frequently crosses other people.
- **PTZ connection → Control** is independent of the video cable. Select **USB · VISCA serial** and enter the serial device and baud rate, even with NDI video. A USB video device alone does not imply serial control. Both [VISCA IP profiles](#choosing-motor-control) use a network connection. Use the correct port for the camera. Pause tracking before switching hardware.

Drag a percentage slider, click the track or type the exact value beside it. With the slider focused, use the arrow keys for one-point changes. Dragging previews the guide on your monitor. Releasing applies the change. The two movement sizes are saved separately for crop and camera movement. Disable the movement checkbox to hide the size controls. Manual PTZ and presets appear when the running engine reports an active physical control connection. The serial dropdown lists likely USB adapters without sending commands. Network control offers the video host when the address contains one. Confirm the correct device before moving the camera.

Double-click a person to add a name. Under **People**, disable **Suggest new faces** to recognize saved people without proposing new ones. Dismissing a suggestion suppresses it for the current track. A new track can prompt a new suggestion. AutoPTZ does not keep a separate face template for dismissed people. The preview freezes the first click before the shot moves. The face model still needs a clear view to learn their identity.

### When the head is missing

Pose can find a head without recognizing the face. Face, Head and shoulders, Upper body and explicit headroom also look for two upright legs against the top 5% of the input. Two consecutive clear pose observations can request a gentle upward tilt for up to 1.25 seconds from the first observation. The request goes through the normal motor controller and travel limits. A competing box, missing pose updates or a collapsed box alone cannot authorize this recovery. Auto Crop opens toward the widest view. If the head is outside the sensor, adjust the physical angle or widen the lens.

This special recovery does not apply to plain Full body. Normal top-edge protection still operates independently. A box can be a partial person, an obstacle or a raised hand. Test the framing in a rehearsal before relying on it.

## What needs to run

The normal desktop app starts its own workers. No separate inference service or local server is needed. The Services switches apply to all cameras. Each camera keeps its own target, tracker, pose history and appearance template.

| Need | Enable | Cost and dependency |
| --- | --- | --- |
| Preview only | Camera input | No detector required |
| Select a person and follow them | Find people + Follow a person | One shared person detector. The tracker maintains a local ID between detections |
| Steady upper-body or head framing | Body framing | Extra keypoint estimates for the subject. Without pose, framing can use the box |
| Recover a person after a crossing | Recover after crossings + Stable mode | Optional BoxMOT appearance network. Its weights are managed separately. A similar outfit can still confuse recovery |
| Names or face confirmation | Recognize faces | Buffalo L detection and embedding run in the background. A visible face is needed. Skip this pack when local track IDs suffice |
| Debug drawings | View → Overlays | Drawing happens on the GUI thread. Hiding drawings leaves the corresponding service running |

**Tracking mode** controls how to keep the target. Responsive skips appearance recovery. Stable uses it when Recover after crossings is available. **Detection settings → Tracker** selects the algorithm for maintaining local tracks between scans. Start with BoT-SORT. Changing trackers can rebuild tracks and clear a manual selection. **Framing** controls where that target appears. Switching the shot from Face to Full body does not change the identity model.

For a single presenter, start with Find people, Follow a person and Body framing. Add Stable recovery for frequent crossings. Add face recognition only for named people or face confirmation. Keep separate detector processes, alternative motor timing and extra diagnostic logging off until a measured test justifies them. See [how comparable controls work](research/framing-controls.md).

On Apple Silicon, body matching defaults to CPU. To compare the GPU path on your Mac, launch with `AUTOPTZ_REID_DEVICE=mps python -m autoptz` and watch memory and frame age. Detection can still use Core ML in either case.

Only download the models the job calls for. The Models dialog reports file sizes and where the face pack lives. A home-directory pack can be shared by other apps. Check the path before removing it.

### CPU-only planning

On this M4 Pro, the best first step for one presenter was to keep Body framing and skip identity matching when names and crossing recovery were unnecessary. Use hardware acceleration where available. Check detection rate as well as tracking FPS. A tracker can update a box between fresh scans.

| Test | Tracking fps | Scans/s | Tracking age | App footprint |
| --- | ---: | ---: | ---: | ---: |
| One CPU stream, essentials | 29.7 | 14.9 | 26.8 ms | 550 MiB |
| Three CPU streams, essentials | 26.8 | 8.4 | 24.9 ms | 860 MiB |
| Three CPU streams, default services | 26.0 | 6.7 | 24.7 ms | 1,017 MiB |
| Three Core ML streams, essentials | 29.9 | 14.9 | 8.2 ms | 680 MiB |

Reproduce with `python -m tools.bench.live_wall --repeat-face --cameras 3 --seconds 42 --cpu-only --essentials`. Drop `--cpu-only` to test the automatic provider or drop `--essentials` to include default identity services. The CPU flag forces ONNX inference onto CPU. Video decode and display may use platform acceleration.

These are sample medians across tiles from seconds 12–42, using the same 720p30 portrait recording, Fast detector, pose active and an offscreen Qt window. Other demo feeds ran concurrently. Every sampled tile had a target. Tracking age measures the app's latest tracking result, excluding the physical motor and downstream video path. Short runs on one machine cannot establish sustained capacity, memory stability or identity accuracy on other hardware.

## Reading Camera Info

| Reading | What to look for |
| --- | --- |
| Capture fps | Frames the input delivers |
| Tracking fps | Tracker updates per second. A skipped scan may reuse previous detections |
| Detection rate | Fresh detector passes per second. A fast tracker can still have sparse observations |
| Face scans | Completed face passes per second over three seconds. Empty scenes normally skip this work |
| Face queue / Face stage | Wait for the shared model / time spent running it. The worker picks up the latest frame and matching tracks after waiting |
| Time per frame | At 30 fps a new frame arrives every 33.3 ms. At 60 fps it arrives every 16.7 ms |
| Tracking work | Estimated average work per frame, including the detector frequency. Capture, background face work and UI painting run separately |
| Frame age | Rolling average from local capture timestamp through detection and tracker update. This excludes upstream camera buffering, motor response and display time |
| Rate setting / Detect people / Why | Your policy, current scan interval and the reason for adapting. High uses the selected interval. Balanced spaces scans at least two frames apart and Low at least three. Auto can space them four frames apart under load and waits before speeding up again |
| AutoPTZ memory | App and worker footprint in MiB or GiB. System RAM is the percentage used by the whole machine. CPU is normalized over cores |

The tile **?** shows the smoothed overlay drawing time per repaint. Multiply by visible tiles and redraws per second to estimate the total GUI work. Eight tiles at 1 ms and 20 redraws/s use about 160 ms of GUI time per second. This excludes scaling the video, compositing and display latency. Above 2 ms per tile the tooltip suggests hiding unused overlays.

## Sending video to OBS

OBS is optional. The same links work in your browser. For a meeting app, see [webcams by platform](mac-webcams.md).

| Destination | Extra work | When to use it |
| --- | --- | --- |
| Clean preview | Uses the existing monitor image. No output sender. | Check framing in AutoPTZ. |
| Create webcam | Resize if needed, convert pixels and hand frames to a local driver. | First choice for local video apps. Use a separate Video Capture Device in OBS for each enabled shot. |
| OBS Virtual Camera | Uses the installed driver and one shared destination. | One local feed when that driver is already available. |
| Local link | Encode JPEG once per active shot, then decode in each browser. | Simple setup without a driver. |
| NDI | Network transmission and processing at each end. | Send to another machine on a trusted network. |

Every enabled destination can add work. Start with just one per shot. Hardware and receiver settings affect the cost. See [timings on a development Mac](research/live-hardware.md#local-link-cost).

### Multiple browser sources on one computer

1. Start the engine. In each camera’s **Properties → Outputs**, turn on **Share in a browser**. Click **Copy local link**.
2. In OBS add a **Browser** source. Name it after the camera. Paste the link, set the width and height shown in AutoPTZ (normally 1280 × 720) and use 30 fps.
3. Repeat with the next camera. Each has its own link. You can keep the system webcam free for another app.

**How the link works.** The URL points to a small HTTP server in AutoPTZ on `127.0.0.1`. The page shows a continuous sequence of JPEG images (MJPEG). Video stays on this computer. There is no audio or cloud upload. Keep the link private because other apps on this machine can use it. It works only while the source and output are running.

Encoding starts with the first viewer. Viewers of the same shot share one encoded image. Close unused browser sources to save CPU. If OBS opened first, refresh its Browser Source. Copy a new link if the port changed. Demo links expire with the temporary profile.

### One webcam or network video

On Windows and Mac, **Properties → Outputs → Use OBS Virtual Camera** transfers the local driver to this feed. In OBS, add **Video Capture Device** and choose **OBS Virtual Camera**. Keep OBS's own virtual camera producer stopped. Streaming and recording are unnecessary. The preview is capped around 20 fps. Each output can send up to 30 fps independently of the preview. Compare capture fps, successful writes per second in Camera Info and the receiving application's rate. If writes are fast but the receiver is slow, check the receiver's format, frame rate and rendering load. Driver writes do not measure visible output.

[OBS exposes one virtual camera through pyvirtualcam](https://github.com/letmaik/pyvirtualcam). The driver owns its name. For separate network feeds, turn on **Share via NDI** and set a unique name on each camera. Use an NDI-capable receiver in OBS. These feeds are visible on the network. Each output has one pending frame, so a blocked network send can drop its own frames without queuing older ones behind it.

## Choosing motor control

Start with **Auto**. **General → Control** shows what actually connected. With NDI video, Auto tries NDI PTZ first. For USB, leave the address empty to look for a serial adapter. For a network address, Auto tries ONVIF then VISCA TCP. It checks compatibility and does not measure latency.

### NDI PTZ or VISCA?

Keep **NDI PTZ** if the camera responds promptly and stops cleanly. If you see lag, leave the video on NDI and switch only the control to **VISCA IP · Direct → TCP** if the camera accepts raw TCP. Use **Traditional → TCP** for position feedback and travel limits. Direct sends fewer duplicate commands. That alone cannot predict how quickly your lens will move.

### TCP or UDP?

Match the camera first. If it accepts both, start with **TCP**. It retransmits lost data, which can delay later commands on a poor link. **UDP** skips retransmission. A missed speed change or Stop can leave the camera moving. Choose UDP if required or if a repeatable test shows smoother response and reliable stops.

For a fair test, disable tracking, keep the camera in view and use the same zoom and slow pan speed. Record ten short pans per connection. Compare how late motion starts, how far it drifts after release and the worst delay. Reject a connection if it ever misses Stop. If all choices lag similarly, check video delay before changing the motor settings again.

**Ethernet and Wi-Fi carry the same IP commands.** Prefer Ethernet for consistent timing. The control cable can differ from the video cable. For example, receive NDI video and control the motor over USB serial.

| Under Properties → PTZ connection | When to choose it |
| --- | --- |
| USB · VISCA serial | A dedicated serial connection. Match the baud rate to the camera. A USB video cable alone may carry no control. |
| VISCA IP · Direct → TCP | Try first for continuous tracking on a raw TCP camera without software limits. Sends changes immediately and skips duplicate speed steps. Default port 5678. |
| VISCA IP · Direct → UDP | For cameras expecting raw UDP. Keeps moving updates, skips repeated idle commands briefly and repeats Stop. Default port 5678. |
| VISCA IP · Traditional → TCP | Compatibility fallback. Choose this for position feedback, travel limits or a camera that needs both commands on each update. Default port 52381. |
| VISCA IP · Traditional → UDP | Same full command pairs over raw UDP. Position checks depend on camera support. Default port 52381. |
| NDI PTZ | Try first if your NDI camera already offers motor control. |
| ONVIF | Useful for cameras with ONVIF PTZ. Check control port and credentials. |

With tracking travel limits configured, movement pauses if position feedback is unavailable. The status shows **paused for position feedback**. Check the control address, transport and position support. Travel limits apply only to automated tracking commands. Manual controls and presets operate independently.

**Enter the camera's actual control port**, for example `camera.local:5678`. The defaults are app presets. Match the camera's raw VISCA mode. Neither profile in this menu adds the [Sony IP packet header](https://pro.sony/s3/2022/09/03065933/VISCA_Command_List_v4.pdf). Both remember their transport separately. Auto uses Traditional TCP when it selects network VISCA.

**UDP ready** means a local socket opened. It cannot confirm that a camera is listening. Repeating Stop cannot guarantee delivery. Check motion, direction and Stop with the camera in view before enabling tracking. Use TCP when both are available unless testing shows a reason to switch.

[Direct reduces repeated commands](research/live-hardware.md#direct-visca-command-counts) and uses a shorter socket timeout. Motor speed depends on camera firmware and mechanics. Compare the same source, zoom, speed and pan distance. Measure command to first visible movement and stop to rest over repeated trials, including the slowest responses.

See the [side-by-side replay](research/live-hardware.md#auto-crop-and-hybrid-comparison), [desktop release check](review/next-release.md), [live camera and OBS tests](research/live-hardware.md) and [clip benchmarks and memory fixes](research/live-capacity.md).
