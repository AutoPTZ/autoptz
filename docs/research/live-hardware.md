# Live cameras, OBS and hybrid framing

Use [Framing + PTZ](../live-cameras.md#framing--ptz) for setup. The [earlier clip-only trials](live-capacity.md) cover detector acceleration and the first memory fixes.

## What was connected

A MacBook Pro M4 Pro with 48 GB received its built-in camera and an iPhone Continuity Camera at 1920×1080. The remaining tiles decoded local 720p clips. They represent compute load only. Network transport, distinct crowds and multiple USB controllers would change capacity. OBS Studio 33.1.0 displayed the MacBook feed in an isolated local scene. Recording and streaming stayed off. The motorized NDI source was unavailable and no USB serial motor was attached.

## Camera count

**Start at six feeds for responsive tracking.** Eight worked for a longer run, with occasional dips in fresh detections. Nine put the built-in camera down to 21.8 fresh scans/s even while the wall median stayed high. At ten the detector regularly skipped frames.

| Feeds | Sample window | Tracking fps | Fresh scans/s | Fresh scans/s, low 5% | Frame age | Frame age, p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 253 s | 30.0 | 30.0 | 29.5 | 14.4 ms | 18.9 ms |
| 8 | 1,095 s | 29.9 | 29.9 | 14.9 | 18.8 ms | 28.9 ms |
| 9 | 46 s | 29.8 | 29.2 | 14.8 | 20.8 ms | 33.6 ms |
| 10 | 78 s | 29.7 | 16.6 | 7.9 | 18.8 ms | 36.9 ms |

At eight feeds, median fresh detection rates were 29.7 on both cameras. Fifth percentiles were 14.5 on the MacBook and 14.6 on the iPhone. The median overlay draw cost was 1.02 ms per tile on the UI thread. Hiding drawings can free UI time. It does not disable pose or face analysis.

With OBS open, a second local reader received 8,958 frames from OBS Virtual Camera over 300 seconds, or 29.86 fps. Comparing consecutive 48×27 grayscale samples in memory gave 29.8 changed frames/s on average across five-second windows. The slowest window measured 26.55. Sensor noise can change pixels even in a still scene. This measures local delivery and cannot measure OBS rendering delay or a broadcast encoder.

In a separate 35-second check, OBS displayed two local Browser Sources together. One showed the MacBook camera and the other used a tracking clip after the iPhone disconnected. Independent readers measured 29.98 and 29.95 fps from the two links. These rates measure local video delivery. They exclude OBS composition and display latency. See [OBS setup](../live-cameras.md#sending-video-to-obs) for adding each source and refreshing it after a restart.

The app used YOLO11n on Core ML, stable tracking, pose, face recognition and body matching. Samples came from the Qt wall every two seconds. Frame age is a rolling local measurement through tracking. The table shows the median and 95th percentile of these samples, pooled over tiles. A 30 fps camera supplies a new frame every 33.3 ms. The figures exclude source buffering, display delay and lens travel.

The six-feed baseline ran before the ReID change, with fewer people visible on the phone. Nine and ten were short load tests with other diagnostic work on the Mac. Eight was a longer run after warm-up. A test suite started near the end of its sample window. Scenes changed between trials. Sampled lock IDs changed when people disappeared and reappeared. These runs cannot establish a maximum with unchanged identity accuracy.

## Resource checks

The eight-tile session lasted 20 minutes. Across 547 samples after 105 seconds of warm-up, macOS physical footprint went from 1,556.2 to 1,607.6 MiB, peaking at 1,647.6 MiB. It was 1,555.5 MiB after the first 15 minutes of that window. The increase came late. The separate raw resident count rose from about 3,322 to 3,921 MiB. The two metrics count different memory. A vmmap snapshot around minute 18 confirmed a 1.5 GiB footprint with a 1.6 GiB peak. The reason for the RSS increase remains open. Check both over a production-length session before ruling out slower growth.

AutoPTZ Application Support grew by 9,414 bytes over the full session. Two sets of three small test reports account for the change. The window tests now write to temporary storage. OBS Application Support stayed at 453,569 bytes. The isolated demo database and its SQLite side files grew from 469,496 to 560,136 bytes after warm-up, including a write-ahead log. The demo exited normally and its entire database directory was verified gone. These measurements exclude unrelated OS caches and the benchmark logs in the test directory.

The original Apple GPU body-matching run grew from 140,978 to 227,230 live NSMutableArray objects in two heap snapshots. A ten-input CPU body-matching trial showed 3,152 then 3,148 about 85 seconds apart. A detector-only check did not reproduce the growth. Profiling pauses affected the earlier GPU trial, which is excluded from the table.

The CPU path kept the same OSNet weights. In isolated 300-call blocks on this machine, median single-crop times were 6.4–8.7 ms for CPU with two threads and 19.0–19.7 ms for MPS. Two-crop batches were closer. Across 90 crops from a bundled clip, minimum cross-device embedding cosine exceeded 0.999999 and pair similarity changed by less than 0.000001. This is a numerical regression check. No labeled identities were used. The CPU setting is the new Apple Silicon default. Explicit MPS and CUDA choices remain available.

## What the design borrows

- [Tesla's Q1 2024 update](https://www.sec.gov/Archives/edgar/data/1318605/000095017024046895/tsla-ex99_1.htm) describes V12's end-to-end vision approach. Its [Q4 2024 update](https://ir.tesla.com/_flysystem/s3/sec/000162828025002993/tsla-20250129-gen.pdf#page=12) reports reducing input-to-control latency alongside a controller redesign in V13. Here the transferable idea is to measure the full response loop. We retain explicit target locks and motor safeguards. The crop now uses elapsed time so switching between preview and OBS does not change easing speed.
- [NVIDIA DeepStream tracker sub-batching](https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvtracker.html) separates blocking work across thread groups. AutoPTZ keeps independent tracking state and shares expensive models. A busy pose session can reuse valid keypoints for one extra frame period. A rejected pose no longer causes immediate duplicate inference or clears the previous good torso on the next tick. A new target gets a fresh estimate. Software-only framing skips motor compensation.
- [Panasonic automatic tracking](https://eww.pass.panasonic.co.jp/pro-av/support/content/download/DEF/soft/man/1128/OperationManual_AutoTracking_EN.pdf#page=21) separates desired position and size. Hybrid mode uses the full sensor for tracking and a second, moving window for output. The motor responds to the desired composition on the sensor. Feeding the rendered crop back into the controller could hide motion until the crop hit the frame edge. Optical zoom stays optional.

## Motor simulation

Run `python -m tools.bench.framing_replay`. A virtual head follows a horizontal sinusoid of ±22° for 16 seconds, then holds for four seconds. The simulation uses 30 fps, 120 ms motor inertia, exact target positions, no velocity feed-forward, a fixed optical lens and a 1.5× crop in hybrid mode. Error is horizontal distance from the output centre as a percentage of output width.

| Command delay | Motor only, p95 | Hybrid, p95 |
| ---: | ---: | ---: |
| 80 ms | 23.27% | 11.76% |
| 180 ms | 25.12% | 14.50% |
| 300 ms | 27.58% | 18.13% |

Neither mode clipped the simulated box. Pan travel was unchanged. This tests the output composition only. It cannot prove physical motor stability, vertical tracking, identity recovery or optical zoom behavior. A separate pseudo-terminal test verified encoded VISCA pan, tilt, zoom and stop bytes at a configured 115200 baud.

## Reproduce

Activate the project environment. Choose **OBS Virtual Camera** as a video input in OBS. Use exact device names from the camera menu. The first named camera becomes the local output. Unfilled tiles use clips. The demo uses temporary settings and selects the tallest tracked person once per tile. Leave the motor disabled during the automatic selection test.

```bash
python -m tools.bench.live_wall --cameras 8 --seconds 600 \
  --usb "MacBook Pro Camera" --usb "Your iPhone Camera" --obs
```

For a separate macOS receiver check while OBS is open, the following command decodes to a null sink. Read the actual received frame count divided by elapsed video time. A device's advertised rate and the OBS canvas rate can both differ from the camera rate.

```bash
ffmpeg -hide_banner -f avfoundation -framerate 60 -pixel_format uyvy422 \
  -i "OBS Virtual Camera:none" -t 300 -an -fps_mode passthrough -f null -
```

## Auto Crop and Hybrid comparison

Run the replay in a temporary desktop window. Use the system webcam switch only when the OBS driver is free. Close the window to remove the replay and its temporary database.

```bash
python -m tools.bench.live_wall --compare --motor-delay 180 --seconds 0
python -m tools.bench.live_wall --compare --motor-delay 180 --obs --seconds 90
```

The two views share the same walking path on frames 250–420 of the bundled pedestrian clip. Each uses a 1120 × 630 window into a larger recording with a fixed 2× digital crop. The Hybrid view can pan its window across the recording. The fixed view cannot see beyond its starting edges. Both consume interpolated coordinates measured from the same walker every ten frames. The comparison uses the app's crop smoother, control loop and virtual motor. AutoPTZ plays the rendered pair as a single camera. The live detector on that tile sees both views. Its people count is unrelated to the measured path.

| View | Motor delay | Horizontal offset, p95 | Change in pan step, p95 | Frames clipped |
| --- | ---: | ---: | ---: | ---: |
| Auto Crop | None | 73.6% | 1 px | 36 of 171 |
| Hybrid | 80 ms | 8.6% | 3 px | 0 |
| Hybrid | 180 ms | 9.3% | 2 px | 0 |
| Hybrid | 300 ms | 9.8% | 2 px | 0 |

Offset is the absolute horizontal distance between the walker and the output center, divided by the output width. A value over 50% places the center of the walker outside the picture. Clipping counts frames in which any part of the 72-pixel-wide reference box leaves the crop horizontally. The step change is the absolute second difference of the crop center in original recording pixels, sampled at 30 fps. Smaller changes indicate gentler acceleration. A view that stops panning at an edge also scores well on this metric. In this walk Hybrid kept up with a wide crossing while Auto Crop moved more gently. These numbers exclude reacquisition, optical zoom, physical backlash and network delay.

The 30-minute single-replay run used one local OBS Browser Source and the system webcam together. A separate AVFoundation reader received 2,695 frames over 90 seconds (29.94 fps). Some output timestamps repeated. The full OBS render and end-to-end delay were not measured. From minute two, the app memory reading went from 708.9 to 714.2 MiB and peaked at 736.7 MiB. The temporary SQLite files grew from 230,536 to 403,576 bytes, then stayed unchanged for the final 14 minutes. This run cannot rule out a leak on a larger wall.

The saved LEFT control endpoint timed out. Repeated NDI discovery returned no cameras. macOS reported no USB serial motor. VISCA UDP sent separate movement, zoom and stop datagrams to a loopback receiver. Physical stop behavior, delivery under packet loss and compatibility with the Vaddio remain unverified.

## Mac webcam and preview checks · January 1, 2027

The Mac saw its built-in and Desk View cameras and OBS Virtual Camera. Two seven-second NDI discovery checks returned no sources. No motor movement, stop latency or physical PTZ accuracy was measured in this session.

### Four inputs and two OBS sources

The Qt app ran for eight minutes with a 1080p MacBook camera and three looping 720p clips. The OBS **AutoPTZ Two Feeds** scene received the MacBook and face clip over independent loopback Browser Sources. Both reported one reader continuously from 104 through 480 seconds, sampled every two seconds. No video was streamed or recorded. This run predates the monitor resize and distant-person changes below.

| Input | Median tracking updates/s | Median fresh scans/s | Local tracking age p95 | Median overlay cost per paint |
| --- | ---: | ---: | ---: | ---: |
| MacBook | 30.0 | 30.0 | 15.2 ms | 0.75 ms |
| Faces | 30.0 | 30.0 | 13.6 ms | 0.79 ms |
| Crowd | 30.0 | 30.0 | 16.0 ms | 0.42 ms |
| Pedestrians | 30.0 | 30.0 | 15.2 ms | 1.18 ms |

The face clip had a selected target in all 189 samples. The MacBook reported no person. The crowd clip had no live tracks in these snapshots and the pedestrian clip had visible people but lost its initial target. A tracker update can return no boxes. Local age excludes the sensor, network, motor and display. The counts do not establish identity accuracy.

During the two-reader interval, first and last minute median app RSS measured 1,293.7 and 1,295.3 MiB. Peak sample was 1,317.9 MiB. Temporary camera database files stayed at 374,736 bytes. During the eight-minute run the AutoPTZ application support directory measured 601,689,284 bytes at all sampled points. A separate YOLO11s comparison 55 seconds later compiled a 76,287,365-byte Core ML cache. Repeating that comparison kept the directory at 677,976,649 bytes. This does not rule out slow leaks or resolve the prior eight-input memory finding.

### Coverage and motion

On the first 300 frames of `mark_crowd_30.mp4`, the local YOLO11n Core ML detector found many small boxes below BoT-SORT's 0.60 track initiation threshold. Feeding the same clip through the app's Tracker with a 5% minimum height gave at least one live track on 31 frames at default settings and 244 with **Find distant people**. The option lowers the new-track and high association thresholds to 0.40 and requires three fresh observations before exposing a weak candidate. Higher coverage can include false positives or short-lived tracks. It stays off by default. No detector weights or identity thresholds changed.

The crop now eases its centre independently of its zoom. An off-axis zoom previously moved the held axis because its corner and size were smoothed at different rates. Motion lead is normalized to a 30 Hz time base. Run `python -m tools.bench.framing_replay` to check simulated delays and `python -m tools.bench.live_wall --cameras 3 --preview --distant --seconds 120` to inspect the wall and the clean shot.

### Monitor cost and webcam producer

A single-thread OpenCV microbenchmark ran 220 calls per case and discarded 20 warm-up calls. A 1920 × 1080 frame fed a 1280 × 720 monitor stub. Median full-view processing dropped from 12.43 to 1.76 ms. A 1421 × 799 crop dropped from 14.82 to 1.52 ms. The monitor uses linear interpolation for reductions up to 2×. Fine detail can look slightly different. Published shots retain the existing export interpolation. This benchmark excludes the final shared-memory copy and display.

The [camera companion](../mac-webcams.md) built and registered four source/sink pairs in process. Its queue test checked 7,200 distinct frame submissions and rejected 7,200 attempts to overwrite occupied queues. The installed OBS camera provided a separate transport test. A temporary build of the same producer used OBS's device ID and 1920 × 1080 BGRA format. It accepted 1,200 synthetic frames over 40 seconds. After startup, a separate FFmpeg AVFoundation reader measured 29.95–30.07 changed frames/s. This test found and fixed an empty queue caused by registering a null callback. No AutoPTZ system extension was activated. This earlier prototype was superseded by the per-source version below.

### Five simultaneous local links and dynamic webcams

A later 200-second run used the real Qt wall with one MacBook Pro Camera at 1920 × 1080 and four looping clips at 1280 × 720. A separate HTTP reader counted complete JPEG payloads on each loopback link. Neither OBS nor a virtual camera driver was needed to receive the five links. Each source also requested a native Mac webcam. All five reported that AutoPTZ Cameras needed enabling. This run includes the cost of retrying those requests and excludes the cost of streaming through the extension.

After 30 seconds of warm-up, each link had one reader in all 86 samples. Every tile reported median capture and tracker rates of 30 fps.

| Source | Received frames/s | Local tracking age, median | 95th percentile | Median overlay paint |
| --- | ---: | ---: | ---: | ---: |
| MacBook | 29.98 | 11.1 ms | 14.7 ms | 0.80 ms |
| Faces | 29.99 | 11.8 ms | 14.5 ms | 0.72 ms |
| Crowd | 29.99 | 14.9 ms | 16.6 ms | 0.41 ms |
| Pedestrians | 29.99 | 13.7 ms | 15.9 ms | 1.05 ms |
| Cinematic | 29.98 | 10.4 ms | 12.9 ms | 0.92 ms |

Faces and Cinematic each had a selected target in 86 of 86 samples. The other three had none during this interval. A selected target alone cannot establish identity accuracy. Reader counts exclude display delay and do not check frame uniqueness.

App RSS went from 1,422.1 to 1,419.2 MiB and peaked at 1,455.8 MiB after warm-up. First and last minute medians in that interval were 1,423.5 and 1,426.1 MiB. Temporary SQLite files grew from 490,096 to 506,576 bytes. This short run cannot rule out gradual growth.

The updated Mac companion registered 24 on-demand cameras in process and exercised removal, duplicate requests and renaming. The sender checked 14,400 frames across eight queues and dropped 14,400 excess writes. The universal extension, host and sender each contain x86_64 and arm64. The extension still requires a signed installation to measure real receiver capacity. Windows and Linux tests used driver doubles.

### Raw VISCA response handling

A missing position reply used to block a loopback test for 2.00 seconds. The raw reader now waits up to 80 ms per inquiry before yielding to the command loop. In 25 trials with a silent UDP peer, the interval from starting the unanswered pan/tilt inquiry through receiving both Stop datagrams measured 87.2 ms median and 90.2 ms maximum. A separate TCP test sent split position replies mixed with movement acknowledgments. Run `python -m pytest tests/test_visca_ip_udp.py tests/test_ptz.py` to check these paths.

No NDI cameras or USB serial adapters appeared in the follow-up discovery check. These measurements describe local protocol behavior. Physical response, lens motion and stopping distance still require the camera.

### Signed Mac webcam test

On January 1, 2027 the development companion was provisioned, installed in Applications and enabled in macOS. The desktop app ran five clip tiles with one **Create webcam** output each. Five separate FFmpeg processes opened the cameras by name through AVFoundation at 1280 × 720. The receivers scaled to 160 × 90 for in-memory comparisons and did not record video. No OBS driver was involved. AutoPTZ's own input list excluded all five devices.

| Clip | Frames over 120 seconds | Received fps | Changed samples per second |
| --- | ---: | ---: | ---: |
| Faces 1 | 3,580 | 29.83 | 29.78 |
| Crowd Crossing | 3,582 | 29.85 | 29.78 |
| Pedestrians | 3,577 | 29.81 | 29.75 |
| Cinematic People | 3,586 | 29.88 | 29.83 |
| Faces 2 | 3,588 | 29.90 | 29.83 |

Changed samples count the first frame and subsequent byte changes. They include differences caused by resizing and exclude repeated frames. These are five system devices driven by four different clips with a repeated Faces clip. The test does not establish capacity for five physical cameras, identity accuracy or end-to-end latency. A separate 25-second receiver reconnect to device five alone delivered 737 frames. The other four devices stayed available and idle.

During simultaneous reception the app reported a median tracker update rate of 29.9–30.0 fps across tiles and median local tracking ages of 12.3–19.7 ms. In 60 two-second samples during delivery, median app memory over the first and last 30 seconds was 1,395.8 and 1,392.9 MiB. Peak was 1,423.5 MiB. These app measurements use macOS physical footprint and exclude the extension and receivers. Temporary database files grew by 49,440 bytes. The extension itself showed about 30 MiB RSS with active readers and 16 MiB after disconnect. The duration cannot exclude a slow leak.

In a separate background test, a windowless harness feeding five synthetic cameras sequentially through a single thread received 19.05–19.40 fps per device over 60 seconds. All five delivered their distinct expected colors. The desktop app has a sender per camera. This comparison changes both the threading model and window state. It does not isolate the cause of the difference. See the later [minimized OBS run](#five-webcams-in-obs).

Headless child processes need to dispatch the main Core Foundation run loop to see newly registered devices. A child command loop without this step stayed at **Waiting for macOS** while the same camera was already visible to another process. The updated command loop delivered a sample to the installed extension. The full desktop app already runs a native event loop.

### Local link cost

On the same M4 Pro, a single local reader was simulated by setting the viewer count on the real browser sender. Four bundled clips each supplied 120 measured 1280 × 720 frames after 15 warm-up frames. The sender used JPEG quality 88. Per-clip median thread CPU time ranged from 1.81 to 1.96 ms per frame to encode. A separate OpenCV decode on that thread took 2.17 to 2.34 ms. Median sizes ranged from 137 to 172 kB. Decoding in a browser can differ. This excludes capture, resizing, HTTP transfer and rendering.

At 30 fps that is roughly 5–6% of one CPU core per active shot just to encode. Multiple viewers of the same link share the encoding. Each decodes its own copy. A native webcam skips JPEG compression and decompression and still needs pixel conversion and driver delivery.

### Five webcams in OBS

On January 2, 2027, we tested the [signed RC2 build at 1a81a5e](https://github.com/AutoPTZ/autoptz/actions/runs/53338823806) with the embedded camera extension on Apple Silicon. OBS displayed five clip sources together. With AutoPTZ minimized, five additional AVFoundation readers received 8,901–8,951 frames each over 300 seconds (29.67–29.84 fps). Foreground rates over 150 seconds were 29.84–29.99 fps. These numbers measure the readers, not OBS rendering, physical camera capacity or tracking latency. This build predates the latest Auto Crop changes.

On Apple Silicon, OBS 33.1 used five Video Capture Device sources at once. The Qt app ran minimized with four distinct clips and a second Faces instance. No streaming or recording. Each webcam delivered 1280 × 720 video with independent sender threads. The app tracks each accepted write. This measures sender throughput. OBS's canvas fps cannot establish source freshness or end-to-end latency.

In one continuous minimized run, per-camera averages were 29.77–29.86 writes/s over seconds 24–148, then 29.99–30.00 over seconds 158–408 with a latency-sensitive macOS activity. The order was fixed. This small improvement does not explain the separate 19 fps single-thread test. The production sender starts the activity on repeated successful writes and releases it on sustained backpressure or close. The operating system may still sleep.

Replacing the extension disconnected all five devices. In one upgrade macOS reported the extension enabled after its service failed to start. A later signed update restored registration. Reopening OBS restored all five feeds. With the updated extension installed, restarting the producer twice with the same source IDs restored all feeds without restarting OBS. Connected readers get up to 15 seconds of black video during a brief producer interruption.

For a bounded background test with a temporary profile, run

```bash
python -m tools.bench.live_wall --cameras 5 --webcams --minimized --seconds 1800
```

Open each new camera in OBS once the devices appear. Record the time the last reader connects. Every two seconds, check `minimized`, `webcams`, `webcam_writes`, `mem` and `temporary_bytes`. Divide each counter change by elapsed seconds. Start a new interval when a sink restarts. New demos have fresh IDs. For restart testing use the same persistent profile or an isolated copy of the demo database. Keep a separate record of OBS and extension memory.

## Direct VISCA command counts

A local TCP listener and a UDP receiver captured raw commands on the same Mac. Each backend received 100 calls to `move_velocity` at 20 Hz. Pan was `0.31 + 0.15 * sin(i * 0.09)` for i from 0 to 99, tilt 0.12 and zoom zero. The counts include an explicit Stop and exclude close. Both receivers saw the pan/tilt and lens halt commands at the end.

| Profile | Commands | VISCA payload bytes |
| --- | ---: | ---: |
| Traditional TCP | 202 | 1,515 |
| Direct TCP | 63 | 480 |
| Traditional UDP | 202 | 1,515 |
| Direct UDP | 134 | 1,110 |

Direct TCP sent 69% fewer commands in this pan. It compares encoded steps per channel and allows an unchanged step through again on the next update after 150 ms. Direct UDP sent 34% fewer commands. Moving channels remain eligible every update. Repeated idle commands are reduced and Stop is duplicated. Neither profile adds a periodic sender. Network overhead, physical movement, packet loss and stop latency were outside this test. Pan, tilt and zoom changing simultaneously can leave much less room for savings.

See `tests/test_visca_ip_udp.py` for loopback checks of datagram boundaries, encoded steps and Stop. For hardware tests compare the same zoom, pan distance, camera firmware and port on both profiles.

## Five-output soak

An earlier development build submitted five native webcam streams on Apple Silicon for 103 minutes. Average accepted writes were 29.88–29.94 per second per output. During minutes 1–40 with the app minimized, sampled app footprint ranged from 1,332 to 1,366 MiB. After reopening the window it reached 1,936 MiB. The temporary settings database and its sidecars peaked at 1.3 MB.

This records sender throughput and a subset of storage. It cannot establish continuous OBS rendering, stable total disk use or absence of a memory leak. Repeat with the release installer and measure the receiving application separately.
