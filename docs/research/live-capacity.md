# Live camera capacity and memory tests

For setup and interpreting the numbers, see the [live camera guide](../live-cameras.md). For the later two-camera trials, see [live inputs, OBS and hybrid framing](live-hardware.md).

## Results on one Apple M4 Pro, 48 GB

Start with **eight 720p30 inputs** on this test setup. Twelve kept the video moving but fresh person detections slowed to about half rate. A camera following a fast-moving subject can miss motion at that interval. Choose the limit by tracking accuracy and frame age in your own scenes.

These are separate runs of the actual Qt wall using four repeating clips, including the same content on several inputs. Each feed decoded video locally and had its own tracker. Auto used YOLO11n on Core ML. Face recognition used the CPU. Pose overlays were enabled. The demo selects the tallest detected person once per input and uses digital framing on the face clips. Some distant crowd scenes had no usable target. There was no physical camera, motor, external OBS receiver or network load in the runs.

| Inputs | Run | Capture fps | Tracking fps | Fresh scans/s | Frame age | Drawing per tile | App memory at last sample |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 66 s | 30.0 | 30.0 | 30.0 | 17.2 ms | 1.08 ms | 2.09 GiB |
| 12 | 92 s | 30.0 | 29.7 | 15.3 | 19.0 ms | 1.11 ms | 2.45 GiB |

Medians pool per-camera samples every two seconds after 20 seconds of warm-up. Rates use roughly one-second windows. Frame age is a rolling mean, drawing is a smoothed wall time. The 5th percentile of sampled tracking rates was 29.6 fps for eight and 25.5 fps for twelve. The 95th percentile of sampled frame ages was 21.9 ms and 36.6 ms respectively. These are **not** per-frame percentiles or glass-to-glass latency. Short warm-up dips were excluded. Face scans run independently and less frequently than person detection. The last sample of the eight-feed run showed 1.3–2 face scans/s on populated feeds.

The Fast detector graph alone took 2.98 ms on Core ML vs 14.25 ms on CPU in a separate acceleration test. Do not multiply this isolated throughput by camera count. Decoding, preprocessing, competition for the accelerator, tracker costs and outputs all matter.

## What was leaking

**RAM.** With changing images, ONNX Runtime 1.24.1 on this Apple Silicon host grew from 290 MiB after pass one to 2,199 MiB after pass 65. Decode-only and static frame repetition missed the problem. The detector alone reproduced it. Changing arena and thread settings did not solve it. This matches the [upstream changing-input MLAS/KleidiAI report](https://github.com/microsoft/onnxruntime/issues/28231). The arm64 Mac dependency now pins 1.32.0. Other platforms retain their own runtime pins.

For the first 65 sampled frames from the face clip, both paths returned 65 faces. The largest box coordinate difference was under 0.0001 pixels and the minimum pairwise embedding cosine was above 0.999997. Median/p95 pass time changed from 105.1/111.4 ms to 62.8/63.3 ms, comparing the old loader and runtime with the new ones together. No image size or recognition threshold was lowered. This checks one clip, without ground-truth identity swaps, occlusion recall or motor stability scores.

A separate 500-pass run found 500 faces. Physical footprint was 349.2 MiB at pass 21 and 347.7 MiB at pass 500. Median/p95 was 62.1/63.5 ms. Four cameras stopped and restarted four times in 138 seconds. Running footprints just before those stops were 1,401, 1,352, 1,312 and 1,391 MiB. The final running sample was 1,380 MiB. Allocators and native libraries can retain memory after a stop. These short runs cannot rule out slower leaks.

**Storage.** The experimental model-server path omitted the [Core ML compiled-model cache](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html). Successive spawned workers left about 20.7 MiB of temporary model data each. The tested Apple Silicon runtime now shares a versioned cache and uses a build-time file lock. Loading the previous runtime's compiled graph caused video without tracks. A fresh version directory restored detections. Six concurrent/restarted child builds from an empty cache detected the person and left zero new worker scratch directories. The process and supervisor regression groups also left the scratch count unchanged. The persistent cache used 44 MiB in the desktop tests. Older runtimes retain the uncached child workaround.

Mark evicts old completed transcodes after builds with a 1 GB target, excluding in-progress files and the new build. One oversized output can exceed the target. The default opt-in telemetry log stops at 256 MiB. A new AutoPTZ face download removes its own new ZIP after verifying the required model files are present. Existing archives, shared temporary folders and previous runtime caches are never swept by the application.

## Scheduling decisions

- The shared face network takes one call at a time. Dividing its CPU threads by eight penalized every waiting camera. The new automatic budget is at most four threads, still honoring explicit hardware preferences. See [ONNX Runtime threading controls](https://onnxruntime.ai/docs/performance/tune-performance/threading.html). In two eight-input trials, median reported face work on the face, pedestrian and cinematic feeds over seconds 20–64 fell from 153.2 to 69.5 ms. The faster run ended about 160 MiB higher. These are timing samples from different sessions, not a controlled power test.
- A waiting camera refreshes the frame and matching tracks when it gets the face model. Expensive inference runs outside the target lock. Changed targets, changed stacks and late results are checked before committing. Trackers and appearance templates stay separate even when the networks are shared.
- Each enabled output has its own replaceable frame slot. Slow consumers skip frames, following the bounded-queue pattern in [GStreamer appsink](https://gstreamer.freedesktop.org/documentation/app/appsink.html). Keep checking upstream buffers and drops with [NDI receiver statistics](https://docs.ndi.video/all/developing-with-ndi/sdk/ndi-recv). The output timing regression covers input jitter and blocked senders, without measuring a real driver.
- [Triton dynamic batching](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html) illustrates the tradeoff between batch fill and waiting time. The live path uses concurrent detector calls. Waiting for a batch would add delay and require a compatible model. The experimental scheduler requires an explicitly injected timestamp-aware tracker. It is disabled for normal BoxMOT tracking.

## Repeat the measurements

Run from the project root in the activated environment. Use the tracking extra for BoT-SORT and install Buffalo L through Manage Models for the face test.

```bash
python -m autoptz --bench --bench-tier fast
python -m tools.bench.face_soak --passes 500
python -m tools.bench.live_wall --cameras 8 --seconds 66 --snapshot wall.png
python -m tools.bench.live_wall --cameras 12 --seconds 92
python -m tools.bench.live_wall --cameras 4 --seconds 138 --cycle
```

The face test samples every third frame, loops at EOF and excludes two warm-up calls from latency. It saves no face images or embeddings. The wall emits JSON samples with memory in MiB and overlay cost in ms. Camera arrays are ordered as capture fps, tracking fps, detector passes/s, frame age in ms, tracks, targets, face work in ms, control backend, model filename, face wait in ms, face scans/s, local virtual camera writes/s and state, estimated source drops, current target ID, width and height. The snapshot can briefly interrupt the GUI.

For acceptance on real hardware, repeat with distinct live feeds and actual outputs. Record wrong-person switches, time to reacquire, stationary jitter, source drops and visible motion delay at each camera count. Test a disconnected feed and a slow receiver. Compare sustained memory after warm-up and several restarts over a full production-length session.
