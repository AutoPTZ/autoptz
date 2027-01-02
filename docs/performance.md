# Performance & cross-platform acceleration

The whole product is real-time, so inference speed and stability matter. AutoPTZ
runs detection/pose through **ONNX Runtime**, which selects the best **execution
provider (EP)** for your hardware and tunes the session per EP.

See [camera count and memory measurements](research/live-capacity.md) and [interpreting the live rates](live-cameras.md).

## What's automatic

`engine/runtime/inference.py:make_session()` builds every session with:

- **Full graph optimization** (`ORT_ENABLE_ALL`).
- **Per-EP acceleration options:**
  - **CoreML** → `MLProgram` + `MLComputeUnits=ALL`.  On Apple Silicon the
    Neural Engine / GPU handles most ops in FP16.  On Intel Macs there is no
    ANE; the realistic path is the CPU (the AMD GPU may handle some ops via
    Metal, but FP32 is the effective precision — not FP16).
  - **TensorRT** → FP16 + a **persistent engine cache** so the multi-minute
    engine build happens once, not every launch, plus a timing cache.
  - **CUDA** → cuDNN heuristic conv-algo search.
  - **DirectML** → device selection.  The FP32 ONNX model is passed through
    as-is; DirectML does not auto-convert to FP16, so effective precision is
    FP32.
  - **OpenVINO** → `AUTO` device, FP16 hint.  The resolved device depends on
    the runtime environment; on machines without a discrete GPU or NPU the
    device falls back to CPU and effective precision is FP32.
- **Thread capping** — intra-op threads default to `cores ÷ cameras` so several
  camera workers don't oversubscribe the CPU.
- **Safe fallback** — a provider that rejects its options is retried bare, and any
  GPU failure downgrades to CPU. Each step is logged with the effective EP +
  precision, surfaced in the **Camera Info** panel and the **About** dialog.

## Choosing an accelerator

Use `python tools/install.py --dry-run` to see what will be installed. The tool
keeps the ONNX Runtime swap explicit because only one `onnxruntime*` wheel should
be installed at a time:

| Target | Install | EP order | Effective precision |
| --- | --- | --- | --- |
| Apple Silicon | `python tools/install.py` | CoreML → CPU | FP16 (ANE/GPU via MLProgram) |
| Intel Mac | `python tools/install.py` | CoreML → CPU | FP32 (no ANE; CPU is the realistic path; AMD GPU may handle some ops) |
| Windows default | `python tools/install.py` | DirectML → CPU | FP32 (FP32 model passed through, no auto-convert) |
| Windows / Linux + NVIDIA | `python tools/install.py --accelerator nvidia` | TensorRT → CUDA → CPU | FP16 + engine cache |
| Intel CPU/iGPU (any OS) | `python tools/install.py --accelerator openvino` | OpenVINO → CPU | FP32 (CPU device common; GPU/NPU device = FP16 hint) |
| CPU only (any OS) | `python tools/install.py --accelerator cpu` | CPU | FP32 |

Overrides (per the supervisor → env wiring): `AUTOPTZ_FORCE_EP`,
`AUTOPTZ_PRECISION` (`auto`/`fp32`/`fp16`/`int8`), `AUTOPTZ_ORT_INTRA_THREADS`.
These are also exposed as `HardwarePrefs` (`force_ep`, `precision`,
`intra_op_threads`).

### INT8 (opt-in)

Setting `precision = "int8"` runs a **dynamically-quantized** detector
(`ModelManager.ensure_detector_int8` caches a `*.int8.onnx` ~¼ the FP32 size). It
can speed up CPU inference but, for YOLO's conv-heavy graph, the win is modest and
it can cost a little accuracy — so it's **opt-in**, not a default. Measure it on
your footage first: `python tools/bench/ep_compare.py --precision int8`. It falls
back to FP32 automatically if quantization fails.

### RT-DETR (drop-in)

The detector's pre-NMS parser already understands RT-DETR's (NMS-free) COCO
output. The in-app detector tier only offers the YOLO11 sizes, so to try RT-DETR
export an `rtdetr-l`/`rtdetr-x` ONNX yourself (e.g. via Ultralytics) and point
`AUTOPTZ_MODEL_PATH` at it. Benchmark vs YOLO11 with `ep_compare`/`track_clip` on
your hardware before switching.

## Tuning for stability

1. Start with **Auto-set tracking rate** and a single output. Compare capture, fresh detections, frame age and receiver motion while the camera follows a moving person.
2. Turn off unused outputs or overlays. Preview drawings use UI time. Hiding them leaves the underlying analysis enabled.
3. If frame age keeps climbing, try **Fast** and retest distant subjects. A smaller model can miss people. **Scan rate → Auto** adapts detection frequency. Raising **Frame interval** leaves the tracker predicting between scans and can hurt reacquisition.
4. Limit input fps if the source outpaces processing. Keep the last setup that passed a crossing, an occlusion and a fast turn. Repeat with the app minimized.

See [measured output costs](research/live-hardware.md#local-link-cost) and [background testing](research/live-hardware.md#five-webcams-in-obs).

## Benchmarking your machine

`tools/bench/ep_compare.py` times every available EP through the *real*
`make_session` factory, so you measure exactly what the app uses:

```bash
python tools/bench/ep_compare.py --runs 50           # auto-resolves the cached model
python tools/bench/ep_compare.py --model path.onnx --precision fp16
```

It prints requested-vs-actual EP, mean/median latency, and FPS. Run it twice on
NVIDIA to confirm the TensorRT engine cache makes the second launch fast.

`tools/bench/track_clip.py` benchmarks the full detect + track pipeline (and
ID-stability metrics) on a recorded clip.

## Multi-camera throughput & the batching roadmap

The regular desktop mode shares the detector across cameras. Each camera updates its own tracker from its own stream. Face, pose and ReID each serialize access to their own shared network. Background face recognition chooses a fresh input after waiting for the model. In Auto, its CPU budget is one third of logical cores, rounded down and clamped to 1–4 threads. A manual thread setting overrides this choice.

The detector also supports compatible batched models. The default wall never waits for a full batch. See the [architecture](architecture.md) and [capacity experiment](research/live-capacity.md) for the tradeoffs.
