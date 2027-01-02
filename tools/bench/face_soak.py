"""Time changing video frames with the installed Buffalo L pack. No downloads or saved faces."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil

from autoptz.engine.pipeline.identify import FaceRecognizer, insightface_root
from autoptz.engine.runtime.diagnostics import _proc_memory_bytes
from autoptz.engine.runtime.models import ModelManager


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=300)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.passes < 3 or args.threads < 1:
        parser.error("Use at least three passes and one thread")
    pack = Path(insightface_root()).expanduser() / "models" / "buffalo_l"
    if not ModelManager._face_pack_onnx(pack, "buffalo_l"):
        parser.error("Install Buffalo L in Manage Models first")
    model = FaceRecognizer(intra_threads=args.threads)
    if not model.available:
        parser.error(str(model.last_error))
    proc = psutil.Process()
    clip = Path(__file__).resolve().parents[2] / "autoptz/assets/mark_faces_30.mp4"
    capture = cv2.VideoCapture(str(clip))
    latencies = []
    found = 0
    try:
        for i in range(args.passes):
            for _ in range(3):
                ok, frame = capture.read()
                if not ok:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Cannot decode {clip}")
            start = time.perf_counter()
            faces = model.detect(frame)
            latencies.append((time.perf_counter() - start) * 1000)
            found += len(faces)
            if i % 20 == 0 or i == args.passes - 1:
                print(
                    json.dumps(
                        {
                            "pass": i + 1,
                            "memory_mib": round(_proc_memory_bytes(proc.pid, proc) / 2**20, 1),
                            "faces": found,
                        }
                    ),
                    flush=True,
                )
    finally:
        capture.release()
    if not found:
        raise RuntimeError("Model returned no faces for the entire clip")
    p50, p95 = np.percentile(latencies[2:], [50, 95])
    print(
        json.dumps(
            {
                "ort": ort.__version__,
                "threads": args.threads,
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
