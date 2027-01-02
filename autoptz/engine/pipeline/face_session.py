"""Load the two known Buffalo L graphs without enumerating the whole pack."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_buffalo(root: str, threads: int, size: int) -> Any | None:
    pack = Path(root).expanduser() / "models" / "buffalo_l"
    detection, recognition = pack / "det_10g.onnx", pack / "w600k_r50.onnx"
    if not (detection.is_file() and recognition.is_file()):
        return None

    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    from insightface.model_zoo.arcface_onnx import ArcFaceONNX
    from insightface.model_zoo.scrfd import SCRFD

    def session(path: Path) -> Any:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    class BuffaloAnalysis(FaceAnalysis):  # type: ignore[misc]  # InsightFace ships no type stubs.
        def __init__(self) -> None:
            self.model_dir = str(pack)
            self.det_model = SCRFD(model_file=str(detection), session=session(detection))
            self.models = {
                "detection": self.det_model,
                "recognition": ArcFaceONNX(
                    model_file=str(recognition), session=session(recognition)
                ),
            }
            # Sessions are already CPU-only. Negative ctx_id rebuilds both.
            self.prepare(ctx_id=0, det_size=(size, size))

    return BuffaloAnalysis()
