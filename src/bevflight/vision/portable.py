"""ONNX Runtime inference. This module and the camera adapter need no PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..model import Land

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def inputs(rgb: np.ndarray, matrices: np.ndarray) -> dict[str, np.ndarray]:
    """Pad missing history with invalid projection matrices, not repeated evidence."""
    if rgb.ndim != 5 or rgb.shape[1:] != (2, 64, 96, 3) or not 1 <= len(rgb) <= 3:
        raise ValueError("expected one to three pairs of [2,64,96,3] RGB images")
    if matrices.shape != (len(rgb), 2, 4, 4):
        raise ValueError("expected [T,2,4,4] calibrations")
    x = np.zeros((1, 3, 2, 3, 64, 96), np.float32)
    x[0, -len(rgb) :] = rgb.transpose(0, 1, 4, 2, 3)
    relative = np.zeros((1, 3, 2, 4, 4), np.float32)
    relative[0, -len(rgb) :] = matrices @ np.linalg.inv(matrices[-1:])
    return {"rgb": x, "relative": relative}


class PortablePredictor:
    """CPU backend; one instance may be reused across independent flights."""

    def __init__(self, path: str | Path = ASSETS / "temporal.onnx", threads: int = 1):
        import onnxruntime as ort

        if threads < 1:
            raise ValueError("threads must be positive")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def __call__(self, rgb, matrices):
        logits, depth = self.session.run(None, inputs(rgb, matrices))
        labels = logits[0].argmax(axis=1)
        valid = labels != len(Land)
        return np.where(valid, depth[0], 0.0), np.where(valid, labels, Land.OTHER)
