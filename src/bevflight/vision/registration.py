"""Optional local alignment of two land-cover conventions.

Inputs are seven broad area fractions per cell from an external survey.
The small convolutional model is trained only in the original training
districts. It reads neither the flight map nor any onboard cue or route.
At run time its output can modify only the road and water ranking fields.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..model import Land
from .cover import KINDS, support

CLASSES = (Land.OTHER, Land.ROAD, Land.WATER)


def aligned_support(kind, aerial, cover, estimate):
    """Retain mapped area, RGB evidence and local class agreement separately.

    Area and RGB are useful when one map omits a road or a small basin.
    Smooth the estimated agreement over one neighbouring cell to tolerate
    small planimetric shifts. Scores here are not calibrated probabilities.
    """
    import cv2

    if kind not in (Land.ROAD, Land.WATER):
        return aerial
    if estimate.shape != (*aerial.shape, 3):
        raise ValueError("incompatible spatial extent")
    agreement = estimate[..., CLASSES.index(kind)]
    nearby = cv2.dilate(agreement, np.ones((3, 3), np.uint8))
    agreement = np.maximum(agreement, 0.72 * nearby)
    area = support(kind, aerial, cover)
    if kind == Land.WATER:
        # An official basin may have no counterpart at this resolution.
        # A high RGB probability can still nominate it for visual checking.
        score = np.maximum(
            0.54 * area + 0.38 * agreement + 0.08 * aerial, 0.77 * aerial + 0.23 * agreement
        )
    else:
        score = np.maximum(
            0.36 * area + 0.38 * agreement + 0.26 * aerial, 0.86 * aerial + 0.14 * agreement
        )
    return np.clip(score, 0.0, 1.0).astype(np.float32)


class Registration:
    """One small fixed-size ONNX inference per requested 1 km tile."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        spec = self.session.get_inputs()
        if (
            len(spec) != 1
            or spec[0].shape != [1, len(KINDS), 200, 200]
            or spec[0].name != "fractions"
        ):
            raise ValueError("wrong model input")

    def __call__(self, x):
        if (
            x.shape != (200, 200, len(KINDS))
            or not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("invalid coverage")
        values = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32)
        p = self.session.run(["posterior"], {"fractions": values})[0]
        if (
            p.shape != (1, 3, 200, 200)
            or not np.isfinite(p).all()
            or not np.allclose(p.sum(1), 1, atol=1.0e-5)
            or p.min() < 0
            or p.max() > 1
        ):
            raise ValueError("invalid map prediction")
        return p[0].transpose(1, 2, 0)


class RegisteredGuide:
    def __init__(self, aerial, cover, model):
        self.aerial = aerial
        self.cover = cover
        self.model = model
        self.digest = hashlib.sha256(
            (aerial.digest + cover.digest + model.digest).encode("ascii")
        ).hexdigest()

    def probability(self, key, crop, kind):
        rgb = self.aerial.probability(key, crop, kind)
        if kind not in (Land.WATER, Land.ROAD):
            return rgb
        full = self.cover.read(key, (0, 0, 1000, 1000))
        prediction = self.model(full)
        x, y, rx, ry = (v // 5 for v in crop)
        return aligned_support(kind, rgb, full[y:ry, x:rx], prediction[y:ry, x:rx])
