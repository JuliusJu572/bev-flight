"""An optional residual head for moving camera pixels.

A column height is an envelope, not optical depth. Supply both hypotheses
and local agreement to a small dense encoder. Do not move a ray to a roof
merely because that roof and a facade occupy the same 5 m column.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import intersect, rig
from .rig_pair import Packet, Prediction, view_tensor
from .urban_features import probabilities

N = 96
WIDTH = 44


def photo(rgb):
    """Preserve fine 5×5 texture as well as the centre pixel used by the compact net."""
    import cv2

    result = []
    for image in rgb:
        mean = cv2.resize(image, (N, N), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        cells = gray.reshape(N, 5, N, 5)
        texture = np.stack([np.std(cells, axis=(1, 3)), np.ptp(cells, axis=(1, 3))], axis=0)
        result.append(np.concatenate((mean.transpose(2, 0, 1) / 127.5 - 1, 4 * texture)))
    return np.stack(result)


def scans(grid, pose, pred):
    """Raycast the current posterior only. Occluded and unknown cells are not filled."""
    col = pred.columns
    layer = np.full(grid.shape, -1.0e6, np.float64)
    layer.flat[col.cells] = col.mean
    summary = np.zeros((layer.size, 9), np.float32)
    summary[col.cells, :6] = col.probs
    summary[col.cells, 6] = np.maximum(col.mean - col.ground, 0) / 30
    summary[col.cells, 7] = col.count / 5
    summary[col.cells, 8] = col.sigma
    rows = []
    for cam in rig(pose, N, N):
        rays = cam.rays().reshape(-1, 3)
        d, k, wall = intersect(grid, cam.origin, rays, layer, 240.0)
        known = k >= 0
        info = summary[k.clip(0)]
        info[~known] = 0
        rows.append(np.column_stack((d / 100, known, wall & known, info)).T.reshape(12, N, N))
    return np.stack(rows)


def features(grid, pose, packet: Packet, pred: Prediction):
    """All 44 channels are available on board. Neither labels nor dense depth."""
    import cv2

    def neighbourhood(field, operator):
        kernel = np.ones((3, 3), np.uint8)
        return np.stack([operator(image, kernel) for image in field])

    bands = view_tensor(pose, packet)
    data = np.concatenate([bands[2:4, :, :16], bands[:2], bands[4:6, :, -16:]], axis=2)
    tex = photo(packet.rgb)  # 5
    surface = scans(grid, pose, pred)  # 12
    p, d = pred.probability, pred.depth
    x = np.empty((2, WIDTH, N, N), np.float32)
    x[:, 0] = d / 100
    x[:, 1:8] = p
    x[:, 8:17] = data
    x[:, 17:22] = tex
    x[:, 22:34] = surface
    width = 2 + 0.09 * d
    x[:, 34] = np.where(surface[:, 1] > 0, (surface[:, 0] * 100 - d) / width, 0)
    x[:, 35] = (data[:, 3] * 100 - d) / width
    x[:, 36] = (data[:, 4] * 100 - d) / width
    # Sparse anchors are in the same frame as the estimated optical Z.
    x[:, 37] = 0
    x[:, 37, 4::8, 4::8] = packet.anchors > 0
    a = (np.arange(N) % 8 - 4) / 4.0
    x[:, 38] = a[None, :]
    x[:, 39] = a[:, None]
    x[:, 40] = (neighbourhood(d, cv2.dilate) - d) / width
    x[:, 41] = (d - neighbourhood(d, cv2.erode)) / width
    obs = surface[:, 0] * 100
    x[:, 42] = (neighbourhood(obs, cv2.dilate) - obs) / width
    x[:, 43] = (obs - neighbourhood(obs, cv2.erode)) / width
    for i in set((0, 1)) - set(pred.enabled):
        x[i] = 0
    return np.ascontiguousarray(np.clip(x, -5.0, 5.0))


@dataclass(frozen=True)
class Refined:
    image: Prediction
    uncertainty: np.ndarray
    scan: np.ndarray


class Residual:
    def __init__(self, path: Path):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = o.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

    def infer(self, x):
        return self.sess.run(None, {"features": x})

    def __call__(self, grid, state, packet, pred):
        x = features(grid, state, packet, pred)
        logits, d, b = self.infer(x)
        p = probabilities(logits)
        d, b = d[:, 0], b[:, 0]
        for i in set((0, 1)) - set(pred.enabled):
            p[i] = 0
            p[i, -1] = 1
            d[i] = 0
        return Refined(Prediction(p, d, pred.columns, pred.enabled), b, x[:, 22] * 100)
