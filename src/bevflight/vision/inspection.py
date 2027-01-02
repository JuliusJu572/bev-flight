"""Oblique RGB verification for relative landmark commands.

Inputs are an RGB camera, a pose and previously *measured* columns. Project
each visible top plane back into the image. The verifier predicts six class
probabilities only. It cannot relax any height, visibility or exclusion bound.
"""

from __future__ import annotations

from dataclasses import replace
from math import cos, sin
from pathlib import Path

import numpy as np

from .camera import rig

SIDE = 48
CHANNELS = 24


def inspection_camera(state):
    return rig(replace(state, pitch=state.pitch - np.deg2rad(29.0)), 512, 336, 86)[0]


def features(grid, state, cam, rgb, x, y, z):
    """World-aligned 240 m patch, centred 65 m ahead. No absolute map keys."""
    import cv2

    x, y, z = map(np.asarray, (x, y, z))
    if not (x.shape == y.shape == z.shape and x.ndim == 1 and grid.cell == 5):
        raise ValueError("one range per five-metre cell required")
    px, py, pz = state.position
    u, v = cos(state.yaw), sin(state.yaw)
    ix, iy = grid.index(px + 65 * u, py + 65 * v)
    i, j = x - ix + SIDE // 2, y - iy + SIDE // 2
    take = (i >= 0) & (i < SIDE) & (j >= 0) & (j < SIDE) & np.isfinite(z)
    key = np.flatnonzero(take)
    i, j = i[key].astype(int), j[key].astype(int)
    X = grid.x0 + x[key] * 5.0
    Y = grid.y0 + y[key] * 5.0
    Z = z[key].astype(np.float32)
    idx = (j, i)
    weights = np.zeros((SIDE, SIDE, CHANNELS), np.float32)
    if not len(i):
        return weights.transpose(2, 0, 1), key, idx
    off = np.arange(-2.0, 3.0)
    a, b = np.meshgrid(off, off)
    xyz = (
        np.stack([X, Y, Z], axis=1)[:, None]
        + np.stack([a.ravel(), b.ravel(), np.zeros(a.size)], axis=1)[None]
    )
    uv, d = cam.project(xyz)
    upright = (
        (d > 0)
        & (uv[..., 0] >= 0)
        & (uv[..., 1] >= 0)
        & (uv[..., 0] < cam.width - 1)
        & (uv[..., 1] < cam.height - 1)
    )
    pix = cv2.remap(
        np.ascontiguousarray(rgb, dtype=np.float32),
        uv.astype(np.float32),
        None,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    valid = upright[..., None].astype(np.float32)
    area = valid.sum(1).clip(min=1.0)
    avg = (pix * valid).sum(1) / area
    std = np.sqrt((((pix - avg[:, None]) ** 2) * valid).sum(1) / area)
    chroma = avg / (avg.mean(1, keepdims=True) + 0.06)
    lum = pix.mean(2)
    contrast = np.max(np.where(upright, lum, 0), axis=1) - np.min(
        np.where(upright, lum, 1), axis=1
    )
    coverage = valid.mean(1)[:, 0]
    flat = np.zeros((SIDE, SIDE), np.float32)
    flat[idx] = Z
    present = np.zeros_like(flat)
    present[idx] = 1
    # Height relative to local observed minima, never the scene datum or DTM.
    low = np.where(present > 0, flat, 1e4)
    high = np.where(present > 0, flat, -1e4)
    nearby = cv2.erode(low, np.ones((3, 3), np.uint8))[idx]
    raised = cv2.dilate(high, np.ones((3, 3), np.uint8))[idx]
    floor = cv2.erode(low, np.ones((9, 9), np.uint8))[idx]
    density = cv2.boxFilter(present, -1, (5, 5), borderType=cv2.BORDER_CONSTANT)[idx]
    raw = np.column_stack(
        [
            avg * 3.0 - 1,
            std * 6.0,
            (chroma - 1.0) * 5.0,
            pix[:, 12] * 3.0 - 1,
            np.maximum(0.0, contrast) * 2.0,
            coverage,
            (Z - nearby) / 6.0,
            (raised - Z) / 6.0,
            (Z - floor) / 12.0,
            (pz - Z) / 60.0,
            ((X - px) * u + (Y - py) * v) / 100.0,
            ((Y - py) * u - (X - px) * v) / 100.0,
            density,
            np.ones(len(i)),
            np.log1p(np.maximum(0.0, raised - nearby)) * 0.5,
            (avg[:, 1] - avg[:, 0]) / (avg[:, 1] + avg[:, 0] + 0.05) * 4.0,
        ]
    )
    raw[coverage == 0, :13] = 0
    raw[coverage == 0, -1] = 0
    weights[idx] = np.clip(raw, -4, 4)
    return np.ascontiguousarray(weights.transpose(2, 0, 1)), key, idx


class Inspector:
    """An optional CPU ONNX pass. Keep model state separate from flight history."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def predict(self, grid, state, cam, rgb, x, y, z):
        from .urban_features import probabilities

        patch, key, (j, i) = features(grid, state, cam, rgb, x, y, z)
        (logits,) = self.model.run(None, {"features": patch[None]})
        p = probabilities(logits)[0, :, j, i]
        return key, p, patch[13, j, i]


class InspectionHistory:
    """Fuse oblique predictions over five poses, aligned by measured 5 m cell."""

    def __init__(self, model):
        from collections import deque

        self.model = model
        self.history = deque(maxlen=5)
        self.last = None
        self.in_view = None
        self.checked = 0
        self.supported = 0

    def mix(self, grid, state, time, cam, rgb, frame):
        from ..zurich import IDS

        j, i = np.nonzero(frame.visible)
        key, p, coverage = self.model.predict(
            grid, state, cam, rgb, i, j, frame.posterior.mean[j, i]
        )
        keep = coverage >= 0.5
        ix = key[keep]
        cells = j[ix] * grid.width + i[ix]
        self.in_view = np.zeros(grid.shape, bool)
        self.in_view.flat[cells] = True
        self.checked += 1
        self.supported += len(cells)
        if self.last is None or np.linalg.norm(np.subtract(state.position, self.last)) >= 2.0:
            self.history.append((time, cells, p[keep]))
            self.last = state.position
        while self.history and time - self.history[0][0] > 5.0:
            self.history.popleft()
        count = np.zeros(len(cells), np.float32)
        avg = np.zeros((len(cells), len(IDS)), np.float32)
        for _, old, q in self.history:
            _, here, there = np.intersect1d(cells, old, assume_unique=True, return_indices=True)
            count[here] += 1
            avg[here] += q[there]
        # No box or semantic prediction can supply a new height or new cell.
        semantic = frame.semantic.copy()
        flat = semantic.reshape(-1, semantic.shape[-1])
        gain = np.where(count > 0, 0.78, 0.0).astype(np.float32)[:, None]
        flat[cells] *= 1.0 - gain
        flat[cells[:, None], IDS] += gain * avg / np.maximum(1.0, count[:, None])
        return replace(frame, semantic=semantic)
