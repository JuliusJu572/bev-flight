"""Wide-angle verification for corridors without an aerial prior.

Three stabilised RGB cameras face bearings 120 degrees apart. The gimbal
is a virtual sensor. The local range mask, collision model and camera
extrinsics are independent of the semantic score.
"""

from __future__ import annotations

from dataclasses import replace
from math import cos, sin

import numpy as np

from .camera import render, rig
from .fusion import patch_statistics
from .inspection import CHANNELS

SIDE = 76
WIDTH, HEIGHT = 384, 256
FOV, TILT = 128.0, 40.0


def cameras(state):
    return tuple(
        rig(
            replace(
                state, yaw=state.yaw + turn * np.pi * 2 / 3, pitch=np.deg2rad(12 - TILT), roll=0.0
            ),
            WIDTH,
            HEIGHT,
            FOV,
        )[0]
        for turn in range(3)
    )


def photographs(scene, state, rng=None, *, train=False):
    views = []
    for camera in cameras(state):
        rgb = render(scene, camera).rgb
        if rng is not None:
            gain = rng.uniform(0.68, 1.35) if train else rng.uniform(0.75, 1.25)
            sigma = rng.uniform(2.0, 10.0) if train else 6.0
            rgb = np.clip(rgb * gain + rng.normal(0, sigma / 255, rgb.shape), 0.0, 1.0)
        views.append(np.rint(rgb * 255).astype(np.uint8))
    return np.stack(views)


def _colour(state, views, xyz, *, native):
    """Choose the least oblique usable image plane before sampling a 5×5 grid."""
    import cv2

    cams = cameras(state)
    scores = []
    for camera in cams:
        uv, d = camera.project(xyz)
        border = np.max(np.abs((uv - camera.centre) / camera.centre), axis=1)
        scores.append(np.where((border <= 1.03) & (d > 0.5), 1.1 - border, 0))
    best = np.argmax(scores, axis=0)
    valid = np.max(scores, axis=0) > 0
    off = np.arange(-2, 3)
    a, b = np.meshgrid(off, off)
    shifts = np.column_stack((a.ravel(), b.ravel(), np.zeros(25)))
    pix = np.zeros((len(xyz), 25, 3), np.uint8)
    mask = np.zeros((len(xyz), 25), bool)
    for c, cam in enumerate(cams):
        ix = np.flatnonzero(valid & (best == c))
        if not ix.size:
            continue
        uv, z = cam.project(xyz[ix, None] + shifts[None])
        mask[ix] = (
            (z > 0.5)
            & (uv[..., 0] >= 0)
            & (uv[..., 1] >= 0)
            & (uv[..., 0] < WIDTH - 1)
            & (uv[..., 1] < HEIGHT - 1)
        )
        pix[ix] = cv2.remap(
            views[c],
            uv.astype(np.float32),
            None,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    avg, std, _, span = patch_statistics(pix, mask, native=native)
    coverage = mask.mean(1)

    avg = np.where(coverage[:, None] > 0, avg, 0.0)
    chroma = avg / (avg.mean(1, keepdims=True) + 0.06)
    return np.column_stack(
        (
            avg * 3 - 1,
            std * 6,
            (chroma - 1) * 5,
            pix[:, 12].astype(np.float32) * 3 / 255 - 1,
            np.maximum(0, span) * 2,
            coverage,
            (avg[:, 1] - avg[:, 0]) / (avg[:, 1] + avg[:, 0] + 0.05) * 4,
        )
    )


def features(grid, state, views, x, y, z, *, native=False):
    """Same 24 descriptors as the forward inspector, now covering the whole scan.

    Only the local measurement and RGB are accepted. A translated world origin
    gives the same features. The 76-square patch is centred 50 m ahead.
    """
    import cv2

    x, y, z = map(np.asarray, (x, y, z))
    if views.shape != (3, HEIGHT, WIDTH, 3) or views.dtype != np.uint8:
        raise ValueError("need three wide RGB views")
    if grid.cell != 5 or not (x.shape == y.shape == z.shape and x.ndim == 1):
        raise ValueError("one return per five-metre cell required")
    if not (
        np.isfinite(z).all()
        and x.dtype.kind in "iu"
        and y.dtype.kind in "iu"
        and (x >= 0).all()
        and (y >= 0).all()
        and (x < grid.width).all()
        and (y < grid.height).all()
    ):
        raise ValueError("invalid measured cell")
    flat = y.astype(np.int64) * grid.width + x
    if (flat[1:] <= flat[:-1]).any() and len(np.unique(flat)) != len(flat):
        raise ValueError("duplicate measurement")
    u, v = cos(state.yaw), sin(state.yaw)
    px, py, pz = state.position
    cx, cy = grid.index(px + 50 * u, py + 50 * v)
    i = x.astype(int) - cx + SIDE // 2
    j = y.astype(int) - cy + SIDE // 2
    # One furthest corner is 180.28 m from the centre, before rounding.
    keep = np.flatnonzero((i >= 0) & (j >= 0) & (i < SIDE) & (j < SIDE))
    idx = (j[keep], i[keep])
    patch = np.zeros((SIDE, SIDE, CHANNELS), np.float32)
    if not len(keep):
        return patch.transpose(2, 0, 1), keep, idx
    X, Y, Z = grid.x0 + 5.0 * x[keep], grid.y0 + 5.0 * y[keep], z[keep].astype(np.float64)
    colour = _colour(state, views, np.column_stack((X, Y, Z)), native=native)
    # Centre in float64 before reducing precision. Quantising world Z first
    # can move a projected sample across an interpolation bin at a new datum.
    Z = (Z - pz).astype(np.float32)
    present = np.zeros((SIDE, SIDE), np.float32)
    present[idx] = 1
    low = np.full_like(present, 1e4)
    high = np.full_like(present, -1e4)
    low[idx] = high[idx] = Z
    kernel = np.ones((3, 3), np.uint8)
    nearby = cv2.erode(low, kernel)[idx]
    raised = cv2.dilate(high, kernel)[idx]
    floor = cv2.erode(low, np.ones((9, 9), np.uint8))[idx]
    density = cv2.boxFilter(present, -1, (5, 5), borderType=cv2.BORDER_CONSTANT)[idx]
    raw = np.column_stack(
        (
            colour[:, :14],
            (Z - nearby) / 6,
            (raised - Z) / 6,
            (Z - floor) / 12,
            -Z / 60,
            ((X - px) * u + (Y - py) * v) / 100,
            ((Y - py) * u - (X - px) * v) / 100,
            density,
            np.ones(len(X)),
            np.log1p(np.maximum(0, raised - nearby)) * 0.5,
            colour[:, -1],
        )
    )
    raw[colour[:, 13] == 0, :13] = 0
    raw[colour[:, 13] == 0, -1] = 0
    patch[idx] = np.clip(raw, -4, 4)
    return np.ascontiguousarray(patch.transpose(2, 0, 1)), keep, idx


class WideInspector:
    """ONNX class probabilities, compatible with the five-view temporal voter."""

    def __init__(self, path, *, native=False):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.native = native
        if self.model.get_inputs()[0].shape != [1, CHANNELS, SIDE, SIDE]:
            raise ValueError("not a wide camera model")

    @staticmethod
    def capture(scene, state, rng):
        return cameras(state), photographs(scene, state, rng)

    def predict(self, grid, state, cam, rgb, x, y, z):
        from .urban_features import probabilities

        patch, key, (j, i) = features(grid, state, rgb, x, y, z, native=self.native)
        (logits,) = self.model.run(None, {"features": patch[None]})
        p = probabilities(logits)[0, :, j, i]
        return key, p, patch[13, j, i]
