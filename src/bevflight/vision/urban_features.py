"""Metric sensor inputs for both inference and training, independent of supervision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import rig

SIDE = 96
N_CLASS = 6
STRIDE = 8
RANGE_ERROR = 0.75


def probabilities(logits):
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def anchors(depth):
    """Retain just one sample per 8×8 block (including no-hit samples)."""
    return depth[:, STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE].copy()


def inputs(rgb, sparse, state, cameras=None):
    """The full training depth raster cannot enter inference through this interface."""
    cameras = cameras or rig(state)
    if rgb.shape != (len(cameras), 64, 96, 3) or sparse.shape != (len(cameras), 8, 12):
        raise ValueError("expected one 96×64 image and 12×8 range scan per camera")

    # Bilinear interpolate valid anchors. Missing rays do not have a range of zero.
    def interp(a):
        for axis, n in [(1, 64), (2, 96)]:
            q = ((np.arange(n) - STRIDE / 2) / STRIDE).clip(0, a.shape[axis] - 1)
            i = q.astype(int)
            f = (q - i).reshape((1, n, 1) if axis == 1 else (1, 1, n))
            a = (1 - f) * a.take(i, axis) + f * a.take(np.ceil(q).astype(int), axis)
        return a

    valid = interp((sparse > 0).astype(np.float32))
    base = interp(sparse) / np.maximum(valid, 1e-5)
    near = np.repeat(np.repeat(sparse, STRIDE, axis=1), STRIDE, axis=2)
    rays = np.stack([c.rays() for c in cameras])
    return np.concatenate(
        (
            rgb.transpose(0, 3, 1, 2) / 127.5 - 1,
            base[:, None] / 100,
            near[:, None] / 100,
            valid[:, None],
            rays.transpose(0, 3, 1, 2),
        ),
        axis=1,
    ).astype(np.float32)


@dataclass
class Patch:
    tensor: np.ndarray
    indices: tuple
    support: np.ndarray


def patch(grid, state, x, y, heights, view_prob, depth, rgb=None, cameras=None):
    """Gather two image predictions at projected range returns on an ENU lattice."""
    ix, iy = grid.index(*state.position[:2])
    u, v = x.astype(int) - ix + SIDE // 2, y.astype(int) - iy + SIDE // 2
    if not ((u >= 0) & (u < SIDE) & (v >= 0) & (v < SIDE)).all():
        raise ValueError("footprint larger than the fixed Zurich patch")
    pos = np.column_stack((grid.x0 + x * grid.cell, grid.y0 + y * grid.cell, heights))
    vec = np.zeros((len(x), N_CLASS), np.float32)
    support = np.zeros(len(x), np.float32)
    zsum = support.copy()
    colour = np.zeros((len(x), 3), np.float32)
    for c, camera in enumerate(cameras or rig(state)):
        uv, d = camera.project(pos)
        a, b = np.rint(uv).astype(int).T
        ok = (d > 0.25) & (a >= 0) & (a < camera.width) & (b >= 0) & (b < camera.height)
        ids = np.flatnonzero(ok)
        p = view_prob[c].transpose(1, 2, 0)[b[ids], a[ids]]
        est = depth[c, 0, b[ids], a[ids]]
        # Fade out likely occlusions and sky. Do not project a background
        # semantic prediction through a foreground facade.
        w = (1 - p[:, -1]) * np.exp(-np.abs(d[ids] - est) / (2 + 0.09 * d[ids]))
        xyz = camera.unproject(uv[ids], est)
        if rgb is not None:
            colour[ids] += w[:, None] * rgb[c, b[ids], a[ids]]
        support[ids] += w
        zsum[ids] += w * xyz[:, 2]
        vec[ids] += p[:, :-1] * w[:, None]
    vec /= np.maximum(1e-5, vec.sum(1, keepdims=True))
    z = np.where(support > 0.01, zsum / np.maximum(support, 0.01), heights)
    data = np.zeros((14 if rgb is None else 22, SIDE, SIDE), dtype=np.float32)
    data[0, v, u] = 1
    data[1, v, u] = heights / 100
    # Local lower envelope from observed returns only. Each visible cell
    # participates in its own window, so its floor estimate is finite.
    layer = np.full((SIDE, SIDE), np.inf, np.float32)
    layer[v, u] = heights
    for axis in [0, 1]:
        a = np.pad(layer, 6, constant_values=np.inf)
        layer = np.minimum.reduce(
            [
                a[6 + i : 6 + i + SIDE, 6 : 6 + SIDE]
                if axis == 0
                else a[6 : 6 + SIDE, 6 + i : 6 + i + SIDE]
                for i in range(-6, 7)
            ]
        )
    floor = layer[v, u]
    data[2, v, u] = floor / 100
    data[3, v, u] = (heights - floor) / 25
    data[4, v, u] = support
    data[5, v, u] = z / 100
    data[6, v, u] = np.clip((z - heights) / 10, -2, 2)
    data[7, v, u] = (heights - state.position[2]) / 100
    data[8:14, v, u] = vec.T
    if rgb is not None:
        colour /= np.maximum(0.01, support[:, None])
        red, green, blue = colour.T
        data[14:17, v, u] = colour.T
        data[17, v, u] = 2 * green - red - blue
        # Shape cues use only radar-visible neighbours. Zero-padding an
        # occlusion would otherwise create artificial walls at every frontier.
        neighbourhood = np.full((SIDE + 2, SIDE + 2), np.nan, np.float32)
        neighbourhood[v + 1, u + 1] = heights
        local = np.stack([neighbourhood[v + i, u + j] for i in range(3) for j in range(3)])
        data[18, v, u] = (heights - np.nanmean(local, axis=0)) / 10
        data[19, v, u] = np.nanstd(local, axis=0) / 10
        data[20, v, u] = (heights - np.nanmin(local, axis=0)) / 10
        data[21, v, u] = (np.nanmax(local, axis=0) - heights) / 10
    return Patch(data, (v, u), support)
