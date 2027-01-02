"""Revisit five-metre columns through the calibrated front and nadir cameras.

Each observation contributes at most one patch per cell. Patch confidence
depends on the estimated optical depth, so a roof cannot always lend its
colour to an occluded road. No world coordinate is an input to the learned
classifier. The geometry, safety controller and map boundaries are unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .fusion import CHANNELS, SIDE, features, patch_statistics
from .rig_pair import STRIDE, full_rig
from .urban_features import probabilities


@dataclass(frozen=True)
class Sample:
    cells: np.ndarray
    probs: np.ndarray
    returns: np.ndarray
    appearance: np.ndarray
    support: np.ndarray


def observe(grid, pose, packet, pred, *, native=False):
    """Choose the most credible overlapping projection, then measure a 5 by 5 patch."""
    import cv2

    e = pred.columns
    n = len(e.cells)
    ids = packet.y.astype(int) * grid.width + packet.x
    if grid.cell != 5 or not np.array_equal(ids, e.cells):
        raise ValueError("column and image clocks disagree")
    xyz = np.column_stack((grid.x0 + packet.x * grid.cell, grid.y0 + packet.y * grid.cell, e.mean))
    score = np.zeros((2, n), np.float32)
    post = np.zeros((2, n, 6), np.float32)
    cams = full_rig(pose)
    for c in pred.enabled:
        cam = cams[c]
        uv, d = cam.project(xyz)
        border = np.max(np.abs((uv - cam.centre) / cam.centre), axis=1)
        keep = np.flatnonzero((d > 0.5) & (border <= 1.0))
        if not len(keep):
            continue
        x, y = (uv[keep].T // STRIDE).astype(int)
        q = pred.probability[c, :, y, x]
        err = abs(pred.depth[c, y, x] - d[keep]) / (1.6 + 0.065 * d[keep])
        reliability = np.exp(-0.5 * np.minimum(err, 4.0) ** 2) * (1 - q[:, -1])
        score[c, keep] = (0.20 + 0.8 * (1.0 - border[keep])) * (0.07 + 0.93 * reliability)
        post[c, keep] = q[:, :6]
    best = score.argmax(0)
    total = score.sum(0)
    joint = (score[:, :, None] * post).sum(0) / total[:, None].clip(1e-5)
    support = score.max(0)
    avg_sem = np.where(support[:, None] > 0.04, joint, e.probs)
    # The input square is local, centred on an observed return. A single
    # colour sample on a roof boundary is deliberately insufficient.
    a, b = np.mgrid[-2:3, -2:3]
    shifts = np.column_stack((a.ravel(), b.ravel(), np.zeros(25)))
    tex = np.zeros((n, 21), np.float32)
    for c in pred.enabled:
        cam = cams[c]
        rows = np.flatnonzero((best == c) & (support > 0))
        if not len(rows):
            continue
        frame = packet.rgb[c]
        uv, d = cam.project(xyz[rows, None] + shifts[None])
        mask = (
            (d > 0.5)
            & (uv[..., 0] >= 0)
            & (uv[..., 1] >= 0)
            & (uv[..., 0] < cam.width - 1)
            & (uv[..., 1] < cam.height - 1)
        )
        samples = cv2.remap(
            frame,
            uv.astype(np.float32),
            None,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        avg, std, chromatic_std, span = patch_statistics(samples, mask, native=native)
        base = avg.mean(1, keepdims=True)
        chroma = (avg - base) / (0.06 + base)
        data = np.column_stack(
            (
                3 * avg - 1,
                std * 7,
                chroma * 5,
                samples[:, 12].astype(np.float32) * (3 / 255) - 1,
                chromatic_std * 8,
                np.maximum(0, span) * 2,
                (avg[:, 1] - avg[:, 0]) / (avg[:, 1] + avg[:, 0] + 0.05) * 5,
                3 * (base[:, 0] - frame.mean() / 255.0),
                mask.mean(1),
                np.log1p(d[:, 12].clip(0)) * 0.3,
                support[rows],
            )
        )
        tex[rows] = np.where(mask.any(1)[:, None], np.clip(data, -4, 4), 0)
    return Sample(
        e.cells, avg_sem.astype(np.float32), packet.returns, tex.astype(np.float16), support
    )


class Window:
    """One sparse sample per pose and cell. Older views leave at six seconds."""

    def __init__(self, frames=5, *, native=False):
        if frames not in (1, 5):
            raise ValueError("expected one or five frames")
        self.frames = deque(maxlen=frames)
        self.native = native

    @property
    def nbytes(self):
        return sum(a.nbytes for _, row in self.frames for a in vars(row).values())

    def sample(self, grid, pose, t, packet, prediction):
        if not np.isfinite(t) or (self.frames and t <= self.frames[-1][0]):
            raise ValueError("a shutter cannot vote twice")
        while self.frames and t - self.frames[0][0] > 6.0:
            self.frames.popleft()
        point = observe(grid, pose, packet, prediction, native=self.native)
        self.frames.append((t, point))
        return features(grid, pose, prediction.columns, self)


class ColumnModel:
    """Only a probability field for the recogniser. The collision field stays untouched."""

    def __init__(self, path: Path, frames=5, *, native=False):
        from .pixel_head import Residual

        self.sess = Residual(path).sess
        entries = self.sess.get_inputs()
        if len(entries) != 1 or entries[0].shape != [1, CHANNELS, SIDE, SIDE]:
            raise ValueError("unexpected column inputs")
        self.history = Window(frames, native=native)
        self.types = None

    def refine(self, grid, pose, t, packet, pred):
        values, (j, i) = self.history.sample(grid, pose, t, packet, pred)
        x = np.zeros((1, CHANNELS, SIDE, SIDE), np.float32)
        x[0, :, j, i] = values
        broad, names = self.sess.run(None, {"features": x})
        p = probabilities(broad)[0, :, j, i]
        kind = probabilities(names)[0, :, j, i] * p[:, 3:4]
        if not np.isfinite(p).all() or not np.isfinite(kind).all():
            raise ValueError("invalid predicted probabilities")
        self.types = np.zeros((*grid.shape, 3), np.float32)
        self.types.reshape(-1, 3)[pred.columns.cells] = kind
        return replace(pred, columns=replace(pred.columns, probs=p))
