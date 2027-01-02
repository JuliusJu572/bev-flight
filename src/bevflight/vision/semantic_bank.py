"""Register learned image posteriors on measured 5 m surfaces.

Only the latest five shutter pairs may contribute. The same world column
can move by many rows of the 80 x 80 tensor between observations. Historical
storage uses persistent cell IDs, never positions in that moving tensor.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .fusion import CHANNELS, SIDE
from .pixel_head import Residual
from .rig_columns import Window
from .rig_fusion import reconcile
from .rig_pair import full_rig
from .urban_features import probabilities

PATCH = np.asarray([[0, 0, 0], [1.6, 0, 0], [-1.6, 0, 0], [0, 1.6, 0], [0, -1.6, 0]], np.float64)
EXTRA = 32
FIELDS = CHANNELS + EXTRA


@dataclass(frozen=True)
class Exposure:
    time: float
    ids: np.ndarray
    height: np.ndarray
    score: np.ndarray
    strength: np.ndarray


def centers(grid, pose, pixel):
    """Decode the same forward-shifted crop as fusion.indices."""
    if grid.cell != 5:
        raise ValueError("expected 5 m cells")
    x, y, _ = pose.position
    cx, cy = grid.index(x + 50 * np.cos(pose.yaw), y + 50 * np.sin(pose.yaw))
    raw = np.asarray(pixel)
    if raw.ndim != 1 or raw.dtype.kind not in "ui" or not np.all((raw >= 0) & (raw < SIDE * SIDE)):
        raise ValueError("invalid local pixel")
    v, u = np.divmod(raw.astype(np.int64), SIDE)
    x = u + cx - SIDE // 2
    y = v + cy - SIDE // 2
    if ((x < 0) | (x >= grid.width) | (y < 0) | (y >= grid.height)).any():
        raise ValueError("measured cell outside map")
    return y * grid.width + x


def sample(pose, xyz, probability, depth, scale, confidence, subtypes, wet):
    """Read both camera posteriors, not reference labels or dense ranges.

    Query the centre and four interior points. Compare their projected
    optical depth to the neural prediction and suppress background colour
    at occluding edges. Each pose contributes at most one unit of evidence.
    """
    if (
        probability.shape != (2, 7, 96, 96)
        or subtypes.shape != (2, 4, 96, 96)
        or any(a.shape != (2, 96, 96) for a in (depth, scale, confidence, wet))
    ):
        raise ValueError("missing synchronized optical predictions")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("invalid measured surfaces")
    n = len(xyz)
    accum = np.zeros((n, 10), np.float32)
    reliability = np.zeros(n, np.float32)
    points = xyz[:, None] + PATCH[None]
    for c, cam in enumerate(full_rig(pose)):
        uv, d = cam.project(points)
        ok = (d > 1) & (d < 240) & ((uv >= 0) & (uv < 480)).all(-1)
        iy, ip = np.nonzero(ok)
        if not len(iy):
            continue
        u, v = (uv[iy, ip].T // 5).astype(np.intp)
        hits = d[iy, ip]
        pred = depth[c, v, u]
        spread = np.maximum(0.5, np.minimum(scale[c, v, u], 0.06 * hits + 1))
        residual = (hits - pred) / np.hypot(1.15 + 0.013 * hits, spread)
        agreement = np.exp(-0.5 * np.minimum(abs(residual), 6.0) ** 2)
        border = np.max(np.abs((uv[iy, ip] - cam.centre) / cam.centre), axis=1)
        q = confidence[c, v, u]
        p = probability[c, :, v, u]
        s = subtypes[c, 1:, v, u]
        weights = agreement * (0.30 + 0.70 * q) * (1 - p[:, 6]) * (1 - 0.45 * border)
        weights *= ((pred > 1) & (pred < 240)) * np.where(ip == 0, 2.0, 1.0) / 6.0
        signal = np.column_stack((p[:, :6], s, wet[c, v, u]))
        # Sparse scatter grouped by point number avoids atomics and duplicate
        # updates when two columns project to the same distant image pixel.
        tmp = np.zeros((n, len(PATCH), 11), np.float32)
        tmp[iy, ip, :10] = signal * weights[:, None]
        tmp[iy, ip, 10] = weights
        totals = tmp.sum(1)
        accum += totals[:, :10]
        reliability += totals[:, 10]
    score = accum / reliability.clip(1e-5)[:, None]
    quality = np.minimum(1.0, reliability)
    if (
        not np.isfinite(score).all()
        or not np.isfinite(quality).all()
        or quality.min(initial=0) < 0
    ):
        raise ValueError("invalid projected evidence")
    return score, quality


class Bank:
    """Bound past evidence by pose count, time and vertical consistency."""

    def __init__(self, frames=5):
        if frames not in (1, 5):
            raise ValueError("expected one or five input pairs")
        self.history = deque(maxlen=frames)

    @property
    def nbytes(self):
        return sum(
            a.nbytes
            for row in self.history
            for a in (row.ids, row.height, row.score, row.strength)
        )

    def push(self, t, ids, height, score, strength):
        ids = np.asarray(ids, np.int64)
        height = np.asarray(height, np.float32)
        if not np.isfinite(t) or (self.history and t <= self.history[-1].time):
            raise ValueError("expected one exposure per pose time")
        if (
            ids.ndim != 1
            or (ids < 0).any()
            or len(np.unique(ids)) != len(ids)
            or len(ids) == 0
            or height.shape != ids.shape
            or score.shape != (len(ids), 10)
            or strength.shape != ids.shape
            or not np.isfinite(height).all()
            or not np.isfinite(score).all()
            or not np.isfinite(strength).all()
            or np.any((strength < 0) | (strength > 1))
        ):
            raise ValueError("invalid exposure")
        while self.history and t - self.history[0].time > 6:
            self.history.popleft()
        # A single pose may contain both cameras, never two time votes.
        current = Exposure(float(t), ids.copy(), height.copy(), score.copy(), strength.copy())
        self.history.append(current)
        mean = np.zeros_like(score)
        peak = np.zeros_like(score)
        total = np.zeros_like(strength)
        for row in self.history:
            if row is current:
                dst = src = slice(None)
                w = strength
            else:
                _, dst, src = np.intersect1d(ids, row.ids, assume_unique=True, return_indices=True)
                if not len(dst):
                    continue
                dz = np.abs(height[dst] - row.height[src])
                w = row.strength[src] * np.where(dz <= 3, np.exp(-0.5 * (dz / 1.3) ** 2), 0.0)
            mean[dst] += row.score[src] * w[:, None]
            peak[dst] = np.maximum(peak[dst], row.score[src] * np.sqrt(w[:, None]))
            total[dst] += w
        mean /= total.clip(1e-5)[:, None]
        # Do not give an almost invisible point a full-strength contribution.
        out = np.column_stack(
            (
                score * np.sqrt(strength[:, None]),
                mean * np.minimum(1, total[:, None] * 3),
                peak,
                strength,
                total / 5,
            )
        )
        if out.shape != (len(ids), EXTRA):
            raise ValueError("wrong registered input")
        return out.astype(np.float32, copy=False)

    def update(self, grid, pose, time, pixel, data, signals):
        ids = centers(grid, pose, pixel)
        # This channel is (pose.z - estimated column top) / 60. Use the
        # quantized feature for both logged training and live inference.
        if data.shape != (len(ids), CHANNELS) or np.any(abs(data[:, 61]) >= 4):
            raise ValueError("missing or clipped height channel")
        height = pose.position[2] - 60.0 * data[:, 61].astype(np.float16).astype(np.float32)
        y, x = np.divmod(ids, grid.width)
        xyz = np.column_stack((x * grid.cell + grid.x0, y * grid.cell + grid.y0, height))
        score, strength = sample(pose, xyz, *signals)
        return self.push(time, ids, height, score, strength)


class RegisteredWindow(Window):
    def __init__(self, native=False):
        super().__init__(5, native=native)
        self.optical = Bank()

    @property
    def nbytes(self):
        return super().nbytes + self.optical.nbytes


class AlignedColumns:
    def __init__(self, path, native=False):
        self.sess = Residual(path).sess
        spec = self.sess.get_inputs()
        if (
            len(spec) != 1
            or spec[0].name != "features"
            or spec[0].shape != [1, FIELDS, SIDE, SIDE]
        ):
            raise ValueError("unexpected semantic column model")
        self.history = RegisteredWindow(native)
        self.types = None

    def refine(self, grid, pose, t, packet, pred, signals):
        local, (v, u) = self.history.sample(grid, pose, t, packet, pred)
        extra = self.history.optical.update(grid, pose, t, v * SIDE + u, local, signals)
        x = np.zeros((1, FIELDS, SIDE, SIDE), np.float32)
        x[0, :, v, u] = np.column_stack((local, extra)).astype(np.float16).astype(np.float32)
        broad, names = self.sess.run(None, {"features": x})
        if broad.shape != (1, 6, SIDE, SIDE) or names.shape != (1, 3, SIDE, SIDE):
            raise ValueError("invalid output grid")
        p = probabilities(broad)[0, :, v, u]
        kind = probabilities(names)[0, :, v, u] * p[:, 3:4]
        if not np.isfinite(kind).all() or not np.isfinite(p).all():
            raise ValueError("invalid column posterior")
        self.types = np.zeros((*grid.shape, 3), np.float32)
        self.types.reshape(-1, 3)[pred.columns.cells] = kind
        return replace(pred.columns, probs=p)


class Sequential:
    """Predict image semantics and depth before registering them in BEV."""

    def __init__(self, head, path, *, native=False):
        self.t = None
        self.frames = 5
        self.adaptive = True
        self.map = AlignedColumns(path, native)
        self.image_head = head
        self.modified = []
        self.distance_confidence = None

    def __call__(self, grid, state, packet, pred):
        if self.t is None or tuple(pred.enabled) != (0, 1):
            raise ValueError("expected a timed pair")
        out = self.image_head(grid, state, packet, pred)
        self.distance_confidence = self.image_head.distance_confidence
        signals = (
            out.image.probability,
            out.image.depth,
            out.uncertainty,
            self.distance_confidence,
            self.image_head.subtypes,
            self.image_head.wet,
        )
        columns = self.map.refine(grid, state, self.t, packet, pred, signals)
        image = replace(out.image, columns=columns)
        image, self.modified = reconcile(grid, state, image, out.uncertainty, out.scan)
        return replace(out, image=image)


def enable(pilot, path, *, native=False):
    """Use learned image posteriors in the private recognition map."""
    if pilot.checked or pilot.coupled.frames != 5 or not pilot.coupled.adaptive:
        raise ValueError("enable the registered model before first exposure")
    pilot.coupled = Sequential(pilot.coupled.image_head, path, native=native)
    pilot.head.head = pilot.coupled
