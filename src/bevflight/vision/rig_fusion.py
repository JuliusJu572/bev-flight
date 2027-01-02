"""Ground the image observations using a separately learned local posterior.

Data flow matters. The original five-frame safety estimator is unchanged.
The world-aligned reader and the surface check below are internal to cue
recognition. They do not move the aircraft or clear unobserved obstacles.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..model import Land
from .paired_cues import THRESHOLD, PairedPilot
from .precision import Quality, RankedMatches
from .rig_columns import ColumnModel
from .rig_pair import CausalRig, Prediction, full_rig


def layer(grid, estimate):
    """Project the typed column posterior into an indexable support layer."""
    n = grid.width * grid.height
    table = np.zeros((n, 10), np.float32)
    table[estimate.cells, :6] = estimate.probs
    table[estimate.cells, 6] = estimate.mean
    table[estimate.cells, 7] = estimate.sigma
    table[estimate.cells, 8] = estimate.count
    import cv2

    masked = table.reshape(grid.shape + (10,))
    z = masked[..., 6]
    seen = masked[..., 8] > 0
    support = np.zeros_like(z)
    # A measured, locally continuous sheet can constrain a ground ray.
    # Do not infer such a sheet through a cliff or across an unknown column.
    padded = cv2.copyMakeBorder(np.where(seen, z, 1e6), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1e6)
    for i in range(3):
        for j in range(3):
            if i != 1 or j != 1:
                support += abs(padded[i : i + grid.height, j : j + grid.width] - z) <= 1.1
    masked[..., 9] = support * seen
    return table


def lookup(grid, table, xyz):
    x = np.floor((xyz[..., 0] - grid.x0) / grid.cell + 0.5).astype(int)
    y = np.floor((xyz[..., 1] - grid.y0) / grid.cell + 0.5).astype(int)
    valid = (x >= 0) & (x < grid.width) & (y >= 0) & (y < grid.height)
    cell = np.where(valid, y * grid.width + x, 0)
    return np.where(valid[..., None], table[cell], 0)


def adjust(grid, origin, rays, p, depth, uncertainty, scan, columns):
    """Soft semantic reconciliation and a conditional plane correction.

    d is optical Z and rays have optical-axis component one. Euclidean
    distance and optical depth must not be interchanged. Ground corrections
    are disabled on vertical structures and grazing rays. The result must
    still project onto a compatible, actually observed surface.
    """
    xyz = origin + rays * depth[..., None]
    fields = lookup(grid, columns, xyz)
    q = fields[..., :6]
    top, sigma, count, level = fields[..., 6:].transpose(2, 0, 1)
    slope = -rays[..., 2]
    known = (depth > 1) & (depth < 240) & (count >= 2) & (p[6] < 0.65)
    patch = q[..., 3] + q[..., 4]
    image_flat = p[3] + p[4]
    # Only correct where semantic and geometric evidence agree.
    ground = known & (level >= 3) & (patch >= 0.51) & (image_flat >= 0.16) & (slope > 0.22)
    horizon = np.maximum(slope, 0.20)
    residual = (xyz[..., 2] - top) / horizon
    # An intervening predicted surface should never attract the ray behind it.
    hidden = (scan > 0) & (scan < depth - 4.5 - 0.045 * depth)
    allowance = np.minimum(2.0 + 2.5 * uncertainty, 3.5 + 0.065 * depth)
    credible = ground & ~hidden & (abs(residual) < allowance)
    spread = (0.28 + sigma) / horizon
    variance = np.maximum(uncertainty, 0.5) ** 2
    gain = (
        np.minimum(0.82, variance / (variance + spread**2)) * np.minimum(1.0, level * 0.20) * patch
    )
    candidate = depth + np.where(credible, gain * residual, 0.0)
    other = lookup(grid, columns, origin + rays * candidate[..., None])
    compatible = (
        (other[..., 8] >= 2) & (abs(other[..., 6] - top) < 0.85) & (other[..., 3:5].sum(-1) > 0.4)
    )
    allowed = credible & compatible & (candidate > 1) & (candidate < 240)
    optical = np.where(allowed, candidate, depth).astype(np.float32)
    # The visual logit alone is weak for ground textures. Carry only a
    # fraction of the aligned posterior, and never fill sky/unknown pixels.
    gap = np.abs(xyz[..., 2] - top)
    front = known & ~hidden & (gap < 1.25 + 0.045 * depth)
    blend = np.where(front, (0.22 + 0.19 * np.minimum(1.0, level * 0.25)) * (1 - p[6]), 0)
    blend = np.where((q[..., 1] + q[..., 2]) > 0.62, 0.42 * blend, blend)
    output = p.copy()
    output[:6] = p[:6] * (1 - blend) + q.transpose(2, 0, 1) * (1 - p[6]) * blend
    if not (
        np.isfinite(output).all()
        and np.isfinite(optical).all()
        and np.allclose(output.sum(0), 1, atol=2e-5)
    ):
        raise ValueError("invalid calibrated rays")
    return output, optical, allowed


def reconcile(grid, pose, image, scale, scan):
    """Apply a fresh independent check for each camera. Keep all provenance."""
    table = layer(grid, image.columns)
    p, d = image.probability.copy(), image.depth.copy()
    y, x = np.mgrid[:96, :96] * 5 + 2
    pixels = np.stack((x, y), axis=-1)
    cams = full_rig(pose)
    changed = []
    for c in image.enabled:
        cam = cams[c]
        rays = cam.unproject(pixels, np.ones_like(x)) - cam.origin
        p[c], d[c], ok = adjust(grid, cam.origin, rays, p[c], d[c], scale[c], scan[c], table)
        changed.append(int(ok.sum()))
    return Prediction(p, d, image.columns, image.enabled), changed


class Coupled:
    def __init__(self, net, image_head, columns, frames, adaptive, *, native=False):
        if frames not in (1, 5):
            raise ValueError("one or five input frames required")
        self.frames = frames
        self.base = net
        self.image_head = image_head
        self.map = ColumnModel(columns, frames, native=native)
        self.adaptive = adaptive
        self.t = None
        self.distance_confidence = None
        self.modified = []

    def __call__(self, grid, state, packet, pred):
        if self.t is None or tuple(pred.enabled) != (0, 1):
            raise ValueError("expected timestamped, synchronized dual views")
        # Only the recognition map differs in this control. The optical
        # model gets the same original input, including in the one-frame arm.
        source = (
            pred if self.frames == 5 else CausalRig(self.base, grid).update(state, self.t, packet)
        )
        refined = self.map.refine(grid, state, self.t, packet, source)
        if not np.array_equal(refined.columns.cells, pred.columns.cells):
            raise ValueError("map visibility changed")
        result = self.image_head(grid, state, packet, pred)
        self.distance_confidence = getattr(self.image_head, "distance_confidence", None)
        image = replace(result.image, columns=replace(pred.columns, probs=refined.columns.probs))
        self.modified = []
        if self.adaptive:
            image, self.modified = reconcile(grid, state, image, result.uncertainty, result.scan)
        return replace(result, image=image)


class Stable(RankedMatches):
    """Prefer a corroborated surface. Retain the ordinary three-pose acceptance test."""

    def advance(self, tick):
        p = tick.base
        visible = tick.visual
        box = np.minimum(1.0, tick.matched / 0.07)
        agreement = np.sqrt(np.clip(p * visible, 0, 1))
        rank = tick.rank + 0.64 * agreement + 0.12 * np.minimum(1.0, tick.support / 0.58)
        valid = tick.eligible.copy()
        if self.cue == Land.WATER:
            # A blue shadow can be confident in just one direction.
            valid &= (p >= 0.19) & (
                (agreement >= 0.39)
                | ((p >= 0.62) & (visible >= 0.13))
                | ((agreement >= 0.25) & (tick.matched >= THRESHOLD))
            )
        if self.cue == Land.ROAD:
            valid &= (p >= 0.23) & ((agreement >= 0.38) | (box >= 0.6))
        return super().advance(replace(tick, rank=rank, eligible=valid))


class ColumnPilot(PairedPilot):
    """A rigid, no-chart pilot using the local joint head."""

    def __init__(
        self, *args, model, head, columns, frames=5, adaptive=False, native=False, **kwargs
    ):
        super().__init__(*args, model=model, head=head, **kwargs)
        if self.enabled != (0, 1) or head is None or (adaptive and frames != 5):
            raise ValueError("the semantic reader uses both cameras and needs an image head")
        self.coupled = Coupled(model, head, columns, frames, adaptive, native=native)
        self.head = Quality(self.coupled)
        self.matches = (Stable if adaptive else RankedMatches)(
            self.mode, self.order.cue, self.head
        )
        self.shutters = []
        self.keep_shutters = False

    def paired(self, state, t, packet, common):
        self.coupled.t = t
        super().paired(state, t, packet, common)
        reader = self.coupled.map
        self.buffer_bytes += reader.history.nbytes + reader.types.nbytes
        row = self.trace[-1]
        row.update(history=self.coupled.frames, plane_pixels=self.coupled.modified)
        if self.candidate is not None:
            k = self.candidate["cell"]
            self.candidate["source"] += "+columns" + str(self.coupled.frames)
            self.candidate["type_probabilities"] = reader.types.reshape(-1, 3)[k].tolist()
            self.candidate["adaptive"] = bool(self.coupled.adaptive)
        if self.keep_shutters:
            from ..rig_cli import thumbnail

            self.shutters.append(thumbnail(t, packet))
