"""A second, camera-driven estimate for the local cue map.

Keep a five-exposure statistic of the *refined* image head. The earlier
controller already uses five observations, but its column model receives
the small safety head, not these higher-resolution semantic predictions.
No reassignment of an observed ray to a different grid cell is permitted.
The optional prior is an earlier autonomous camera patrol. It cannot make
a cell visible, contribute an extra pose or relax a collision constraint.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..model import Land
from ..zurich import INDEX
from .paired_cues import THRESHOLD
from .precision import Quality, RankedMatches
from .rig_fusion import ColumnPilot
from .rig_pair import full_rig


@dataclass(frozen=True)
class Sample:
    time: float
    position: tuple
    cells: np.ndarray
    prob: np.ndarray
    weight: np.ndarray

    @property
    def nbytes(self):
        return self.cells.nbytes + self.prob.nbytes + self.weight.nbytes


def reduce_view(key, n, weights, probability):
    """Replicating a pixel can increase coverage but cannot create a second view."""
    mass = np.bincount(key, weights, minlength=n)
    value = np.column_stack([np.bincount(key, weights * p, minlength=n) for p in probability.T])
    # Saturate the information from large, nearby surfaces. Use all
    # probabilities, including rays that vote against the requested class.
    prob = value / np.maximum(1e-8, mass[:, None])
    confidence = 1 - np.exp(-mass / 1.8)
    return prob * confidence[:, None], confidence


def current(grid, state, result, attested, t, anchors):
    """Collect both camera distributions only on the measured world cells."""
    est = result.image.columns
    cells = est.cells.astype(np.int32)
    n = cells.size
    slot = np.full(grid.shape, -1, np.int32)
    slot.flat[cells] = np.arange(n)
    prob = np.zeros((n, 6), np.float64)
    mass = np.zeros(n, np.float64)
    for c, cam in enumerate(full_rig(state)):
        depth = result.image.depth[c]
        p = result.image.probability[c]
        j, i = np.nonzero((depth > 1) & (depth < 240) & (p[-1] < 0.45))
        if not len(j) or not n:
            continue
        z = depth[j, i]
        xyz = cam.unproject(np.column_stack([i, j]) * 5 + 2, z)
        u = np.floor((xyz[:, 0] - grid.x0) / grid.cell + 0.5).astype(int)
        v = np.floor((xyz[:, 1] - grid.y0) / grid.cell + 0.5).astype(int)
        valid = (u >= 0) & (v >= 0) & (u < grid.width) & (v < grid.height)
        k = slot[v[valid], u[valid]]
        chosen = np.flatnonzero(valid)[k >= 0]
        k = k[k >= 0]
        if not len(k):
            continue
        r, x = j[chosen], i[chosen]
        d = z[chosen]
        delta = xyz[chosen, 2] - est.mean[k]
        # Façades can lie below the roof. Penalize only rays implausibly
        # *above* the measured top and rays passing through a nearer surface.
        near = result.scan[c, r, x]
        occ = np.where(near > 0, np.maximum(d - near, 0), 0)
        reliability = np.clip(attested[c, r, x], 0, 1)
        w = (1.0 - p[-1, r, x]) * (0.15 + 0.85 * reliability)
        w *= np.exp(-0.5 * (np.maximum(delta, 0) / (1.0 + 0.035 * d)) ** 2)
        w *= np.exp(-0.5 * (occ / (3.0 + 0.07 * d)) ** 2)
        # Elevate a sparse measurement only at its original beam.
        anchor = (x % 8 == 4) & (r % 8 == 4) & (anchors[c, r // 8, x // 8] > 0)
        w *= 1.0 + 0.35 * anchor
        classes = p[:6, r, x].T
        classes /= np.maximum(1e-8, classes.sum(axis=1, keepdims=True))
        vote, confidence = reduce_view(k, n, w, classes)
        prob += vote
        mass += confidence
    use = mass > 0.05
    values = (prob[use] / mass[use, None]).astype(np.float32)
    return Sample(
        t, state.position[:2], cells[use], values, mass[use].clip(0, 1).astype(np.float32)
    )


class CameraHistory:
    """Average per-pose probabilities over overlapping, independent exposures."""

    def __init__(self):
        self.window = []
        self.last = -np.inf

    @property
    def nbytes(self):
        return sum(f.nbytes for f in self.window)

    def update(self, grid, estimate, sample, prior=None):
        if sample.time <= self.last:
            raise ValueError("non-increasing exposure time")
        self.last = sample.time
        self.window = [q for q in self.window if sample.time - q.time <= 5.0]
        if all(np.linalg.norm(np.subtract(q.position, sample.position)) >= 3 for q in self.window):
            self.window.append(sample)
            self.window = self.window[-5:]
        n = grid.width * grid.height
        mass = np.zeros(n, np.float32)
        count = np.zeros(n, np.uint8)
        scores = np.zeros((n, 6), np.float32)
        for q in self.window:
            alpha = q.weight * 0.90 ** (sample.time - q.time)
            scores[q.cells] += alpha[:, None] * q.prob
            mass[q.cells] += alpha
            count[q.cells] += 1
        # Do not multiply highly correlated classifiers into false certainty.
        # A fifth coincident camera frame cannot add five votes on its own.
        k = estimate.cells
        alpha = np.minimum(0.72, mass[k] / (1.55 + mass[k]))
        avg = scores[k] / np.maximum(1e-8, mass[k, None])
        original = estimate.probs
        updated = original + alpha[:, None] * (avg - original)
        if prior is not None:
            if prior.shape != (*grid.shape, 6):
                raise ValueError("patrol and camera grids must match")
            before = prior.reshape(-1, 6)[k]
            known = before.sum(1) > 0
            # The prior helps on weak visual textures. It never populates
            # previously unseen cells or turns a prediction into a ray.
            weight = np.where(known & (count[k] >= 2), 0.56, 0)
            updated += weight[:, None] * (before - updated)
        if not np.isfinite(updated).all() or np.any(updated < -1e-6):
            raise ValueError("invalid reprojected class mass")
        updated = np.maximum(updated, 0)
        updated /= updated.sum(-1, keepdims=True).clip(1e-8)
        return (
            replace(estimate, probs=updated),
            mass.reshape(grid.shape),
            count.reshape(grid.shape),
        )


class Register:
    def __init__(self, parent, prior):
        self.parent = parent
        self.history = CameraHistory()
        self.prior = prior
        self.count = self.mass = self.distance_confidence = None

    def __call__(self, grid, state, packet, pred):
        result = self.parent(grid, state, packet, pred)
        self.distance_confidence = self.parent.distance_confidence
        if self.distance_confidence is None:
            raise ValueError("use a square camera model with distance confidence")
        sample = current(
            grid, state, result, self.distance_confidence, self.parent.t, packet.anchors
        )
        cols, self.mass, self.count = self.history.update(
            grid, result.image.columns, sample, self.prior
        )
        return replace(result, image=replace(result.image, columns=cols))


class Corroborated(RankedMatches):
    """Prefer supported surfaces over an early high-confidence pixel at a boundary."""

    def advance(self, tick):
        shared = self.reader.head
        visual = tick.visual
        joint = np.sqrt(np.maximum(tick.base * visual, 0))
        rating = tick.rank + 0.55 * joint + 0.19 * np.minimum(1, shared.mass / 2.5)
        eligible = tick.eligible & (shared.count > 0)
        if self.cue in (Land.WATER, Land.ROAD):
            # Road shoulders and blue shadows often fire on a single patch.
            # A weak detector box only helps if both semantic heads agree.
            minimum = 0.26 if self.cue == Land.WATER else 0.34
            visual_support = (joint >= minimum) | ((joint >= 0.22) & (tick.matched >= THRESHOLD))
            eligible &= (tick.base >= 0.15) & visual_support
        if shared.prior is not None:
            before = shared.prior[..., INDEX[self.cue]]
            available = shared.prior.sum(2) > 0
            rating += 0.50 * before
            consistent = (before >= 0.20) | (joint >= 0.75) | ~available
            eligible &= consistent
        return super().advance(replace(tick, eligible=eligible, rank=rating))


class RegisteredPilot(ColumnPilot):
    """Full live recognition path. Optional survey is a six-class *prediction* only."""

    def __init__(self, *args, prior=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.coupled.frames != 5 or not self.coupled.adaptive:
            raise ValueError("expected a five-exposure, adaptive cue head")
        if prior is not None:
            if (
                prior.shape != (*self.grid.shape, 6)
                or np.any(prior < 0)
                or not np.isfinite(prior).all()
                or not np.all((prior.sum(2) == 0) | np.isclose(prior.sum(2), 1.0, atol=1e-5))
            ):
                raise ValueError("invalid predicted patrol probabilities")
            prior = prior.astype(np.float32, copy=True)
            prior.setflags(write=False)
        self.register = Register(self.coupled, prior)
        self.head = Quality(self.register)
        self.matches = Corroborated(self.mode, self.order.cue, self.head)

    def paired(self, state, t, packet, common):
        super().paired(state, t, packet, common)
        self.buffer_bytes += self.register.history.nbytes
        self.buffer_bytes += self.register.count.nbytes + self.register.mass.nbytes
        prior = self.register.prior
        if prior is not None:
            self.buffer_bytes += prior.nbytes
        self.trace[-1]["prior"] = prior is not None
        if self.candidate is not None:
            k = self.candidate["cell"]
            self.candidate.update(
                image_poses=int(self.register.count.flat[k]),
                image_mass=float(self.register.mass.flat[k]),
                patrol_probability=None
                if prior is None
                else float(prior.reshape(-1, 6)[k, INDEX[self.order.cue]]),
            )
            self.candidate["source"] += "+registered" if prior is None else "+registered+patrol"
