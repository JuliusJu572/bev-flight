"""Supplemental paired camera verification against a *predicted* earlier survey.

This is a map-assisted ablation. The detector still sees only the cameras.
Instead of picking an argmax on a map, lift each current camera pixel with its
original depth. Consult the local prior only on measured columns reached by
these rays. A prior cannot create visual evidence from a zero camera score,
move a pixel to a neighbouring column, change depth, or clear a flight path.

Use either an earlier RGB/range-only estimate, or the explicitly marked model
which also sees canton fractions. Do not treat the latter as purely visual.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..model import Land
from ..water import TYPES
from ..zurich import INDEX
from .named_water import subset
from .paired_cues import THRESHOLD
from .precision import Quality, RankedMatches
from .rig_fusion import ColumnPilot
from .rig_pair import CROPS, full_rig


def mix(prob, previous, reliability):
    """Bounded pooling of two correlated distributions.

    Input rows are probabilities conditional on foreground. The earlier pass
    can only strengthen classes that have support in the current row. When
    no compatible mass remains the live distribution passes through.
    """
    if prob.shape != previous.shape or prob.ndim != 2 or reliability.shape != (len(prob),):
        raise ValueError("mismatched distribution rows")
    agree = np.minimum(1.0, prob * 14.0)
    valid = prob >= 0.025
    supported = previous * agree * valid
    mass = supported.sum(1)
    weight = 0.68 * np.clip(reliability, 0, 1) * np.minimum(mass / 0.52, 1)
    conditional = supported / mass.clip(1e-8)[:, None]
    return prob + (conditional - prob) * weight[:, None]


def condition(grid, pose, result, previous, kind):
    """Keep sky, depth, hardware calibration and the safety BEV untouched."""
    image = result.image
    est = image.columns
    if previous.shape != (*grid.shape, 6):
        raise ValueError("map dimensions")
    lookup = np.full(grid.shape, -1, np.int32)
    lookup.flat[est.cells] = np.arange(len(est.cells))
    sample = previous.reshape(-1, 6)[est.cells]
    columns = mix(est.probs, sample, np.minimum(1.0, est.count / 2.0))
    out = image.probability.copy()
    raw = out[:, INDEX[kind]].copy()
    for i, cam in enumerate(full_rig(pose)):
        z = image.depth[i]
        u, v = np.nonzero((z > 1) & (z < 240) & (out[i, -1] < 0.6))
        if not len(u) or not len(est.cells):
            continue
        world = cam.unproject(np.column_stack([v, u]) * 5 + 2, z[u, v])
        x = np.floor((world[:, 0] - grid.x0) / grid.cell + 0.5).astype(int)
        y = np.floor((world[:, 1] - grid.y0) / grid.cell + 0.5).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < grid.width) & (y < grid.height)
        j = np.flatnonzero(inside)
        where = lookup[y[j], x[j]]
        chosen = j[where >= 0]
        k = where[where >= 0]
        r, c = u[chosen], v[chosen]
        depth = z[r, c]
        vertical = world[chosen, 2] - est.mean[k]
        scan = result.scan[i, r, c]
        behind = np.where(scan > 1, np.maximum(depth - scan, 0.0), 0.0)
        # A façade may be below the roof. For a road or water pixel,
        # discrepancy in either direction is evidence against the projection.
        dz = np.abs(vertical) if kind in (Land.ROAD, Land.WATER) else np.maximum(0.0, vertical)
        confidence = np.exp(
            -0.5 * ((dz / (1.5 + 0.032 * depth)) ** 2 + (behind / (1.5 + 0.05 * depth)) ** 2)
        )
        confidence *= np.minimum(1, est.count[k] / 2.0)
        live = out[i, :6, r, c]
        target = live.sum(1, keepdims=True)
        changed = mix(live / target.clip(1e-7), sample[k], confidence)
        out[i, :6, r, c] = changed * target
    if not np.all(np.isfinite(out)) or not np.allclose(out.sum(1), 1, atol=1e-4):
        raise ValueError("camera probability mass")
    forecast = replace(image, probability=out, columns=replace(est, probs=columns))
    return replace(result, image=forecast), raw


class Reader:
    def __init__(self, parent, previous, kind):
        self.parent = parent
        self.kind = kind
        self.previous = previous
        self.history = {}
        self.distance_confidence = None

    @property
    def nbytes(self):
        return sum(a.nbytes for v in self.history.values() for a in v) + self.previous.nbytes

    def __call__(self, grid, pose, packet, pred):
        before = self.parent(grid, pose, packet, pred)
        self.distance_confidence = self.parent.distance_confidence
        answer, live = condition(grid, pose, before, self.previous, self.kind)
        t = self.parent.t
        self.history = {k: v for k, v in self.history.items() if t - k <= 5}
        columns = before.image.columns
        raw = np.zeros(grid.shape, np.float32)
        raw.flat[columns.cells] = columns.probs[:, INDEX[self.kind]]
        self.history[t] = (live, raw)
        return answer


class Matches(RankedMatches):
    """Check every final ray against the original image score and the earlier pass."""

    def __init__(self, mode, cue, reader, guide):
        super().__init__(mode, cue, reader)
        self.guide = guide
        self.named = guide is not None
        self.survey = reader.head.previous[..., INDEX[cue]]
        self.windows = []

    def advance(self, tick):
        head = self.reader.head
        image, current = head.history[tick.time]
        water = self.cue == Land.WATER
        prior = self.guide if self.named else self.survey
        available = head.previous.sum(-1) > 0
        agree = (prior >= 0.19) | ~available
        if self.named:
            agree = prior >= 0.32
        elif self.cue in (Land.TREE, Land.BUILDING):
            agree |= (current >= 0.74) & (tick.visual >= 0.65)
        original = np.zeros(tick.eligible.shape, np.float32)
        evidence = []
        for e in tick.bank:
            x, y = e.pixel.T // 5
            live = image[e.camera, y, x]
            k = e.cell
            enough = live >= (0.035 if water else 0.065)
            # Confirmation must rely on independent pixel and surface evidence.
            # A prior on its own cannot satisfy the threshold even if certain.
            enough &= (current.flat[k] >= 0.015) | (live >= 0.12) | (e.box >= THRESHOLD)
            q = subset(e, enough)
            p = live[enough]
            evidence.append(replace(q, quality=q.quality * (0.72 + 0.28 * p)))
            np.maximum.at(original.ravel(), q.cell, p)
        strength = np.sqrt(np.clip(original * current, 0, 1))
        normal = tick.eligible & agree & (original > 0)
        score = tick.rank + 1.2 * prior + 0.45 * strength + 0.16 * original
        selected = replace(tick, eligible=normal, rank=score, bank=tuple(evidence))
        count, cell = super().advance(selected)
        self.windows.append((tick.time, int(normal.sum()), count))
        return count, cell

    def proof(self, k):
        rows = super().proof(k)
        for row in rows:
            before, columns = self.reader.head.history[row["time"]]
            row["observed_bev"] = float(columns.flat[k])
            row["previous_pass"] = float(self.survey.flat[k])
            row["previous_type"] = float(self.guide.flat[k]) if self.named else None
            for e in row["observations"]:
                u, v = e["pixel"]
                e["image_before_prior"] = float(before[CROPS.index(e["camera"]), v // 5, u // 5])
        return rows


class Reobserved(ColumnPilot):
    """Evidence from a previous survey is never passed into the safety controller."""

    def __init__(self, *args, previous, label, noun=None, types=None, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            label not in ("patrol", "context")
            or self.coupled.frames != 5
            or not self.coupled.adaptive
            or self.mode not in ("hybrid", "pair", "dense")
            or previous.shape != (*self.grid.shape, 6)
            or not np.isfinite(previous).all()
            or previous.min() < 0
            or not np.all(np.isclose(previous.sum(2), 1, atol=2e-5) | (previous.sum(2) == 0))
        ):
            raise ValueError("unregistered survey input")
        name = None
        if noun is not None:
            if (
                self.order.cue != Land.WATER
                or noun not in TYPES
                or types is None
                or types.shape != (*self.grid.shape, len(TYPES))
                or not np.isfinite(types).all()
                or types.min() < 0
                or not np.allclose(types.sum(2), previous[..., INDEX[Land.WATER]], atol=2e-5)
            ):
                raise ValueError("expected calibrated water mass")
            name = types[..., TYPES.index(noun)].copy()
        self.noun = noun
        self.label = label
        self.head = Quality(Reader(self.coupled, previous, self.order.cue))
        self.matches = Matches(self.mode, self.order.cue, self.head, name)
        self.windows = self.matches.windows

    def paired(self, state, t, packet, common):
        super().paired(state, t, packet, common)
        self.buffer_bytes += self.head.head.nbytes
        if self.noun is not None:
            self.buffer_bytes += self.matches.guide.nbytes
        if self.candidate:
            self.candidate["source"] += "+prior-" + self.label
            if self.noun is not None:
                self.candidate["cue"] = self.noun
            k = self.candidate["cell"]
            self.candidate["prior_score"] = float(self.matches.survey.flat[k])
            self.candidate["prior_type"] = (
                float(self.matches.guide.flat[k]) if self.noun is not None else None
            )
