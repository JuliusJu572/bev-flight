"""Ground a water word on a visible layer below the flight envelope.

An overhanging crown and a river can share a 5 m cell. The recogniser may
look below the envelope, but cannot clear that column for flight. Fit short
level patches solely to the sparse calibrated range sensors. Every vote
comes from a different, unmeasured pixel in an actual camera exposure.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from ..instructions import local_support
from ..model import Land
from ..water import TYPES
from .ground_pair import Rays, paint
from .paired_cues import pool
from .rig_pair import body_lift, full_rig, to_world
from .surface_fix import SurfaceEyes, SurfacePilot, reduce_rays, sector
from .wet_regions import RegionalTracks, regions


@dataclass(frozen=True)
class Sheet:
    z: np.ndarray
    samples: np.ndarray
    scale: np.ndarray
    dates: np.ndarray


def range_points(state, anchors):
    """12 x 12 per camera, centres 22, 62, ..., 462 in a 480 pixel image."""
    if anchors.shape != (2, 12, 12) or not np.isfinite(anchors).all() or anchors.min() < 0:
        raise ValueError("wrong sparse stereo range input")
    points = []
    for cam, measured in zip(full_rig(state), anchors, strict=True):
        j, i = np.nonzero((measured > 1) & (measured < 240))
        uv = np.column_stack([i, j]) * 40 + 22
        points.append(cam.unproject(uv, measured[j, i]))
    return np.concatenate(points)


def surface_height(z, times):
    """Most supported narrow lower mode. A canopy can dominate the median."""
    if len(z) < 3:
        return None
    ids = np.argsort(z)
    h = z[ids]
    upper = np.searchsorted(h, h + 0.96, side="right")
    n = upper - np.arange(len(h))
    # Prefer a level, repeatable surface. A single low outlier is insufficient.
    possible = np.flatnonzero((n >= 3) & (n >= 0.17 * n.max()))
    if not len(possible):
        return None
    minimum = h[possible[0]]
    score = n[possible] ** 0.63 / (1 + np.maximum(0, h[possible] - minimum - 0.45) / 2.2)
    i = possible[np.argmax(score)]
    values = h[i : upper[i]]
    clocks = len(np.unique(times[ids[i : upper[i]]]))
    if clocks < 2:
        return None
    height = float(np.median(values))
    return height, len(values), float(np.median(abs(values - height))), clocks


def cells(grid, world):
    x, y = np.floor((world[..., :2] - [grid.x0, grid.y0]) / grid.cell + 0.5).astype(int).T
    ok = (x >= 0) & (y >= 0) & (x < grid.width) & (y < grid.height)
    return ok, np.where(ok, y * grid.width + x, 0)


class Levels:
    def __init__(self, grid):
        self.grid = grid
        self.frames = deque(maxlen=5)

    def update(self, t, points, possible):
        import cv2

        if self.frames and t <= self.frames[-1][0]:
            raise ValueError("duplicate range time")
        if points.ndim != 2 or points.shape[-1] != 3 or not np.isfinite(points).all():
            raise ValueError("missing sparse range positions")
        if possible.shape != self.grid.shape:
            raise ValueError("mismatched region")
        while self.frames and t - self.frames[0][0] > 5:
            self.frames.popleft()
        self.frames.append((t, points.copy()))
        out = [np.zeros(self.grid.shape, np.float32) for _ in range(4)]
        if not possible.any() or len(self.frames) < 2:
            return Sheet(*out)
        world = np.concatenate([a for _, a in self.frames])
        times = np.repeat(np.arange(len(self.frames)), [len(a) for _, a in self.frames])
        ok, k = cells(self.grid, world)
        _, components = cv2.connectedComponents(possible.astype(np.uint8), connectivity=8)
        ok &= possible.flat[k]
        if not ok.any():
            return Sheet(*out)
        labels = components.flat[k[ok]]
        world = world[ok]
        times = times[ok]
        # Share range estimates in 20 by 20 metre blocks. Never link across
        # disconnected components or extrapolate from a distant shoreline.
        yy, xx = np.nonzero(possible)
        groups = np.column_stack((components[yy, xx], yy // 4, xx // 4))
        unique, group = np.unique(groups, axis=0, return_inverse=True)
        g = self.grid
        for n, (tag, y, x) in enumerate(unique):
            cx = g.x0 + (x * 4 + 1.5) * g.cell
            cy = g.y0 + (y * 4 + 1.5) * g.cell
            use = (labels == tag) & ((world[:, 0] - cx) ** 2 + (world[:, 1] - cy) ** 2 <= 37.5**2)
            if np.sum(use) < 3:
                continue
            fit = surface_height(world[use, 2], times[use])
            if fit is None:
                continue
            loc = group == n
            for dst, v in zip(out, fit, strict=True):
                dst[yy[loc], xx[loc]] = v
        return Sheet(*out)


class LayerEyes(SurfaceEyes):
    """Keep the camera output before any top-envelope reconciliation."""

    def __call__(self, grid, state, packet, pred):
        raw = super().__call__(grid, state, packet, pred)
        self.original = raw
        self.sparse = range_points(state, packet.anchors)
        return raw


def propose(grid, state, c, heads, sheet, possible, prior, noun, boxes, mode):
    """Each alternative starts at a measured pose and a pixel, never a box centre."""
    raw = heads.original
    p = raw.image.probability[c]
    d = raw.image.depth[c]
    cam = full_rig(state)[c]
    a, b = np.nonzero((d > 1) & (d < 240) & (p[6] < 0.61))
    uv = np.column_stack((b, a)) * 5 + 2
    uv_ok = ~((a % 8 == 4) & (b % 8 == 4))
    predicted = d[a, b]
    unit = cam.unproject(uv, np.ones_like(predicted)) - cam.origin
    before = cam.origin + unit * predicted[:, None]
    ok, idx = cells(grid, before)
    # Never search the map for an initial aim point. The unsnapped neural
    # depth must already land in the requested connected surface.
    ok &= uv_ok & possible.flat[idx] & (unit[:, 2] < -0.15) & (sheet.samples.flat[idx] >= 3)
    i = np.flatnonzero(ok)
    uv = uv[i]
    unit = unit[i]
    a, b = a[i], b[i]
    predicted = predicted[i]
    selected = idx[i]
    z = sheet.z.flat[selected]
    optical = (z - cam.origin[2]) / unit[:, 2]
    uncertainty = np.clip(raw.uncertainty[c, a, b], 0.4, 5)
    aux = 1.35 + 0.012 * predicted + 0.84 * uncertainty
    residual = (optical - predicted) / aux
    # An earlier surface along the same ray usually means an occluding object.
    ok = (optical > 1) & (optical < 240) & (residual >= -2.2) & (residual <= 1.75)
    world = cam.origin + unit * optical[:, None]
    inside, k = cells(grid, world)
    ok &= (
        inside
        & possible.flat[k]
        & (sheet.samples.flat[k] >= 3)
        & (abs(sheet.z.flat[k] - z) < 0.85)
    )
    disparity = np.linalg.norm(world[:, :2] - before[i, :2], axis=1)
    ok &= disparity < 5
    j = TYPES.index(noun)
    wet = heads.subtypes[c, :, a, b]
    broad = 0.54 * p[3, a, b] + 0.26 * (1 - wet[:, 0]) + 0.2 * heads.wet[c, a, b]
    typed = wet[:, j + 1]
    image = np.sqrt(broad * typed)
    # This remains an image-only probability. The survey and temporal column
    # distribution cannot manufacture a frame or lift a zero camera score.
    minimum = np.where(
        (prior.flat[k] > 0.32) if prior is not None else np.zeros_like(k, bool), 0.025, 0.055
    )
    ok &= (image >= minimum) & (typed >= 0.002)
    quality = heads.distance_confidence[c, a, b]
    x, y = np.divmod(k, grid.width)[::-1]
    centre = np.column_stack((x * grid.cell + grid.x0, y * grid.cell + grid.y0))
    boundary = np.max(abs(world[:, :2] - centre), axis=1) / (grid.cell / 2)
    independent = np.minimum(1, sheet.samples.flat[k] / 10.0)
    agreement = np.exp(-0.5 * residual**2)
    weight = (
        agreement
        * (0.56 + 0.44 * quality)
        * (0.82 + 0.18 * independent)
        * (1 - 0.24 * boundary**3)
        * (1 - p[6, a, b])
    )
    weight *= 1 - 0.14 * np.minimum(1, sheet.scale.flat[k] / 0.25)
    ok &= weight >= 0.20
    strength, link = paint(boxes, Land.WATER)
    values = strength[a, b]
    labels = link[a, b]
    if mode == "dense":
        values *= 0
        labels.fill(-1)
    body = body_lift(state, cam, uv[ok], optical[ok])
    point = to_world(state, body)
    return Rays(
        c,
        uv[ok],
        k[ok],
        image[ok],
        predicted[ok],
        optical[ok],
        optical[ok],
        body,
        point,
        weight[ok],
        np.zeros(len(body), bool),
        values[ok],
        labels[ok],
    )


class LayerTracks(RegionalTracks):
    def __init__(self, mode, reader, grid, prior, noun, subtypes):
        super().__init__(mode, reader, grid, prior, noun, subtypes)
        self.levels = Levels(grid)
        self.by_time = {}

    def advance(self, tick):
        result = super().advance(tick)
        self.by_time = {w.time: self.by_time[w.time] for w in self.window}
        for row in self.confirmed:
            sheet = self.by_time[row["time"]]
            k = row["cell"]
            z = float(sheet.z.flat[k])
            row["region"]["surface"] = dict(
                z=z,
                count=int(sheet.samples.flat[k]),
                clocks=int(sheet.dates.flat[k]),
                mad=float(sheet.scale.flat[k]),
            )
        return result

    def observe(self, tick):
        g = self.grid
        reader = self.reader
        heads = reader.head.image_head
        frame = reader.frame.image.columns.observation(g)
        names = reader.head.map.types
        j = TYPES.index(self.noun)
        typed = names[..., j]
        terrain = regions(names, self.noun)
        old = self.older
        guided = old.credible if old else np.zeros(g.shape, bool)
        supported = terrain.credible.copy()
        if old:
            supported &= self.prior < 0
        possible = guided | supported
        sheet = self.levels.update(tick.time, heads.sparse, possible)
        self.by_time[tick.time] = sheet
        ahead, along, cross = sector(g, tick.state)
        permitted = (
            possible & ahead & frame.visible & (frame.posterior.count >= 2) & (sheet.samples >= 3)
        )
        image = np.zeros(g.shape, np.float32)
        votes = np.zeros_like(image)
        peak = np.zeros_like(image)
        boost = np.zeros_like(image)
        summary, bank = [], []
        for c in (0, 1):
            e = propose(
                g,
                tick.state,
                c,
                heads,
                sheet,
                possible,
                self.prior,
                self.noun,
                tick.boxes[c],
                self.mode,
            )
            take = permitted.flat[e.cell]
            strength = (0.26 + 0.74 * e.image_prob) * e.quality + 0.06 * np.minimum(
                e.box / 0.08, 1
            )
            bank.append(reduce_rays(e, take, e.quality, strength))
            summary.append(pool(e, self.mode))
            if not take.any():
                continue
            cells = e.cell[take]
            order = np.lexsort((-strength[take], cells))
            best = np.flatnonzero(take)[order[np.diff(cells[order], prepend=-1) != 0]]
            k = e.cell[best]
            votes.flat[k] += e.quality[best]
            image.flat[k] += e.image_prob[best] * e.quality[best]
            np.maximum.at(peak.ravel(), k, e.quality[best])
            np.maximum.at(boost.ravel(), k, e.box[best])
        image /= votes.clip(1e-6)
        base = frame.semantic[..., Land.WATER]
        support = 0.62 * image + 0.28 * typed + 0.10 * base
        inner, purity, mass = terrain.inner, terrain.purity, terrain.mass
        if old:
            support = np.where(guided, 0.56 * self.prior + 0.44 * support, support)
            inner, purity, mass = (
                np.where(guided, b, a)
                for a, b in ((inner, old.inner), (purity, old.purity), (mass, old.mass))
            )
        confidence = np.minimum(1, boost / 0.08)
        score = support + (1 - support) * 0.12 * confidence
        related = 0.66 * inner + 0.34 * local_support(support)
        eligible = permitted & (votes > 0) & (peak >= 0.36) & (score >= 0.27)
        evidence = np.minimum(1, sheet.samples / 14)
        # High confidence in a physical surface outranks a nominally closer
        # cell at a discontinuity. No reference surface enters this rule.
        rank = (
            score
            + 0.68 * inner
            + 0.26 * purity
            + 0.82 * peak
            + 0.12 * confidence
            + 0.32 * image
            + 0.14 * evidence
            - 0.28 * sheet.scale
            - 0.0013 * along
            - 0.001 * cross
        )
        return replace(
            tick,
            eligible=eligible,
            rank=rank,
            probability=score,
            support=related,
            visual=image,
            base=base,
            matched=boost,
            projections=tuple(summary),
            bank=tuple(bank),
        ), (names, inner, purity, mass, guided)


class LayerPilot(SurfacePilot):
    def __init__(self, *args, subtypes=None, **kwargs):
        super().__init__(*args, subtypes=subtypes, **kwargs)
        if self.noun not in TYPES or not isinstance(self.coupled.image_head, LayerEyes):
            raise ValueError("requires a water subtype and raw image predictions")
        self.matches = LayerTracks(
            self.mode, self.head, self.grid, self.matches.prior, self.noun, subtypes
        )

    def paired(self, state, t, packet, common):
        super().paired(state, t, packet, common)
        r = self.matches
        if r.older:
            self.buffer_bytes += sum(v.nbytes for v in vars(r.older).values())
        self.buffer_bytes += sum(v.nbytes for a in r.stats.values() for v in a)
        self.buffer_bytes += sum(v.nbytes for a in r.by_time.values() for v in vars(a).values())
        self.buffer_bytes += sum(v.nbytes for _, v in r.levels.frames)
        if self.candidate:
            self.candidate["source"] += "+visible-level"
            self.candidate["region"] = r.selected[-1]
