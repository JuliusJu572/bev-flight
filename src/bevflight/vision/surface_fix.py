"""Solve a visual landmark in the body frame from successive, measured rays.

The detector is only ever called on an RGB pair. Every hypothesis has a
pixel, depth and pose. A previous survey, when explicitly enabled, supplies
one additional probability *at those cells*. It does not produce rays,
replace a missing pose or grant motion through a cell.
"""

from __future__ import annotations

from dataclasses import replace
from math import hypot

import numpy as np

from ..instructions import local_support
from ..model import Land
from ..water import TYPES
from ..zurich import INDEX
from .consensus3d import associate
from .cue_geometry import axial_evidence
from .ground_pair import project
from .paired_cues import THRESHOLD, Matches, pool
from .pixel_head import Refined, Residual, features
from .precision import Quality
from .rig_fusion import ColumnPilot
from .rig_pair import CROPS, Prediction
from .square_head import photo_input
from .urban_features import probabilities


class SurfaceEyes:
    """No chart, task code, target mask or evaluation class enters this model."""

    def __init__(self, path, encoder=None):
        self.sess = Residual(path).sess
        names = [v.name for v in self.sess.get_inputs()]
        self.external = names == ["features", "rgb", "tokens"]
        if not self.external and names != ["features", "rgb"]:
            raise ValueError("invalid camera input")
        if [v.name for v in self.sess.get_outputs()] != [
            "logits",
            "optical_z",
            "scale",
            "within_5_logit",
            "types",
            "wet",
        ]:
            raise ValueError("invalid camera output")
        self.encoder = encoder
        self.distance_confidence = self.subtypes = self.wet = None

    def __call__(self, grid, state, packet, pred):
        if tuple(pred.enabled) != (0, 1):
            raise ValueError("expected two calibrated views")
        x = features(grid, state, packet, pred)
        photos = photo_input(packet)
        args = {"features": x, "rgb": photos}
        if self.external:
            if self.encoder is None:
                raise ValueError("supply the frozen Small encoder")
            args["tokens"] = self.encoder(photos)
        logits, d, b, q, types, wet = self.sess.run(None, args)
        if [r.shape for r in (logits, d, b, q, types, wet)] != [
            (2, n, 96, 96) for n in (7, 1, 1, 1, 4, 1)
        ]:
            raise ValueError("expected dual 96x96 predictions")
        if not all(np.isfinite(r).all() for r in (logits, d, b, q, types, wet)) or b.min() <= 0:
            raise ValueError("invalid model output")
        self.distance_confidence = 1 / (1 + np.exp(-np.clip(q[:, 0], -30, 30)))
        self.subtypes = probabilities(types)
        self.wet = 1 / (1 + np.exp(-np.clip(wet[:, 0], -30, 30)))
        image = Prediction(probabilities(logits), d[:, 0], pred.columns, pred.enabled)
        return Refined(image, b[:, 0], x[:, 22] * 100)


class View(Quality):
    def __call__(self, grid, state, packet, pred):
        self.frame = super().__call__(grid, state, packet, pred)
        return self.frame


def prior_grid(grid, previous, cue, kind, subtypes):
    if kind is not None and (cue != Land.WATER or kind not in TYPES):
        raise ValueError("unsupported subtype")
    if previous is None:
        if subtypes is not None:
            raise ValueError("subtypes need a survey")
        return None
    prob = np.asarray(previous)
    seen = prob.sum(-1)
    if (
        prob.shape != (*grid.shape, 6)
        or prob.min() < 0
        or not np.isfinite(prob).all()
        or not np.all((seen == 0) | np.isclose(seen, 1, atol=2e-5))
    ):
        raise ValueError("invalid survey posterior")
    data = prob[..., INDEX[cue]]
    if kind:
        if (
            subtypes is None
            or subtypes.shape != (*grid.shape, len(TYPES))
            or subtypes.min() < 0
            or not np.isfinite(subtypes).all()
            or not np.allclose(subtypes.sum(2), data, atol=2e-5)
        ):
            raise ValueError("inconsistent water posterior")
        data = subtypes[..., TYPES.index(kind)]
    result = np.where(seen > 0, data, -1.0).astype(np.float32)
    result.setflags(write=False)
    return result


def sector(grid, state):
    x, y = grid.axes()
    dx = x[None] - state.position[0]
    dy = y[:, None] - state.position[1]
    c, s = np.cos(state.yaw), np.sin(state.yaw)
    along = dx * c + dy * s
    cross = abs(dy * c - dx * s)
    visible = (along >= 0) & (along <= 175) & (cross <= np.minimum(85.0, 0.8 * along + 20.0))
    return visible, along, cross


def surface_weights(e, grid, confidence, mean, flat):
    """Select inside a measured surface. Do not move any point to the centre."""
    u, v = e.pixel.T // 5
    quality = confidence[e.camera, v, u]
    xy = e.world[:, :2]
    raw = np.floor((xy - [grid.x0, grid.y0]) / grid.cell + 0.5)
    centre = raw * grid.cell + [grid.x0, grid.y0]
    edge = np.max(abs(xy - centre), axis=1) / (grid.cell / 2)
    # A ground ray near a cell boundary is sensitive to a small depth error.
    # A wall legitimately lies near the boundary of a roof column.
    dz = e.world[:, 2] - mean.flat[e.cell]
    gap = np.abs(dz) if flat else np.maximum(0, dz)
    known = np.exp(-0.5 * (gap / (1.0 + 0.018 * e.mixed_z)) ** 2)
    interior = 1 - (0.31 if flat else 0.08) * edge**3
    calibrated = 0.18 + 0.82 * quality**1.6
    return np.clip(e.quality * interior * calibrated * (0.20 + 0.80 * known), 0, 1)


def reduce_rays(e, chosen, weight, score):
    """Keep alternative surfaces in each cell, including sides of buildings."""
    from .paired_cues import Evidence

    ids = np.flatnonzero(chosen)
    vox = np.floor(e.world[ids] / 1.3).astype(np.int32)
    # Explicit tuples work for any origin. Keep the highest score per voxel.
    x, y, z = vox.T
    order = np.lexsort((-score[ids], x, y, z, e.cell[ids]))
    ids = ids[order]
    if ids.size:
        flags = (np.diff(e.cell[ids]) != 0) | (np.diff(vox[order], axis=0) != 0).any(1)
        ids = ids[np.r_[True, flags]]
    return Evidence(
        e.camera,
        e.cell[ids],
        e.pixel[ids],
        e.image_prob[ids],
        weight[ids],
        e.box[ids],
        e.box_id[ids],
        e.body[ids],
        e.world[ids],
        e.mixed_z[ids],
    )


def evidence(tick, reader, grid, cue, prior, noun, mode):
    raw = reader.frame
    view = raw.image
    depth_model = reader.head.image_head
    frame = view.columns.observation(grid)
    flat = cue in (Land.ROAD, Land.WATER)
    ahead, along, cross = sector(grid, tick.state)
    live = frame.visible & (frame.posterior.count >= 2) & ahead
    local = frame.semantic[..., cue]
    counts = np.zeros(grid.shape, np.float32)
    image = np.zeros_like(counts)
    box = np.zeros_like(counts)
    uq = np.zeros_like(counts)
    agreement = np.zeros_like(counts)
    bank = []
    history = []
    rays = project(
        grid, tick.state, view, tick.boxes, cue, scan=raw.scan, uncertainty=raw.uncertainty
    )
    for e in rays:
        if mode == "dense":
            e = replace(e, box=np.zeros_like(e.box), box_id=np.full_like(e.box_id, -1))
        u, v = e.pixel.T // 5
        p = e.image_prob
        wet = None
        if cue == Land.WATER:
            types = depth_model.subtypes[e.camera, :, v, u]
            broad = 0.54 * p + 0.26 * (1 - types[:, 0]) + 0.20 * depth_model.wet[e.camera, v, u]
            if noun:
                conditional = types[:, TYPES.index(noun) + 1]
                # Evidence for generic water and for the requested noun must
                # both originate on the live pixel, even with a survey.
                wet = conditional
                p = np.sqrt(broad * conditional)
            else:
                p = broad
        e = replace(e, image_prob=p)
        weight = surface_weights(e, grid, reader.quality, frame.posterior.mean, flat)
        gate = 0.025 if prior is not None and flat else 0.055 if flat else 0.14
        selected = live.flat[e.cell] & (weight >= 0.20) & (p >= gate)
        if wet is not None:
            selected &= wet >= 0.005
        strength = (0.16 + 0.84 * p) * weight + 0.08 * np.minimum(e.box / 0.075, 1)
        subset = reduce_rays(e, selected, weight, strength)
        bank.append(subset)
        history.append(pool(e, mode))
        if not selected.any():
            continue
        cells = e.cell[selected]
        ordering = np.lexsort((-strength[selected], cells))
        best = np.flatnonzero(selected)[ordering[np.diff(cells[ordering], prepend=-1) != 0]]
        k = e.cell[best]
        image.flat[k] += p[best] * weight[best]
        counts.flat[k] += weight[best]
        np.maximum.at(uq.ravel(), k, weight[best])
        np.maximum.at(box.ravel(), k, e.box[best])
        agreement.flat[k] += 1
    image /= counts.clip(1e-6)
    seen = counts > 0
    joint = 0.61 * image + 0.39 * local
    if noun:
        joint = 0.84 * image + 0.16 * local
    if prior is not None:
        w = 0.50 if flat else 0.24
        joint = np.where(prior >= 0, joint * (1 - w) + w * prior, joint)
    boost = np.minimum(1, box / 0.08)
    posterior = joint + (1 - joint) * 0.17 * boost
    # Weak spatial support may guide the ranking, but it cannot invent votes.
    support = local_support(np.where(frame.visible, posterior, 0))
    ridge = axial_evidence(posterior) if cue == Land.ROAD else support
    possible = seen & live & (uq >= 0.31)
    if flat:
        possible &= posterior >= 0.17
        if prior is not None:
            possible &= (
                (prior >= 0.10) | (prior < 0) | ((image > 0.8) & (local > 0.72) & (noun is None))
            )
    else:
        possible &= (posterior >= 0.48) & (support >= 0.18)
    rank = (
        posterior
        + 0.33 * support
        + 0.21 * ridge
        + 0.36 * uq
        + 0.12 * boost
        + 0.095 * (agreement > 1)
    )
    rank -= 0.0009 * along + 0.0011 * cross
    return replace(
        tick,
        eligible=possible,
        rank=rank,
        probability=posterior,
        support=support,
        visual=image,
        base=local,
        matched=box,
        projections=tuple(history),
        bank=tuple(bank),
    )


def score_cluster(rows, cue, prior, noun):
    """Every term is available at decision time. Weigh each position once."""
    optical = []
    quality = []
    for r in rows:
        v = r["observations"]
        optical.append(max(o["image"] for o in v))
        quality.append(max(o["weight"] for o in v))
    direct = max(q["box"] for q in rows)
    box = min(1.0, direct / 0.075)
    p = float(np.mean([q["score"] for q in rows]))
    base = float(np.mean([q["bev"] for q in rows]))
    support = float(np.mean([q["support"] for q in rows]))
    visible = float(np.mean(optical))
    reliable = float(np.mean(quality))
    minimum = min(quality)
    n = len(rows)
    if n < 3 or reliable < 0.46 or minimum < 0.24:
        return None
    if cue in (Land.TREE, Land.BUILDING):
        if p < 0.61 or visible < 0.47 or reliable < 0.59:
            return None
    elif prior is not None and prior >= 0:
        if noun and prior < 0.32:
            return None
        if prior < 0.22 and (noun or p < 0.72 or visible < 0.80):
            return None
        if visible < 0.052 and base < 0.08:
            return None
        if p < 0.38 or (support < 0.105 and prior < 0.84):
            return None
        if cue == Land.ROAD and p < 0.55 and (support < 0.32 or visible < 0.19):
            return None
    elif cue == Land.WATER:
        if noun:
            if p < 0.45 or visible < 0.39:
                return None
        elif p < 0.44 or visible < 0.32 or base < 0.12:
            return None
        if support < 0.16 and p < 0.75:
            return None
    elif p < 0.50 or visible < 0.32 or base < 0.22 or support < 0.25:
        return None
    return (
        p
        + 0.44 * reliable
        + 0.21 * minimum
        + 0.18 * support
        + 0.14 * visible
        + 0.07 * box
        + 0.07 * min(n - 3, 2)
    )


class Tracks(Matches):
    """First test 3-D agreement. Then rank whole tracks across exposures."""

    def __init__(self, mode, reader, grid, cue, prior, noun):
        super().__init__(mode)
        self.reader = reader
        self.grid = grid
        self.cue = cue
        self.prior = prior
        self.noun = noun
        self.last = None
        self.decision = None

    def advance(self, raw):
        tick = evidence(raw, self.reader, self.grid, self.cue, self.prior, self.noun, self.mode)
        self.last = tick
        return self.accumulate(tick)

    def accumulate(self, tick):
        if self.window and tick.time <= self.window[-1].time:
            raise ValueError("non-increasing pose time")
        self.window = [r for r in self.window if tick.time - r.time <= 5.0]
        self.confirmed = []
        self.decision = None
        if any(
            hypot(*np.subtract(tick.state.position, r.state.position)[:2]) < 3 for r in self.window
        ):
            return 0, None
        self.window.append(tick)
        votes = np.zeros(tick.eligible.shape, np.int16)
        price = np.zeros_like(tick.rank)
        for r in self.window:
            votes += r.eligible
            price += r.rank * r.eligible
        maximum = int(votes[tick.eligible].max(initial=0))
        if maximum == 0:
            return 0, None
        ids = np.flatnonzero(tick.eligible & (votes >= 3))
        rank = price / votes.clip(1) + 0.06 * votes
        order = ids[np.argsort(-rank.flat[ids], kind="stable")[:12]]
        best = -np.inf
        winner = None
        for index in order:
            cell = int(index)
            rows = associate(self.window, cell, self.mode, THRESHOLD)
            if not rows:
                continue
            prior = None if self.prior is None else float(self.prior.flat[cell])
            value = score_cluster(rows, self.cue, prior, self.noun)
            if value is not None and value > best:
                self.confirmed = rows
                winner = cell
                self.decision = float(value)
                best = value
        if winner is not None:
            return 3, winner
        fallback = int(np.argmax(np.where(tick.eligible & (votes == maximum), rank, -np.inf)))
        return min(2, maximum), fallback


class SurfacePilot(ColumnPilot):
    """Body-fixed landmark pilot. The optional chart never enters the controller."""

    def __init__(self, *args, previous=None, subtypes=None, noun=None, label=None, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            self.coupled.frames != 5
            or not self.coupled.adaptive
            or self.mode not in ("pair", "hybrid", "dense")
            or (previous is None) != (label is None)
        ):
            raise ValueError("inconsistent optical or prior configuration")
        self.head = View(self.coupled)
        cue = self.order.cue
        prior = prior_grid(self.grid, previous, cue, noun, subtypes)
        self.matches = Tracks(self.mode, self.head, self.grid, cue, prior, noun)
        self.noun = noun
        self.label = label
        self.windows = []

    def paired(self, state, t, packet, common):
        super().paired(state, t, packet, common)
        tick = self.matches.last
        self.updated -= self.trace[-1]["matched"]
        self.trace[-1].update(
            eligible=int(tick.eligible.sum()),
            matched=int((tick.eligible & (tick.matched >= THRESHOLD)).sum()),
            prior=self.label,
        )
        self.updated += self.trace[-1]["matched"]
        self.windows.append((tick.time, int(tick.eligible.sum()), self.hits))
        if self.matches.prior is not None:
            self.buffer_bytes += self.matches.prior.nbytes
        if self.candidate:
            k = self.candidate["cell"]
            self.candidate.update(
                score=float(tick.probability.flat[k]),
                base=float(tick.base.flat[k]),
                support=float(tick.support.flat[k]),
                cluster=self.matches.decision,
            )
            if self.matches.prior is not None:
                self.candidate.update(previous=float(self.matches.prior.flat[k]))
                self.candidate["source"] += "+prior-" + self.label
            if self.noun:
                self.candidate["cue"] = self.noun
            for row in self.confirmation:
                row["previous"] = self.candidate.get("previous")
                for o in row["observations"]:
                    o["image_before_prior"] = o["image"]
                    if o["camera"] not in CROPS:
                        raise ValueError("invalid camera")
