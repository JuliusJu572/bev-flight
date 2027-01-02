"""Classify water as a connected surface, localise it with on-board pixels.

The three water labels compete for the same water probability mass. A local
five-frame measurement can disprove an isolated image prediction. An optional
older survey supplies a second opinion with the same units. No component
centre, shore coordinate or mask is ever handed to the flight controller.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..instructions import local_support
from ..model import Land
from ..water import TYPES
from .ground_pair import project
from .paired_cues import pool
from .surface_fix import SurfacePilot, Tracks, reduce_rays, sector, surface_weights


@dataclass(frozen=True)
class Support:
    # All arrays are cell-aligned. The inner score measures local support for
    # the *requested* class. Purity compares it with the other water classes.
    inner: np.ndarray
    purity: np.ndarray
    mass: np.ndarray
    credible: np.ndarray


def regions(types, noun):
    """Require agreement at three spatial scales, in metres on the 5 m grid."""
    import cv2

    if types.ndim != 3 or types.shape[-1] != 3 or noun not in TYPES:
        raise ValueError("expected three competing water channels")
    wet = types.sum(-1)
    if not np.isfinite(types).all() or types.min() < 0 or wet.max() > 1.00003:
        raise ValueError("invalid water mass")
    target = types[..., TYPES.index(noun)].astype(np.float32)

    def total(a):
        return cv2.boxFilter(
            np.ascontiguousarray(a, np.float32),
            -1,
            (7, 7),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )

    # Hysteresis. Weak pixels belong only to regions with a strong core.
    inner = local_support(target)
    connected = (target >= 0.24) & (target > 0.55 * wet)
    _, lab = cv2.connectedComponents(connected.astype(np.uint8), connectivity=8)
    sizes = np.bincount(lab.ravel(), weights=target.ravel())
    sizes[0] = 0
    mass = sizes[lab].astype(np.float32)
    nearby = total(target)
    purity = nearby / (total(wet) + 0.5)
    credible = (mass >= 3.0) & (nearby >= 2.2) & (purity >= 0.59)
    return Support(inner, purity, mass, credible)


def combine(image, broad, names, noun):
    """Joint camera and column evidence before any optional survey.

    Use the full local subtype distribution. Abstain on a strong competing
    five-frame label even if the RGB classifier is confident in isolation.
    """
    i = TYPES.index(noun)
    local = names[:, i]
    other = np.maximum(names[:, (i + 1) % 3], names[:, (i + 2) % 3])
    valid = (other < 0.62) | (local > other * 0.50)
    score = 0.56 * np.sqrt(broad * image) + 0.44 * np.sqrt(broad * local)
    return score, valid


class RegionalTracks(Tracks):
    def __init__(self, mode, reader, grid, prior, noun, subtypes):
        super().__init__(mode, reader, grid, Land.WATER, prior, noun)
        self.older = regions(subtypes, noun) if subtypes is not None else None
        self.stats = {}
        self.selected = []

    def advance(self, tick):
        tick, stats = self.observe(tick)
        self.last = tick
        result = self.accumulate(tick)
        self.stats = {r.time: self.stats[r.time] for r in self.window if r.time in self.stats}
        self.selected = []
        if self.window and self.window[-1] is tick:
            self.stats[tick.time] = stats
        for row in self.confirmed:
            stats = self.stats[row["time"]]
            k = row["cell"]
            annotation = {
                "local_types": stats[0].reshape(-1, 3)[k].tolist(),
                "neighbourhood": float(stats[1].flat[k]),
                "purity": float(stats[2].flat[k]),
                "component_mass": float(stats[3].flat[k]),
                "survey_supported": bool(stats[4].flat[k]),
            }
            row["region"] = annotation
            self.selected.append(annotation)
        return result

    def observe(self, tick):
        g = self.grid
        reader = self.reader
        raw = reader.frame
        view = raw.image
        heads = reader.head.image_head
        local = reader.head.map.types
        j = TYPES.index(self.noun)
        typed = local[..., j]
        area = regions(local, self.noun)
        frame = view.columns.observation(g)
        ahead, along, cross = sector(g, tick.state)
        visible = ahead & frame.visible & (frame.posterior.count >= 2)
        old = self.older
        guided = old.credible if old else np.zeros(g.shape, bool)
        # A gap in the forecast gives no permission to use a neighbouring
        # identity. Use the stricter on-board test whenever it is absent.
        supported = area.credible.copy()
        if old is not None:
            supported &= self.prior < 0
        permitted = visible & (guided | supported)
        broad_bev = frame.semantic[..., Land.WATER]
        clouds = project(
            g, tick.state, view, tick.boxes, Land.WATER, scan=raw.scan, uncertainty=raw.uncertainty
        )
        image = np.zeros(g.shape, np.float32)
        votes = np.zeros(g.shape, np.float32)
        peak = np.zeros_like(votes)
        box = np.zeros_like(votes)
        bank, summary = [], []
        for e in clouds:
            if self.mode == "dense":
                e = replace(e, box=np.zeros_like(e.box), box_id=np.full_like(e.box_id, -1))
            u, v = e.pixel.T // 5
            names = heads.subtypes[e.camera, :, v, u]
            broad = (
                0.54 * e.image_prob + 0.26 * (1 - names[:, 0]) + 0.20 * heads.wet[e.camera, v, u]
            )
            prob, agrees = combine(names[:, j + 1], broad, local.reshape(-1, 3)[e.cell], self.noun)
            quality = surface_weights(e, g, reader.quality, frame.posterior.mean, True)
            near = guided.flat[e.cell]
            # Both classifiers must see the broad surface. An old chart
            # can rescue a weak label, never a missing image measurement.
            image_ok = (broad >= 0.028) & (names[:, j + 1] >= 0.001)
            take = permitted.flat[e.cell] & (quality >= 0.20) & image_ok
            take &= np.where(near, prob >= 0.025, agrees & (prob >= 0.10))
            strength = (0.22 + 0.78 * prob) * quality + 0.08 * np.minimum(e.box / 0.075, 1)
            e = replace(e, image_prob=prob)
            bank.append(reduce_rays(e, take, quality, strength))
            summary.append(pool(e, self.mode))
            if not take.any():
                continue
            ids = e.cell[take]
            order = np.lexsort((-strength[take], ids))
            winner = np.flatnonzero(take)[order[np.diff(ids[order], prepend=-1) != 0]]
            k = e.cell[winner]
            votes.flat[k] += quality[winner]
            image.flat[k] += prob[winner] * quality[winner]
            np.maximum.at(peak.ravel(), k, quality[winner])
            np.maximum.at(box.ravel(), k, e.box[winner])
        image /= votes.clip(1e-6)
        joint = 0.54 * image + 0.34 * typed + 0.12 * broad_bev
        inner, purity, mass = area.inner, area.purity, area.mass
        if old is not None:
            joint = np.where(guided, 0.54 * self.prior + 0.46 * joint, joint)
            inner, purity, mass = (
                np.where(guided, b, a)
                for a, b in ((inner, old.inner), (purity, old.purity), (mass, old.mass))
            )
        trust = np.minimum(1, box / 0.08)
        score = joint + (1 - joint) * 0.12 * trust
        support = 0.63 * inner + 0.37 * local_support(joint)
        possible = permitted & (votes > 0) & (peak >= 0.31) & (score >= 0.27)
        rank = score + 0.68 * inner + 0.26 * purity + 0.54 * peak + 0.13 * trust + 0.10 * image
        rank -= 0.0013 * along + 0.0012 * cross
        evidence = replace(
            tick,
            eligible=possible,
            rank=rank,
            probability=score,
            support=support,
            visual=image,
            base=broad_bev,
            matched=box,
            projections=tuple(summary),
            bank=tuple(bank),
        )
        return evidence, (local, inner, purity, mass, guided)


class RegionPilot(SurfacePilot):
    """Only for explicit subtypes, independent of the navigation model."""

    def __init__(self, *args, subtypes=None, **kwargs):
        super().__init__(*args, subtypes=subtypes, **kwargs)
        if self.noun not in TYPES or self.order.cue != Land.WATER:
            raise ValueError("expected river, lake or pool")
        self.matches = RegionalTracks(
            self.mode, self.head, self.grid, self.matches.prior, self.noun, subtypes
        )

    def paired(self, state, t, packet, common):
        super().paired(state, t, packet, common)
        self.buffer_bytes += sum(v.nbytes for a in self.matches.stats.values() for v in a)
        if self.matches.older:
            self.buffer_bytes += sum(v.nbytes for v in vars(self.matches.older).values())
        if self.candidate:
            self.candidate["source"] += "+region"
            self.candidate["region"] = self.matches.selected[-1]
