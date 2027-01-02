"""Detect a landmark in the aircraft frame and accumulate votes in the world frame.

The six-way satellite/canton maps used in the optional chart studies are
absent here. Each enabled camera can supply at most one point per 5 m cell,
and the pair can cast at most one vote at a given instant. Grounding evidence
is private to this pilot and cannot relax a fence or a collision constraint.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np

from ..instructions import CuePilot, local_support
from ..model import Land
from .consensus3d import associate
from .cue_geometry import geometry_gate
from .ground_pair import project
from .rig_pair import CROPS, CausalRig, to_body

MODES = ("front", "down", "pair", "dense", "hybrid", "repeat")
EYES = {"front": (0,), "down": (1,)}
THRESHOLD = 0.015


@dataclass(frozen=True)
class Evidence:
    camera: int
    cell: np.ndarray
    pixel: np.ndarray
    probability: np.ndarray
    quality: np.ndarray
    box: np.ndarray
    box_id: np.ndarray
    body: np.ndarray
    world: np.ndarray
    z: np.ndarray

    def index(self, k):
        j = int(np.searchsorted(self.cell, k))
        return j if j < len(self.cell) and self.cell[j] == k else None

    def proof(self, k, boxes, i=None):
        if i is None:
            i = self.index(k)
        if i is None:
            return None
        b = int(self.box_id[i])
        item = boxes[self.camera][b] if b >= 0 else None
        return dict(
            camera=CROPS[self.camera],
            pixel=self.pixel[i].tolist(),
            cell=int(k),
            image=float(self.probability[i]),
            weight=float(self.quality[i]),
            optical_z=float(self.z[i]),
            body=self.body[i].tolist(),
            world=self.world[i].tolist(),
            box_weight=float(self.box[i]),
            box_index=b,
            word=item.word if item else None,
            conf=item.score if item else None,
            xyxy=item.xyxy if item else None,
        )


def pool(rays, mode, active=None):
    """Retain the most trustworthy ray for each view and column, never a box centroid."""
    b = rays.box if mode != "dense" else np.zeros_like(rays.box)
    link = np.where(b > 0, rays.box_id, -1)
    priority = (0.12 + 0.88 * rays.image_prob) * rays.quality
    supported = (b >= THRESHOLD) & (rays.image_prob >= 0.12) & (rays.quality >= 0.24)
    priority += 0.8 * supported + 0.27 * np.minimum(1, b / 0.1)
    # Stable, deterministic winner per flat column id.
    if active is None:
        order = np.lexsort((-priority, rays.cell))
        chosen = order[np.flatnonzero(np.diff(rays.cell[order], prepend=-1))]
    else:
        # Preserve alternative surfaces at a finer scale than the xy grid.
        bank = active.flat[rays.cell] & (rays.quality >= 0.24) & (rays.image_prob >= 0.12)
        keep = np.flatnonzero(bank)
        sub = np.floor(rays.world[keep] / 1.5).astype(np.int64)
        keys = (
            (rays.cell[keep].astype(np.int64) << 39)
            + ((sub[:, 2] + 2048) << 26)
            + (sub[:, 1] << 13)
            + sub[:, 0]
        )
        order = np.lexsort((-priority[keep], keys))
        chosen = keep[order[np.flatnonzero(np.diff(keys[order], prepend=-1))]]
    return Evidence(
        rays.camera,
        rays.cell[chosen],
        rays.pixel[chosen],
        rays.image_prob[chosen],
        rays.quality[chosen],
        b[chosen],
        link[chosen],
        rays.body[chosen],
        rays.world[chosen],
        rays.mixed_z[chosen],
    )


@dataclass(frozen=True)
class Tick:
    time: float
    state: object
    eligible: np.ndarray
    rank: np.ndarray
    probability: np.ndarray
    support: np.ndarray
    visual: np.ndarray
    base: np.ndarray
    matched: np.ndarray
    projections: tuple
    boxes: tuple
    bank: tuple

    def proof(self, k):
        return dict(
            time=self.time,
            pose=dict(
                position=self.state.position,
                yaw=self.state.yaw,
                pitch=self.state.pitch,
                roll=self.state.roll,
            ),
            cell=int(k),
            score=float(self.probability.flat[k]),
            support=float(self.support.flat[k]),
            bev=float(self.base.flat[k]),
            image=float(self.visual.flat[k]),
            box=float(self.matched.flat[k]),
            observations=[
                item for e in self.projections if (item := e.proof(k, self.boxes)) is not None
            ],
        )


def assess(grid, kind, state, t, pred, boxes, clouds, mode):
    """Convert per-camera rays to a probability surface for the current shutter only."""
    frame = pred.columns.observation(grid)
    summary = tuple(pool(c, mode) for c in clouds)
    p = frame.semantic[..., kind]
    mass = np.zeros(grid.shape, np.float32)
    weight = mass.copy()
    matched = mass.copy()
    quality = mass.copy()
    for e in summary:
        k = e.cell
        weight.flat[k] += e.quality
        mass.flat[k] += e.quality * e.probability
        quality.flat[k] = np.maximum(quality.flat[k], e.quality)
        usable = (e.probability >= 0.12) & (e.quality >= 0.24)
        matched.flat[k] = np.maximum(matched.flat[k], np.where(usable, e.box, 0))
    visual = mass / weight.clip(0.0001)
    active = weight > 0
    response = np.where(active, 0.46 * visual + 0.54 * p, p)
    # Boxes add evidence only where the live semantic head already sees the class.
    gain = 0.23 * np.minimum(1.0, matched / 0.12) * np.minimum(1.0, response / 0.4)
    prob = response + gain * (1.0 - response)
    support = local_support(prob)
    x, y = grid.axes()
    dx = x[None] - state.position[0]
    dy = y[:, None] - state.position[1]
    a = np.cos(state.yaw)
    b = np.sin(state.yaw)
    along = dx * a + dy * b
    lateral = abs(dx * b - dy * a)
    ahead = (along >= 0) & (along <= 175.0) & (lateral <= np.minimum(85.0, 0.80 * along + 20.0))
    inside = frame.visible & (frame.posterior.count >= 2) & ahead & (quality >= 0.25)
    high = kind in (Land.BUILDING, Land.TREE)
    water = kind == Land.WATER
    gate = (prob >= (0.60 if high else 0.36 if water else 0.42)) & (
        support >= (0.32 if high else 0.22)
    )
    ok = geometry_gate(kind, frame, prob, support, gate)
    eligible = inside & ok & (visual >= (0.23 if high else 0.095 if water else 0.15))
    if mode == "repeat":
        eligible &= matched >= THRESHOLD
    rank = (
        prob
        + 0.40 * support
        + 0.09 * quality
        - 0.0010 * along
        - 0.0023 * lateral
        + 0.11 * np.minimum(1, matched / 0.06)
    )
    bank = tuple(pool(c, mode, eligible) for c in clouds)
    return Tick(t, state, eligible, rank, prob, support, visual, p, matched, summary, boxes, bank)


class Matches:
    """One vote per pose. Oblique and nadir detections cannot impersonate time."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown association rule")
        self.mode = mode
        self.window = []
        self.confirmed = []

    def advance(self, tick):
        if self.window and tick.time <= self.window[-1].time:
            raise ValueError("camera time went backwards")
        self.window = [r for r in self.window if tick.time - r.time <= 5.0]
        # Separating every contributing pose (rather than just neighbours)
        # avoids counting the same hovering location twice after a reversal.
        if all(
            hypot(*(np.subtract(tick.state.position, r.state.position)[:2])) >= 3.0
            for r in self.window
        ):
            self.window.append(tick)
        self.confirmed = []
        if self.window[-1] is not tick:
            return 0, None
        mask = tick.eligible
        n = np.zeros(mask.shape, np.int16)
        peak = np.zeros(mask.shape, np.float32)
        for r in self.window:
            n += r.eligible
            peak = np.maximum(peak, np.where(r.eligible, r.matched, 0.0))
        valid = mask.copy()
        if self.mode in ("front", "down", "pair", "repeat"):
            valid &= peak >= THRESHOLD
        count = min(3, int(n[valid].max(initial=0)))
        if count == 0:
            return 0, None
        rank = tick.rank + 0.16 * np.minimum(1.0, peak / 0.1)
        if count == 3:
            shortlist = np.flatnonzero(valid & (n >= count))
            order = np.argsort(-rank.flat[shortlist], kind="stable")
            for entry in shortlist[order[:16]]:
                evidence = associate(self.window, int(entry), self.mode, THRESHOLD)
                if evidence:
                    self.confirmed = evidence
                    return 3, int(entry)
            count = 2
        k = int(np.argmax(np.where(valid & (n >= count), rank, -np.inf)))
        return count, k

    def proof(self, k):
        return self.confirmed or [r.proof(k) for r in self.window if r.eligible.flat[k]]


def fuse(proof, state):
    """Average after ego-motion compensation, capping total influence per pose."""
    sample = []
    weights = []
    for row in proof:
        pts = row["observations"]
        w = np.array(
            [
                o["weight"] * (0.05 + o["image"]) * (1 + min(1.0, o["box_weight"] / 0.08))
                for o in pts
            ]
        )
        sample.append(np.average([o["world"] for o in pts], axis=0, weights=w))
        weights.append(max(w))
    # Downweight other vertical strata, e.g. two windows on one building.
    sample = np.asarray(sample)
    deviation = np.linalg.norm(sample - np.median(sample, axis=0), axis=1)
    weights = weights / np.maximum(1.0, deviation / 3.0)
    point = np.average(sample, axis=0, weights=weights)
    return point, to_body(state, point)


class PairedPilot(CuePilot):
    def __init__(self, *args, model, detector, mode, head=None, record=None):
        super().__init__(*args, turn_preview=True)
        self.mode = mode
        self.enabled = EYES.get(mode, (0, 1))
        self.secondary = (
            CausalRig(model, self.grid, self.enabled) if len(self.enabled) == 1 else None
        )
        self.detector = detector
        self.head = head
        self.record = record
        self.matches = Matches(mode)
        self.trace = []
        self.confirmation = []
        self.buffer_bytes = 0

    def paired(self, state, t, packet, common):
        # A shared binocular safety controller preserves the exact scan path.
        # Recognition controls drop the other camera before encoding the view
        # and before writing any appearance evidence to the private cue BEV.
        pred = self.secondary.update(state, t, packet) if self.secondary else common
        boxes = self.detector(packet.rgb) if self.mode != "dense" else ([], [])
        boxes = tuple(b if i in self.enabled else [] for i, b in enumerate(boxes))
        self.box_count = sum(len(b) for b in boxes)
        self.checked += 1
        if self.head:
            result = self.head(self.grid, state, packet, pred)
            image = result.image
            options = dict(scan=result.scan, uncertainty=result.uncertainty)
        else:
            image = pred
            options = {}
        clouds = project(self.grid, state, image, boxes, self.order.cue, **options)
        tick = assess(self.grid, self.order.cue, state, t, image, boxes, clouds, self.mode)
        self.hits, k = self.matches.advance(tick)
        self.trace.append(
            dict(
                t=t,
                eligible=int(tick.eligible.sum()),
                matched=int((tick.eligible & (tick.matched >= THRESHOLD)).sum()),
                count=self.hits,
                cell=k,
                proposals=[len(b) for b in boxes],
            )
        )
        self.updated += self.trace[-1]["matched"]
        self.buffer_bytes = sum(
            a.nbytes
            for r in self.matches.window
            for obj in (r, *r.projections, *r.bank)
            for a in vars(obj).values()
            if isinstance(a, np.ndarray)
        )
        if self.secondary:
            self.buffer_bytes += self.secondary.history.nbytes
        self.candidate = None
        if k is not None and self.hits >= self.minimum_votes:
            evidence = self.matches.proof(k)
            point, body = fuse(evidence, state)
            peak = max(e["box"] for e in evidence)
            cameras = sorted(
                {
                    o["camera"]
                    for e in evidence
                    for o in e["observations"]
                    if o["box_weight"] >= THRESHOLD
                }
            )
            self.candidate = dict(
                point=tuple(point),
                body=tuple(body),
                cell=k,
                score=float(tick.probability.flat[k]),
                box=float(evidence[-1]["box"]),
                peak_box=peak,
                base=float(tick.base.flat[k]),
                support=float(tick.support.flat[k]),
                cue=self.order.cue.name.lower(),
                votes=len(evidence),
                box_views=cameras,
                source="rig+range+YOLO" if peak >= THRESHOLD else "rig+range",
            )
            if self.hits >= self.minimum_votes:
                self.confirmation = evidence
        if self.record:
            self.record(tick, pred, image, clouds, self)
