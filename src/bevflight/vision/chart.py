"""Optional, soft corridor guidance from the camera or an aerial RGB prior.

A chart has six calibrated byte probabilities per 5 m square. It contains
no surface, range, occupancy, route, goal or survey class IDs per location.
The guide can influence the cost of an edge. Only the local, swept 3-D
planner can admit an edge. Use of a chart is always explicit.
"""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import hypot
from pathlib import Path

import numpy as np

from ..costs import DIRECTIONS, shift
from ..mission import corridor_support
from ..planner import _dijkstra
from ..zurich import IDS, INDEX


class Chart:
    """Open only the forecast for the requested class and geographic crop."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.meta = json.loads((self.root / "tiles.json").read_text())
        if self.meta["class_ids"] != IDS.tolist() or self.meta["source"] != "aerial RGB alone":
            raise ValueError("wrong aerial prediction format")
        self.digest = hashlib.sha256((self.root / "tiles.json").read_bytes()).hexdigest()

    def _open(self, key, kind):
        if not re.fullmatch(r"[0-9]{4}-[0-9]{4}", key) or key not in self.meta["tiles"]:
            raise ValueError("missing aerial forecast tile")
        path = self.root / (key + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.meta["tiles"][key]["sha256"]:
            raise ValueError("aerial forecast mismatch")
        with np.load(path, allow_pickle=False) as f:
            p = f["prob"]
        if p.dtype != np.uint8 or p.shape != (200, 200, len(IDS)):
            raise ValueError("invalid prediction dimensions")
        scale = p.sum(axis=-1, dtype=np.float32)
        if abs(scale - 255.0).max() > 3.0:
            raise ValueError("invalid posterior mass")
        return p[..., INDEX[int(kind)]] / scale

    def probability(self, key, crop, kind):
        if int(kind) not in IDS:
            raise ValueError("unavailable aerial class")
        w, s, e, n = crop
        if key.endswith("+2"):
            from .mosaic import slices

            out = np.zeros(((n - s) // 5, (e - w) // 5), np.float32)
            for tile, src, dst in slices(key, crop):
                out[dst] = self._open(tile, kind)[src]
            return out
        if not (0 <= w < e <= 1000 and 0 <= s < n <= 1000 and not any(q % 5 for q in crop)):
            raise ValueError("invalid chart crop")
        return self._open(key, kind)[s // 5 : n // 5, w // 5 : e // 5].copy()


@dataclass(frozen=True)
class LinkCost:
    """Penalties for the soft 2-D guide, independent of 3-D safety checks.

    gap is the extra cost per metre in wholly unsupported terrain. turn_m
    is the cost (in equivalent metres) for one 45° heading step, squared.
    """

    gap: float = 19.0
    turn_m: float = 0.0
    oblique: bool = False

    def __post_init__(self):
        if not (0 <= self.gap <= 100 and 0 <= self.turn_m <= 100):
            raise ValueError("guide cost must be finite and between 0 and 100")


_DEFAULT = LinkCost()
_policy = ContextVar("corridor_link_cost", default=_DEFAULT)


@contextmanager
def link_costs(gap=19.0, turn_m=0.0, *, oblique=False):
    """Set the constructor default for one task, including nested replays.

    Each CorridorGuide snapshots a value. Changing context cannot change
    the objective of an already running guide.
    """
    reset = _policy.set(LinkCost(gap, turn_m, oblique))
    try:
        yield
    finally:
        _policy.reset(reset)


def _turn_path(unit, value, start, end, yaw, turn):
    """Exact heading-aware soft-chain A*. This is not the local flight path.

    The planar cost-to-go omits nonnegative heading costs. A straight
    heading therefore never costs more than an equally supported turn.
    Only visited directions are materialised. Costs are in grid units.
    """
    from heapq import heappop, heappush

    height, width = unit.shape

    def penalty(a, b):
        delta = (b - a + 4) % 8 - 4
        return turn * delta**2

    first = (*start, int(np.rint(yaw * (4 / np.pi))) % 8)
    queue = [(float(value[start[1], start[0]]), 0.0, first)]
    best = {first: 0.0}
    prev = {}
    steps = [(i, dx, dy, 0.5 * hypot(dx, dy)) for i, (dx, dy) in enumerate(DIRECTIONS)]
    angular = [[penalty(a, b) for b in range(8)] for a in range(8)]
    while queue:
        _, base, here = heappop(queue)
        if base != best.get(here):
            continue
        x, y, h = here
        if (x, y) == end:
            chain = [end]
            while here != first:
                here = prev[here]
                chain.append(here[:2])
            return np.array(chain[::-1], dtype=np.int32)
        weight = float(unit[y, x])
        for direction, dx, dy, scale in steps:
            xx, yy = x + dx, y + dy
            if not (0 <= xx < width and 0 <= yy < height):
                continue
            step = scale * (weight + float(unit[yy, xx]))
            cost = base + step + angular[h][direction]
            link = (xx, yy, direction)
            if cost < best.get(link, float("inf")):
                best[link] = cost
                prev[link] = here
                heappush(queue, (cost + float(value[yy, xx]), cost, link))
    raise ValueError("no corridor through finite costs")


def _path(unit, start, end, *, yaw=0.0, turn=0.0):
    """Symmetric 8-neighbour travel cost over a *soft* 2-D field.

    A chain of connected high probabilities can be preferable to cutting
    across an empty chord. The chain is an intent, never a flight plan.
    """
    height, width = unit.shape
    seeds = np.full((height, width), np.inf)
    seeds[end[1], end[0]] = 0.0
    moves = []
    for dx, dy in DIRECTIONS:
        cost = 0.5 * hypot(dx, dy) * (unit + shift(unit, dx, dy))
        moves.append((dx + width * dy, cost.ravel()))
    value = _dijkstra(seeds, moves)
    if turn:
        return _turn_path(unit, value, start, end, yaw, turn)
    path = [start]
    while path[-1] != end:
        x, y = path[-1]
        candidates = []
        for dx, dy in DIRECTIONS:
            xx, yy = x + dx, y + dy
            if 0 <= xx < width and 0 <= yy < height:
                step = 0.5 * hypot(dx, dy) * (unit[y, x] + unit[yy, xx])
                candidates.append((value[yy, xx] + step, xx, yy))
        _, a, b = min(candidates)
        if not value[b, a] < value[y, x]:
            raise ValueError("non-descending corridor")
        path.append((a, b))
    return np.array(path, dtype=np.int32)


def _band(p, buffer, cell):
    import cv2

    # A/B/C bridge and gentle cross-axis support before buffering.
    supported, local = corridor_support(p)
    estimate = 0.62 * supported + 0.38 * local
    r = max(1, int(np.ceil(buffer / cell)))
    i, j = np.mgrid[-r : r + 1, -r : r + 1]
    kernel = (i * i + j * j <= (buffer / cell + 0.5) ** 2).astype(np.uint8)
    peak = cv2.dilate(estimate, kernel)
    return np.minimum(1.0, 0.92 * peak + 0.08 * estimate)


@dataclass
class Ribbon:
    progress: np.ndarray
    distance: np.ndarray
    weakness: np.ndarray
    length: float
    points: np.ndarray

    @property
    def nbytes(self):
        return sum(
            arr.nbytes for arr in (self.progress, self.distance, self.weakness, self.points)
        )

    @classmethod
    def build(cls, grid, start, end, strength, *, cost=_DEFAULT, yaw=0.0):
        import cv2

        a = grid.index(*start[:2])
        b = grid.index(*end[:2])
        # Discount a plateau of well-supported cells. Keep a finite price
        # throughout, so a bridge, shadow or bad chart cannot create a wall.
        weak = np.maximum(0.0, 1.0 - strength / 0.76)
        unit = 1.0 + cost.gap * weak**1.6
        chain = _path(unit.astype(float), a, b, yaw=yaw, turn=cost.turn_m / grid.cell)
        marks = np.ones_like(strength, dtype=np.uint8)
        i, j = chain.T
        marks[j, i] = 0
        dist, label = cv2.distanceTransformWithLabels(
            marks, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        station = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1)) * grid.cell]
        lut = np.zeros(len(station) + 1, np.float32)
        lut[label[j, i]] = station
        points = np.array([grid.centre(u, v) for u, v in chain])
        return cls(
            lut[label], dist * grid.cell, weak.astype(np.float32), float(station[-1]), points
        )


class CorridorGuide:
    """Frozen preflight prediction, or a receding estimate from local evidence."""

    def __init__(self, grid, rule, posterior=None, *, cost=None):
        self.cost = _policy.get() if cost is None else cost
        if self.cost.oblique and posterior is not None:
            raise ValueError("the oblique-only policy cannot read an aerial prior")
        self.grid = grid
        self.rule = rule
        self.posterior = posterior
        self.ribbon = None
        self.goal = None
        if posterior is not None and (
            posterior.shape != grid.shape
            or not np.isfinite(posterior).all()
            or posterior.min() < 0
            or posterior.max() > 1
        ):
            raise ValueError("invalid guidance posterior")

    @property
    def nbytes(self):
        return (self.posterior.nbytes if self.posterior is not None else 0) + (
            self.ribbon.nbytes if self.ribbon else 0
        )

    def prices(self, m, state, goal, speed):
        g = self.grid
        rule = self.rule
        onboard = self.posterior is None
        if self.ribbon is None or tuple(goal) != self.goal or onboard:
            if onboard:
                p = np.where(m.known, m.probs[..., int(rule.kind)], 0.0).astype(np.float32)
            else:
                p = self.posterior
            strength = _band(p, rule.buffer, g.cell)
            if onboard:
                # The unobserved region is a neutral forecast, never marked
                # visible. This branch never opens a chart or consults a label.
                if self.cost.oblique:
                    # The optional verification camera has narrower coverage.
                    # Support is a routing score, not a posterior. A softer
                    # unknown tail limits detours to the edge of the footprint.
                    strength = np.where(
                        m.known, np.minimum(strength * 1.26, 1.0), np.maximum(0.57, strength)
                    )
                else:
                    strength = np.where(m.known, strength, np.maximum(0.38, strength))
            self.ribbon = Ribbon.build(
                g, state.position, goal, strength, cost=self.cost, yaw=state.yaw
            )
            self.goal = tuple(goal)
        r = self.ribbon
        x, y = g.index(*state.position[:2])
        s = r.progress[y, x]
        advance = r.progress - s
        ahead = min(max(0.0, r.length - s), 170.0)
        # Allow lateral freedom inside the band. Fade the elastic outer
        # price near a detour. All surface and geofence checks stay intact.
        deviation = np.maximum(0.0, r.distance - 5.0)
        across = deviation**2 / (deviation**2 + 13.0**2)
        strength = rule.weight * (0.92 if onboard and not self.cost.oblique else 1.6)
        track = (strength * (1.6 * across + 1.15 * r.weakness**1.5)) * (speed / 8.0) ** 0.75
        boundary = (
            16.0 * across
            + 0.24 * deviation
            + 0.23 * np.maximum(0.0, ahead - advance)
            + 0.34 * np.maximum(0.0, -advance)
        )
        return track, boundary
