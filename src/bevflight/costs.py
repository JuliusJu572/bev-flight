"""From a 2.5D map to a transient height-indexed cost field."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, hypot, inf, isfinite

import numpy as np

from .comfort import Comfort
from .geometry import Envelope, crossed_cells
from .mapping import WorldMap
from .mission import Mission
from .model import EPS, Land, Limits

# Heading 0 = east. Up/down-only actions preserve the incoming heading.
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@dataclass(frozen=True)
class Weights:
    """All costs are non-negative. The final objective is in seconds-equivalent."""

    comfort: float = 0.45
    scales: Comfort = field(default_factory=Comfort)
    turn: float = 0.22  # per squared 45-degree change
    vertical: float = 0.045  # per metre of absolute vertical displacement
    proximity: float = 1.8  # relative surcharge on duration at zero distance
    influence: float = 15.0  # metres
    unknown: float = 0.045  # per metre on an unobserved straight continuation
    semantic: dict[Land, float] = field(
        default_factory=lambda: {Land.TREE: 0.06, Land.TOWER: 0.10}
    )
    forbidden: tuple[Land, ...] = ()

    def __post_init__(self):
        terms = (
            self.comfort,
            self.turn,
            self.vertical,
            self.proximity,
            self.unknown,
            *self.semantic.values(),
        )
        if (
            not all(isfinite(x) and x >= 0 for x in terms)
            or not isfinite(self.influence)
            or self.influence <= 0
        ):
            raise ValueError("costs must be finite and non-negative, influence must be positive")
        for k in (*self.semantic, *self.forbidden):
            Land(k)


def shift(a: np.ndarray, dx: int, dy: int, fill: float = inf) -> np.ndarray:
    """At [y,x] return input[y+dy,x+dx], without wrapping the map."""
    h, w = a.shape
    b = np.full_like(a, fill)
    if abs(dx) >= w or abs(dy) >= h:
        return b
    b[max(-dy, 0) : h - max(dy, 0), max(-dx, 0) : w - max(dx, 0)] = a[
        max(dy, 0) : h - max(-dy, 0), max(dx, 0) : w - max(-dx, 0)
    ]
    return b


def distance_field(m: WorldMap, levels: np.ndarray, influence: float) -> np.ndarray:
    """Euclidean distance from a lattice centre to the nearest observed solid.

    A solid fills a square column up to its top. Distances beyond the support
    of the penalty are clipped. A maximum over all columns in a distance ring
    reduces the number of 3D operations.
    """
    cell = m.grid.cell
    n = ceil(influence / cell + 0.5)
    rings: dict[float, list[tuple[int, int]]] = {}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            d2 = cell**2 * (max(abs(i) - 0.5, 0) ** 2 + max(abs(j) - 0.5, 0) ** 2)
            if d2 < influence**2:
                rings.setdefault(d2, []).append((i, j))
    top = np.where(m.known, m.top, -inf)
    best = np.full((len(levels), *m.grid.shape), float(influence) ** 2)
    for d2, offsets in rings.items():
        roof = np.maximum.reduce([shift(top, i, j, -inf) for i, j in offsets])
        vertical = np.maximum(levels[:, None, None] - roof, 0)
        np.minimum(best, d2 + vertical**2, out=best)
    return np.sqrt(best)


@dataclass(frozen=True)
class Move:
    dx: int
    dy: int
    dk: int
    heading: int | None
    duration: float
    minimum: np.ndarray


class CostVolume:
    """Precompute exact swept-segment minimum heights for each motion primitive."""

    def __init__(
        self,
        m: WorldMap,
        limits: Limits,
        weights: Weights | None = None,
        mission: Mission | None = None,
    ):
        self.grid = g = m.grid
        self.limits = limits
        self.weights = w = weights or Weights()
        self.speed = limits.target if w.comfort else limits.cruise
        mission = mission or Mission()
        self.z = limits.levels
        # An unlabelled cell with a measured free-space bound has limited
        # geometric support. Never assign a fabricated semantic label to it.
        self.surface = m.known
        self.known = self.surface | np.isfinite(m.free_above)
        self.task = mission.field(g, m.labels, m.known, probs=m.probs, approx=m.approx)
        # A free ray cannot confirm a semantic overflight restriction.
        if w.forbidden or any(r.effect == "exclude" for r in mission.rules):
            self.known = self.surface.copy()
        self.excluded = self.task.blocked | np.isin(m.labels, [int(t) for t in w.forbidden])
        mask = self.known & ~self.excluded
        roof = np.where(self.surface, m.top, m.free_above)
        required = np.where(mask, roof + limits.clearance, inf)
        self.envelope = Envelope(g, required, limits)
        distance = distance_field(m, self.z, w.influence)
        semantic = np.zeros(g.shape)
        for cls, weight in w.semantic.items():
            semantic += weight * m.probs[:, :, int(cls)]
        self.extra = w.proximity * (1 - distance / w.influence) ** 2 + semantic
        self.extra += self.task.cost
        self.extra += (~self.surface) * w.unknown * self.speed
        self.floor = self.edge_floor(0, 0, 0)
        self.free = self.z[:, None, None] + EPS >= self.floor
        self.moves = []
        for h, (dx, dy) in enumerate((*DIRECTIONS, (0, 0))):
            for dk in (0, 1, -1):
                if dx == dy == dk == 0 or (dk != 0 and len(self.z) == 1):
                    continue
                t = self.travel_time(g.cell * hypot(dx, dy), dk * limits.dz)
                self.moves.append(
                    Move(dx, dy, dk, h if h < 8 else None, t, self.edge_floor(dx, dy, dk))
                )

    def travel_time(self, horizontal: float, dz: float) -> float:
        lim = self.limits
        return max(horizontal / self.speed, dz / lim.climb, -dz / lim.descend)

    def edge_floor(self, dx: int, dy: int, dk: int) -> np.ndarray:
        """A legal edge needs start z >= max(required - dz * critical fraction)."""
        g = self.grid
        dz = dk * self.limits.dz
        lower = np.full(g.shape, -inf)
        cells = crossed_cells(g, g.centre(0, 0), g.centre(dx, dy), self.limits.radius)
        for x, y, enter, leave in cells:
            critical = enter if dz >= 0 else leave
            np.maximum(lower, shift(self.envelope.required, x, y) - critical * dz, out=lower)
        return lower
