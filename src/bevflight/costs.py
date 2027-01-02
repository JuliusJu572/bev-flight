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
    proximity: float = 0.85  # relative surcharge on duration at zero distance
    influence: float = 5.0  # soft 3D dilation in metres
    unknown: float = 0.045  # per metre on an unobserved straight continuation
    semantic: dict[Land, float] = field(
        default_factory=lambda: {Land.TREE: 0.06, Land.TOWER: 0.10}
    )
    forbidden: tuple[Land, ...] = ()
    climb_lead: float = 0.0  # price a large climb postponed into unknown space
    detour_setback: float = 0.0  # provisional tails only, never enables a cell

    def __post_init__(self):
        terms = (
            self.comfort,
            self.turn,
            self.vertical,
            self.proximity,
            self.unknown,
            self.detour_setback,
            self.climb_lead,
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


def distance_field(
    m: WorldMap, levels: np.ndarray, influence: float, radius: float = 0.0
) -> np.ndarray:
    """Euclidean distance from a square footprint to the nearest observed solid.

    A solid fills a square column up to its top. Distances beyond the support
    of the penalty are clipped. A maximum over all columns in a distance ring
    reduces the number of 3D operations.
    """
    cell = m.grid.cell
    n = ceil((influence + radius) / cell + 0.5)
    rings: dict[float, list[tuple[int, int]]] = {}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            dx = max((abs(i) - 0.5) * cell - radius, 0.0)
            dy = max((abs(j) - 0.5) * cell - radius, 0.0)
            d2 = dx * dx + dy * dy
            if d2 < influence**2:
                rings.setdefault(d2, []).append((i, j))
    top = np.where(m.known, m.top, -inf)
    best = np.full((len(levels), *m.grid.shape), float(influence) ** 2)
    for d2, offsets in rings.items():
        roof = np.maximum.reduce([shift(top, i, j, -inf) for i, j in offsets])
        vertical = np.maximum(levels[:, None, None] - roof, 0)
        np.minimum(best, d2 + vertical**2, out=best)
    return np.sqrt(best)


def point_distances(grid, top, positions, *, radius, span):
    """3D point-to-solid distances for off-centre poses, clipped to the risk band.

    This diagnostic is evaluated after flight at the simulation clock. Contact
    itself is checked along whole swept segments by geometry.min_gap.
    """
    p = np.asarray(positions, dtype=float)
    x, y, z = p.T
    half = grid.cell / 2 + radius
    cx = np.floor((x - grid.x0) / grid.cell + 0.5).astype(int)
    cy = np.floor((y - grid.y0) / grid.cell + 0.5).astype(int)
    best = np.full(len(p), float(span) ** 2)
    n = ceil((span + radius) / grid.cell + 1)
    for i in range(-n, n + 1):
        tx = cx + i
        dx = np.maximum(0.0, np.abs(grid.x0 + grid.cell * tx - x) - half)
        for j in range(-n, n + 1):
            ty = cy + j
            ok = (tx >= 0) & (tx < grid.width) & (ty >= 0) & (ty < grid.height)
            dy = np.maximum(0.0, np.abs(grid.y0 + grid.cell * ty - y) - half)
            dz = np.maximum(0.0, z[ok] - top[ty[ok], tx[ok]])
            d2 = dx[ok] ** 2 + dy[ok] ** 2 + dz**2
            best[ok] = np.minimum(best[ok], d2)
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
        extra_exclusion: np.ndarray | None = None,
        *,
        defer_soft: bool = False,
        topology: bool = True,
        observer_position=None,
    ):
        self.grid = g = m.grid
        self.topology = topology
        self.observer_position = observer_position
        self.limits = limits
        self.weights = w = weights or Weights()
        self.speed = limits.target if w.comfort else limits.cruise
        mission = mission or Mission()
        self.follow_weight = sum(rule.weight for rule in mission.rules if rule.effect == "follow")
        self.z = limits.levels
        # An unlabelled cell with a measured free-space bound has limited
        # geometric support. Never assign a fabricated semantic label to it.
        self.surface = m.known
        self.known = self.surface | np.isfinite(m.free_above)
        self.task = None
        if not defer_soft or any(r.effect == "exclude" for r in mission.rules):
            self.task = mission.field(
                g,
                m.labels,
                m.known,
                probs=m.probs,
                approx=m.approx,
                class_bits=m.class_bits,
                probabilistic=m.count.any(),
                topology=topology,
                observer_position=observer_position,
            )
        blocked = self.task.blocked if self.task is not None else mission.geofences(g)
        # A free ray cannot confirm a semantic overflight restriction.
        if w.forbidden or any(r.effect == "exclude" for r in mission.rules):
            self.known = self.surface.copy()
        self.excluded = blocked | np.isin(m.labels, [int(t) for t in w.forbidden])
        for kind in w.forbidden:
            self.excluded |= m.approx & ((m.class_bits & np.uint32(1 << int(kind))) != 0)
        if extra_exclusion is not None:
            self.excluded |= extra_exclusion
        mask = self.known & ~self.excluded
        roof = np.where(self.surface, m.top, m.free_above)
        # Exact contact is a collision. Two numerical tolerances keep touching
        # edges out of inclusive floating-point comparisons. In public city
        # tasks the physical surface remains the only geometric barrier.
        offset = limits.clearance if limits.clearance > 0 else 2 * EPS
        required = np.where(mask, roof + offset, inf)
        self.envelope = Envelope(g, required, limits)
        self._deferred = (mission, m)
        if not defer_soft:
            self.prepare()

    def prepare(self):
        """Compute soft costs and primitives only if a new route is needed."""
        if self._deferred is None:
            return
        mission, m = self._deferred
        g, w, limits = self.grid, self.weights, self.limits
        if self.task is None:
            self.task = mission.field(
                g,
                m.labels,
                m.known,
                probs=m.probs,
                approx=m.approx,
                class_bits=m.class_bits,
                probabilistic=m.count.any(),
                cost_only=True,
                topology=self.topology,
                observer_position=self.observer_position,
            )
        self._deferred = None
        radius = 0.0 if limits.clearance > 0 else limits.radius
        distance = distance_field(m, self.z, w.influence, radius)
        semantic = np.zeros(g.shape)
        for cls, weight in w.semantic.items():
            semantic += weight * m.probs[:, :, int(cls)]
        self.extra = w.proximity * (1 - distance / w.influence) ** 2 + semantic
        self.extra += self.task.cost
        if m.count.any():
            # Price height disagreement most strongly near the surface.
            # This never relaxes the independent upper envelope.
            uncertainty = m.sigma / np.sqrt(np.maximum(m.count, 1))
            self.extra += 0.25 * uncertainty * (1 - distance / w.influence) ** 2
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

    def lateral_risk(self, reach_cells: int = 4) -> np.ndarray:
        """Penalize corners with little room to brake when ascent is prohibited."""
        if reach_cells < 1:
            raise ValueError("reach_cells must be positive")
        if self.limits.clearance == 0:
            reach_cells = min(reach_cells, max(1, ceil(self.weights.influence / self.grid.cell)))
        blocked = self.surface & (self.envelope.required > self.z[-1])
        risk = np.zeros(self.grid.shape)
        for dx in range(-reach_cells, reach_cells + 1):
            for dy in range(-reach_cells, reach_cells + 1):
                d = (max(abs(dx) - 0.5, 0) ** 2 + max(abs(dy) - 0.5, 0) ** 2) ** 0.5
                if d < reach_cells:
                    penalty = (1 - d / reach_cells) ** 2
                    np.maximum(risk, shift(blocked, dx, dy, False) * penalty, out=risk)
        return risk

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
