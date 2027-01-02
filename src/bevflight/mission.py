"""Structured mission rules, independent of any future grounding model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil, exp, hypot, isfinite
from pathlib import Path

import numpy as np

from .model import Grid, Land


def footprint_distance(mask: np.ndarray, cell: float) -> np.ndarray:
    """Exact planar distances from cell centres to a union of closed squares.

    Solve along x and then y. The half-cell offset matters near a building.
    This simple implementation is intended for local, moderately sized grids.
    """
    h, w = mask.shape
    if not mask.any():
        return np.full(mask.shape, np.inf)
    # Horizontal distance to the nearest occupied interval in each row.
    # Evaluate only nonempty rows of the y envelope, with a bounded scratch
    # buffer instead of materialising [height,height,width] in one go.
    active = np.flatnonzero(mask.any(axis=1))
    occupied = mask[active]
    x = np.arange(w, dtype=float)
    left = np.maximum.accumulate(np.where(occupied, x, -np.inf), axis=1)
    right = np.minimum.accumulate(np.where(occupied, x, np.inf)[:, ::-1], axis=1)[:, ::-1]
    cost = np.maximum(0.0, np.minimum(x - left, right - x) - 0.5) ** 2
    result = np.empty(mask.shape)
    block = max(1, (4 * 1024 * 1024) // max(1, cost.nbytes))
    for i in range(0, h, block):
        y = np.arange(i, min(h, i + block))
        row = np.maximum(0.0, abs(y[:, None] - active) - 0.5) ** 2
        result[i : i + block] = np.min(row[:, :, None] + cost[None], axis=1)
    return cell * np.sqrt(result)


def corridor_prior(grid: Grid, position, p: np.ndarray, buffer: float) -> np.ndarray:
    """Soft, local continuation of an elongated patch. Never write to memory.

    Fit the local axis with probability-weighted PCA. An isotropic patch,
    a distant object or very little support all yield a near-zero prior.
    Only attenuate the corresponding soft preference for a short distance.
    """
    x, y = grid.axes()
    dx = x[None, :] - position[0]
    dy = y[:, None] - position[1]
    d2 = dx**2 + dy**2
    w = np.where(d2 <= 55**2, p.astype(float) ** 2, 0)
    total = w.sum()
    if total < 1e-5:
        return np.zeros(grid.shape)
    w /= total
    mx = (w * dx).sum()
    my = (w * dy).sum()
    a, b = dx - mx, dy - my
    cross = (w * a * b).sum()
    values, vectors = np.linalg.eigh([[(w * a * a).sum(), cross], [cross, (w * b * b).sum()]])
    short, long = np.maximum(values, 0.0)
    u, v = vectors[:, 1]
    width = abs(mx * v - my * u)
    support = (
        min(1.0, total / 16.0)
        * min(1.0, long / 140.0)
        * max(0, min(1.0, (long / (short + 1) - 1.0) / 0.75))
    )
    strength = 0.75 * support * np.exp(-((max(0.0, width - 10) / 18) ** 2))
    lateral = np.maximum(0.0, np.abs(a * v - b * u) - buffer)
    horizon = (np.maximum(np.sqrt(d2) - 30.0, 0) / 115.0) ** 2
    return strength * np.exp(-horizon - (lateral / 15.0) ** 2)


def corridor_support(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return supported and local evidence, with no feedback into the map.

    A and C must be collinear on opposite sides of B. Conservative support
    uses their weaker probability, attenuated with distance. There is one
    pass over measured data only. New inferences cannot seed other gaps.
    """
    h, w = p.shape
    data = np.pad(p, 3)
    bridge = np.zeros_like(p)
    for r in (1, 2, 3):
        for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
            i, j = 3 + r * a, 3 + r * b
            opposite = data[6 - i : 6 - i + h, 6 - j : 6 - j + w]
            support = np.minimum(data[i : i + h, j : j + w], opposite)
            np.maximum(bridge, support * (0.68 / r**0.5), out=bridge)
    supported = p + (1 - p) * bridge
    pad = np.pad(supported, 1)
    local = sum(pad[i : i + h, j : j + w] for i in range(3) for j in range(3)) / 9
    return supported, local


@dataclass(frozen=True)
class Rule:
    """A semantic corridor, a soft stand-off, or a hard overflight ban."""

    kind: Land
    effect: str
    weight: float = 1.0
    scale: float = 10.0
    buffer: float | None = None

    def __post_init__(self):
        if self.buffer is None:
            object.__setattr__(self, "buffer", 10.0 if self.effect == "follow" else 0.0)
        if self.effect not in ("follow", "avoid", "exclude"):
            raise ValueError("effect must be follow, avoid or exclude")
        if (
            not all(isfinite(v) and v >= 0 for v in (self.weight, self.scale, self.buffer))
            or self.scale == 0
        ):
            raise ValueError("rule needs nonnegative weight/buffer and positive scale")

    def probability_cost(self, p: np.ndarray, cell: float, *, topology: bool = True) -> np.ndarray:
        """Strongest probability-weighted influence, not independent event union.

        A nearby uncertain classification contributes gradually. Highly correlated
        neighbouring cells cannot artificially multiply a single object's risk.
        Kernel support ends at four scales beyond the physical buffer.
        """
        if self.effect == "follow" and topology:
            # A weak reading at B still lowers local cost even if a nearby
            # strong reading already wins the max. Correlated pixels do not
            # stack up as independent chances. This also discounts speckles.
            supported, local = corridor_support(p)
            p = 0.66 * supported + 0.34 * local
        n = ceil((self.buffer + 4 * self.scale) / cell + 0.5)
        height, width = p.shape
        influence = np.zeros_like(p, dtype=np.float32)
        for dy in range(-min(n, height - 1), min(n, height - 1) + 1):
            for dx in range(-min(n, width - 1), min(n, width - 1) + 1):
                d = cell * hypot(max(abs(dx) - 0.5, 0.0), max(abs(dy) - 0.5, 0.0))
                x = max(0, d - self.buffer) / self.scale
                if x > 4:
                    continue
                factor = exp(-x * x if self.effect == "follow" else -x)
                a = slice(max(0, -dy), min(height, height - dy))
                b = slice(max(0, -dx), min(width, width - dx))
                src = p[a.start + dy : a.stop + dy, b.start + dx : b.stop + dx]
                np.maximum(influence[a, b], factor * src, out=influence[a, b])
        if self.effect == "follow" and topology:
            influence = 0.84 * influence + 0.12 * local + 0.04 * supported
            np.clip(influence, 0.0, 1.0, out=influence)
        return self.weight * ((1 - influence) if self.effect == "follow" else influence)

    def apply(self, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        blocked = np.zeros(d.shape, dtype=bool)
        excess = np.maximum(d - self.buffer, 0.0) / self.scale
        if self.effect == "follow":
            # A low-cost strip, then a rising penalty that saturates far away.
            return blocked, self.weight * (1 - np.exp(-(excess**2)))
        if self.effect == "exclude":
            blocked = d <= self.buffer
        return blocked, self.weight * np.exp(-excess)


@dataclass(frozen=True)
class Field:
    blocked: np.ndarray
    cost: np.ndarray
    distances: tuple[np.ndarray, ...]
    corridor: np.ndarray | None = None


@dataclass(frozen=True)
class Mission:
    rules: tuple[Rule, ...] = ()
    no_fly_boxes: tuple[tuple[float, float, float, float], ...] = ()
    roof_cells: tuple[int, ...] = ()  # surveyed restricted footprints, row-major

    def __post_init__(self):
        if any(type(i) is not int or i < 0 for i in self.roof_cells):
            raise ValueError("roof_cells must be non-negative grid indices")
        for box in self.no_fly_boxes:
            if len(box) != 4 or not all(map(isfinite, box)) or box[0] > box[2] or box[1] > box[3]:
                raise ValueError("no_fly_boxes use [xmin,ymin,xmax,ymax] in metres")

    @classmethod
    def parse(cls, spec: dict) -> Mission:
        extra = set(spec) - {"rules", "no_fly_boxes", "roof_cells"}
        if extra:
            raise ValueError(f"unknown mission fields: {sorted(extra)}")
        rules = []
        for row in spec.get("rules", []):
            item = dict(row)
            item["kind"] = Land[item["kind"].upper()]
            rules.append(Rule(**item))
        return cls(
            tuple(rules),
            tuple(tuple(box) for box in spec.get("no_fly_boxes", [])),
            tuple(spec.get("roof_cells", ())),
        )

    @classmethod
    def read(cls, path: Path | str) -> Mission:
        return cls.parse(json.loads(Path(path).read_text(encoding="utf8")))

    def field(
        self,
        g: Grid,
        labels: np.ndarray,
        known: np.ndarray,
        *,
        probs=None,
        approx=None,
        class_bits=None,
        probabilistic=False,
        topology=True,
        observer_position=None,
        cost_only=False,
    ) -> Field:
        """Semantic rules use measured evidence. Explicit airspace boxes are given."""
        blocked = self.geofences(g)
        cost = np.zeros(g.shape)
        distances = []
        corridor = None
        for rule in self.rules:
            source = known & (labels == rule.kind)
            if rule.kind == Land.BUILDING and self.roof_cells:
                source.flat[list(self.roof_cells)] = True
            if rule.effect == "exclude" and probs is not None and approx is not None:
                # If a legacy map lacks class bits, preserve its conservative check.
                occupied = probs[:, :, int(rule.kind)] > 0
                if class_bits is not None:
                    bit = np.uint32(1 << int(rule.kind))
                    occupied = np.where(class_bits != 0, (class_bits & bit) != 0, occupied)
                source |= approx & occupied
            use_probabilities = probabilistic and probs is not None
            if not (cost_only and use_probabilities and rule.effect != "exclude"):
                d = footprint_distance(source, g.cell)
                distances.append(d)
                hard, soft = rule.apply(d)
                blocked |= hard
            if use_probabilities:
                evidence = np.where(known, probs[..., int(rule.kind)], 0.0)
                if rule.kind == Land.BUILDING and self.roof_cells:
                    evidence.flat[list(self.roof_cells)] = 1.0
                component = rule.probability_cost(evidence, g.cell, topology=topology)
                if topology and rule.effect == "follow" and observer_position is not None:
                    # Directional support discounts this preference only.
                    component = component * (
                        1.0 - corridor_prior(g, observer_position, evidence, rule.buffer)
                    )
            elif source.any():
                component = soft
            else:
                continue
            cost += component
            if rule.effect == "follow":
                corridor = component if corridor is None else corridor + component
        return Field(blocked, cost, tuple(distances), corridor)

    def geofences(self, g: Grid) -> np.ndarray:
        x, y = g.axes()
        blocked = np.zeros(g.shape, dtype=bool)
        if self.roof_cells:
            if max(self.roof_cells) >= blocked.size:
                raise ValueError("restricted roof outside grid")
            blocked.flat[list(self.roof_cells)] = True
        for x0, y0, x1, y1 in self.no_fly_boxes:
            half = g.cell / 2
            horizontal = (x + half >= x0) & (x - half <= x1)
            vertical = (y + half >= y0) & (y - half <= y1)
            blocked |= vertical[:, None] & horizontal[None, :]
        return blocked
