"""Structured mission rules, independent of any future grounding model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from .model import Grid, Land


def footprint_distance(mask: np.ndarray, cell: float) -> np.ndarray:
    """Exact planar distances from cell centres to a union of closed squares.

    Solve along x and then y. The half-cell offset matters near a building.
    This simple implementation is intended for local, moderately sized grids.
    """
    h, w = mask.shape

    def distance_squared(length):
        q = np.arange(length)
        return np.maximum(np.abs(q[:, None] - q[None, :]) - 0.5, 0.0) ** 2

    if not mask.any():
        return np.full(mask.shape, np.inf)
    dx2 = distance_squared(w)
    dy2 = distance_squared(h)
    row_cost = np.where(mask[:, None, :], dx2[None, :, :], np.inf).min(2)
    return cell * np.sqrt((dy2[:, :, None] + row_cost[None, :, :]).min(1))


@dataclass(frozen=True)
class Rule:
    """A semantic corridor, a soft stand-off, or a hard overflight ban."""

    kind: Land
    effect: str
    weight: float = 1.0
    scale: float = 10.0
    buffer: float = 0.0

    def __post_init__(self):
        if self.effect not in ("follow", "avoid", "exclude"):
            raise ValueError("effect must be follow, avoid or exclude")
        if (
            not all(isfinite(v) and v >= 0 for v in (self.weight, self.scale, self.buffer))
            or self.scale == 0
        ):
            raise ValueError("rule needs nonnegative weight/buffer and positive scale")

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


@dataclass(frozen=True)
class Mission:
    rules: tuple[Rule, ...] = ()
    no_fly_boxes: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self):
        for box in self.no_fly_boxes:
            if len(box) != 4 or not all(map(isfinite, box)) or box[0] > box[2] or box[1] > box[3]:
                raise ValueError("no_fly_boxes use [xmin,ymin,xmax,ymax] in metres")

    @classmethod
    def parse(cls, spec: dict) -> Mission:
        extra = set(spec) - {"rules", "no_fly_boxes"}
        if extra:
            raise ValueError(f"unknown mission fields: {sorted(extra)}")
        rules = []
        for row in spec.get("rules", []):
            item = dict(row)
            item["kind"] = Land[item["kind"].upper()]
            rules.append(Rule(**item))
        return cls(tuple(rules), tuple(tuple(box) for box in spec.get("no_fly_boxes", [])))

    @classmethod
    def read(cls, path: Path | str) -> Mission:
        return cls.parse(json.loads(Path(path).read_text(encoding="utf8")))

    def field(
        self, g: Grid, labels: np.ndarray, known: np.ndarray, *, probs=None, approx=None
    ) -> Field:
        """Semantic rules use measured evidence. Explicit airspace boxes are given."""
        blocked = self.geofences(g)
        cost = np.zeros(g.shape)
        distances = []
        for rule in self.rules:
            source = known & (labels == rule.kind)
            if rule.effect == "exclude" and probs is not None and approx is not None:
                # A downsampled block may have lost a minority class in argmax.
                source |= approx & (probs[:, :, int(rule.kind)] > 0)
            d = footprint_distance(source, g.cell)
            distances.append(d)
            if source.any():
                hard, soft = rule.apply(d)
                blocked |= hard
                cost += soft
        return Field(blocked, cost, tuple(distances))

    def geofences(self, g: Grid) -> np.ndarray:
        x, y = g.axes()
        blocked = np.zeros(g.shape, dtype=bool)
        for x0, y0, x1, y1 in self.no_fly_boxes:
            half = g.cell / 2
            horizontal = (x + half >= x0) & (x - half <= x1)
            vertical = (y + half >= y0) & (y - half <= y1)
            blocked |= vertical[:, None] & horizontal[None, :]
        return blocked
