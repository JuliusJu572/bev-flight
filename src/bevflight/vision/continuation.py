"""Local corridor forecasts from the measured semantic lattice only.

A line can briefly lower the cost of a continuation outside the visible
footprint. The prior is rebuilt from direct observations at every planning
event. It never updates occupancy, visibility, range or a hard constraint.
"""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np

from ..costs import shift
from .chart import CorridorGuide, LinkCost, Ribbon, _band


def projection(evidence, known, cell):
    """Extend short, collinear sequences for at most 60 m.

    Use the least convincing of four spatial samples. All four must
    originate in an observed cell. No inferred value can start a new line.
    Max instead of sum limits correlated votes from nearly parallel lines.
    """
    import cv2

    if cell != 5 or known.dtype != bool or known.shape != evidence.shape or known.ndim != 2:
        raise ValueError("requires a 5 m measured grid")
    p = np.where(known, evidence, 0).astype(np.float32)
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("invalid measured probability")
    # One-cell transverse tolerance allows a gently curving centre line.
    dense = cv2.dilate(p, np.ones((3, 3), np.uint8))
    pred = np.zeros_like(p)
    for i in range(16):
        dx, dy = cos(i * pi / 8), sin(i * pi / 8)
        seed = p.copy()
        for radius in (2, 4, 6):
            earlier = shift(dense, round(-dx * radius), round(-dy * radius), fill=0)
            np.minimum(seed, earlier, out=seed)
        for r in range(1, 13):
            a, b = round(dx * r), round(dy * r)
            if a * a + b * b > 144:
                continue
            vote = shift(seed, -a, -b, fill=0)
            np.maximum(pred, (1.0 - r / 15) * vote, out=pred)
    # Do not extend through contradiction into nearby measured cells.
    pred[known] = 0
    return pred


def guidance(known, observations, rule, cell, *, extrapolate=True):
    """A soft planning score in [0,1]. It is not a class estimate."""
    p = np.where(known, observations, 0.0).astype(np.float32)
    band = _band(p, rule.buffer, cell)
    # Connected corridors frequently have a dim edge. The routing score
    # is discounted with distance and does not convert it to a label.
    strength = np.minimum(1.0, 1.14 * band)
    if extrapolate:
        lines = projection(p, known, cell)
        guess = _band(lines, rule.buffer, cell)
    else:
        guess = 0.0
    return np.where(known, strength, np.maximum(band, 0.595 + 0.17 * guess))


class ContinuationGuide(CorridorGuide):
    """Apply directional evidence only to the 2-D cost supplied to local A*."""

    def __init__(self, grid, rule, *, extrapolate=True, inertia=True):
        super().__init__(grid, rule, cost=LinkCost(oblique=True))
        if rule.effect != "follow" or not rule.weight:
            raise ValueError("a positive follow rule is required")
        self.extrapolate = extrapolate
        self.inertia = inertia
        self.calls = 0

    def prices(self, m, state, goal, speed):
        g, rule = self.grid, self.rule
        if m.grid != g:
            raise ValueError("mismatched local frame")
        strength = guidance(
            m.known & ~m.approx,
            m.probs[..., int(rule.kind)],
            rule,
            g.cell,
            extrapolate=self.extrapolate,
        )
        prev = self.ribbon if tuple(goal) == self.goal else None
        x, y = g.index(*state.position[:2])
        if self.inertia and prev is not None and prev.distance[y, x] < 20:
            # A brief preference for a still-supported branch. It fades
            # over the first 75 m and vanishes at a change of goal.
            d = prev.progress - prev.progress[y, x]
            window = np.maximum(0.0, 1 - d / 75) * (d >= 0)
            strength += (0.08 * strength * window) / (1 + (prev.distance / 10) ** 2)
        strength = np.minimum(strength, 1.0)
        r = self.ribbon = Ribbon.build(
            g, state.position, goal, strength, cost=self.cost, yaw=state.yaw
        )
        self.goal = tuple(goal)
        self.calls += 1
        advance = r.progress - r.progress[y, x]
        wanted = min(165.0, max(0.0, r.length - r.progress[y, x]))
        # The guide gets stricter across the ribbon only when the local
        # corridor has evidence. Rule.buffer remains the physical tolerance.
        offset = np.maximum(0.0, r.distance - 0.5 * rule.buffer)
        across = offset**2 / (offset**2 + 10.0**2)
        track = rule.weight * (speed / 8.0) ** 0.75 * (3.1 * across + 2.25 * r.weakness**1.5)
        terminal = (
            22 * across
            + 0.32 * offset
            + 0.26 * np.maximum(0.0, wanted - advance)
            + 0.34 * np.maximum(0.0, -advance)
        )
        return track, terminal
