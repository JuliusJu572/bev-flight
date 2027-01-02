"""Secondary support for low-confidence visual cues in static scenes.

A large uniform lawn, a roof and an avenue can each look like a road in a
small frame. Geometry supplements the visual evidence. No distance to an
evaluation label, feature centre or future pose enters these tests.
"""

from __future__ import annotations

import numpy as np

from ..costs import shift
from ..model import Land


def axial_evidence(p):
    """Pooled neighbour support along eight undirected 5 m lattice axes."""
    best = np.zeros_like(p)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (2, -1), (1, 2), (1, -2)):
        steps = 3 if max(abs(dx), abs(dy)) == 1 else 2
        sides = [
            sum(shift(p, sign * t * dx, sign * t * dy, 0.0) for t in range(1, steps + 1)) / steps
            for sign in (-1, 1)
        ]
        # A branch can end at an intersection. The opposite side still
        # needs some support for a strong response.
        np.maximum(best, 0.35 * (sides[0] + sides[1]) + 0.30 * np.minimum(*sides), out=best)
    return best


def geometry_gate(kind, frame, prob, support, base):
    import cv2

    if kind == Land.BUILDING or kind == Land.FIELD:
        return base
    z = np.asarray(frame.posterior.mean, np.float32)
    seen = frame.visible & (frame.posterior.count >= 2)
    low = np.where(seen, z, np.inf)
    high = np.where(seen, z, -np.inf)
    three = np.ones((3, 3), np.uint8)
    floor = cv2.erode(low, three)
    peak = cv2.dilate(high, three)
    if kind == Land.TREE:
        # A high probability on a uniformly flat patch may come from a
        # field. Use a surface change within a single neighbouring cell.
        rough = (z - floor >= 2.0) | (peak - z >= 4.0)
        return base & (rough | ((prob >= 0.93) & (support >= 0.80)))
    if kind == Land.ROAD:
        axial = axial_evidence(prob)
        # An avenue between tall rows of obstacles can be visible through
        # only a few cells. In a flat open area require more axial support.
        low_strip = (peak - z >= 4.0) & (z - floor < 1.5)
        street = low_strip & (axial >= 0.41) & (prob >= 0.45) & (support >= 0.30)
        return street | (base & ((axial >= 0.40) | ((prob >= 0.75) & (axial >= 0.24))))
    if kind == Land.WATER:
        # A partly shadowed river may rank behind tree or other. Accept
        # weak water evidence only on a low, locally level, supported patch.
        waterline = np.zeros_like(z)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if i == j == 0:
                    continue
                close = np.abs(shift(low, i, j) - z) <= 0.75
                waterline += close & (shift(prob, i, j, 0.0) >= 0.075)
        narrow = (z - floor < 0.75) & (waterline >= 2) & (prob >= 0.175) & (support >= 0.09)
        low_bank = (
            (z - floor < 0.6)
            & (peak - z >= 3.0)
            & (waterline >= 1)
            & (prob >= 0.24)
            & (support >= 0.075)
        )
        # A branch can run under trees. The next visible water sample
        # need not be an immediate neighbour on the same height layer.
        # Keep the three-view rule and require a second visual cue
        # across an opening in the canopy, within two cells.
        ring = np.ones((5, 5), np.uint8)
        ring[2, 2] = 0
        adjacent = cv2.dilate(np.where(seen, prob, 0.0).astype(np.float32), ring)
        valley = (
            (z - floor <= 0.6)
            & (peak - z >= 3.0)
            & (adjacent >= 0.14)
            & (prob >= 0.20)
            & (support >= 0.07)
        )
        return base | narrow | low_bank | valley
    return base


def surface_gate(kind, frame, fwd, cross, measured, chart, chart_support):
    """Admit linear surfaces using a wider view and two independent sources.

    The prior can corroborate, never create a view. A terrain strip can be
    transverse to the scan, unlike the tall structures in the central lane.
    Return a ranking score separately from the per-pose support mask.
    """
    if kind not in (Land.ROAD, Land.WATER):
        raise ValueError("a road or waterway is required")
    inside = frame.visible & (frame.posterior.count >= 2)
    inside &= (fwd >= 16.0) & (fwd <= 175.0) & (cross <= 0.88 * fwd)
    score = np.where(frame.visible, 0.40 * measured + 0.50 * chart + 0.10 * chart_support, 0.0)
    on_board = measured >= (0.05 if kind == Land.WATER else 0.15)
    keep = inside & on_board & (chart >= 0.22) & (chart_support >= 0.12) & (score >= 0.36)
    return keep, score
