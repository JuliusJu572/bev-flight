"""Optional quality ranking for front/down landmark candidates.

The score predicts depth reliability, not collision clearance. It never
sees a survey map or the reference surface. All proposals pass through
the same independent pose and 3-D agreement tests as the original pilot.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..model import Land
from .paired_cues import THRESHOLD, Matches, PairedPilot


class Quality:
    """Convert optical error scale to expected Euclidean error per ray."""

    def __init__(self, head):
        self.head = head
        self.quality = None

    def __call__(self, grid, state, packet, pred):
        result = self.head(grid, state, packet, pred)
        # For a co-located camera the norm of the ray is independent of pose.
        from .rig_pair import full_rig

        cam = full_rig(state)[0]
        y, x = np.mgrid[:96, :96] * 5 + 2
        scale = np.sqrt(1 + ((x - cam.centre[0]) ** 2 + (y - cam.centre[1]) ** 2) / cam.focal**2)
        laplace = 1.0 - np.exp(-5.0 / np.maximum(0.10, result.uncertainty * scale))
        learned = getattr(self.head, "distance_confidence", None)
        self.quality = laplace if learned is None else 0.4 * laplace + 0.6 * learned
        return result


class RankedMatches(Matches):
    """Prefer the surface with three reliable observations to an earlier weak one."""

    def __init__(self, mode, cue, reader):
        super().__init__(mode)
        self.cue = cue
        self.reader = reader

    def advance(self, tick):
        q = self.reader.quality
        if q is None:
            raise ValueError("unexpected camera update order")
        shape = tick.eligible.shape
        best = np.zeros(shape, np.float32)
        views = np.zeros(shape, np.float32)
        state = []
        for proposal in tick.bank:
            x, y = proposal.pixel.T // 5
            close = q[proposal.camera, y, x]
            # A broad detector box can include a road shoulder or a wall. A
            # high semantic probability alone cannot guarantee metric depth.
            weight = proposal.quality * (0.18 + 0.82 * close)
            confidence = weight * (0.18 + 0.82 * proposal.probability)
            score = np.zeros(shape, np.float32)
            np.maximum.at(score.ravel(), proposal.cell, confidence)
            views += score
            np.maximum(best, score, out=best)
            state.append(replace(proposal, quality=weight))
        # One vote per shutter, even for synchronized rays in the overlap.
        # Boost a second view without excluding either camera-only region.
        rating = (
            0.46 * tick.rank
            + 0.72 * best
            + 0.19 * (views - best)
            + 0.10 * np.minimum(tick.matched / 0.07, 1.0)
        )
        possible = tick.eligible & (best >= 0.105)
        if self.cue == Land.WATER:
            # Reject visually blue shadows if neither the column network
            # nor the detector can find any water there.
            possible &= (tick.base >= 0.04) | (tick.matched >= THRESHOLD) | (tick.visual >= 0.94)
        elif self.cue in (Land.BUILDING, Land.TREE):
            # Poorly observed vertical walls and isolated crowns are the
            # commonest source of consistent yet displaced 3-D tracks.
            possible &= (best >= 0.30) | (views >= 0.45)
        return super().advance(replace(tick, eligible=possible, bank=tuple(state), rank=rating))


def configure(pilot: PairedPilot):
    """Enable the same quality policy for a live flight or an exact reflight."""
    if pilot.head is None or isinstance(pilot.head, Quality) or pilot.trace:
        raise ValueError("configure a fresh pilot with a calibrated depth head")
    reader = Quality(pilot.head)
    pilot.head = reader
    pilot.matches = RankedMatches(pilot.mode, pilot.order.cue, reader)
    return pilot
