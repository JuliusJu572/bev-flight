"""Goal-free image search. This policy has no map of the target objects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import dist
from typing import Protocol

import numpy as np

from .model import XYZ, FlightState


@dataclass(frozen=True)
class Detection:
    uv: tuple[float, float]
    point: XYZ  # optical depth unprojected to a surface, not the hover altitude
    score: float
    source: str
    radius: float = 0.0
    marking: float = 0.0


class Observer(Protocol):
    detection: Detection | None


def sweep(x1, x2, y1, y2, spacing, z):
    """Alternate across a user-specified search region at fixed altitude."""
    if spacing <= 0 or x2 <= x1 or y2 < y1:
        raise ValueError("invalid search bounds")
    points = []
    for j, y in enumerate(np.arange(y1, y2 + 1e-6, spacing)):
        a, b = (x1, x2) if j % 2 == 0 else (x2, x1)
        if j:
            points.append((float(a), float(y), z))
        points.append((float(b), float(y), z))
    return points


class Search:
    """Accept only repeated, spatially consistent detections from distinct poses."""

    def __init__(
        self,
        prompt: str,
        waypoints,
        *,
        radius=6.0,
        sightings=3,
        baseline=4.0,
        max_age=6.0,
        turn_lead=0.0,
    ):
        if (
            not waypoints
            or not prompt.strip()
            or not np.isfinite(turn_lead)
            or turn_lead < 0
            or sightings < 2
            or min(radius, baseline, max_age) <= 0
        ):
            raise ValueError("specify a prompt, scan legs and positive thresholds")
        self.turn_lead = turn_lead
        self.prompt = prompt
        self.waypoints = tuple(waypoints)
        self.leg = 0
        self.locked = False
        self.goal = waypoints[0]
        self.radius, self.sightings, self.baseline, self.max_age = (
            radius,
            sightings,
            baseline,
            max_age,
        )
        self.votes = []
        self.events = []

    def update(self, state: FlightState, time: float, sensor: Observer, reached: bool):
        det = sensor.detection
        reason = None
        if not self.locked:
            self.votes = [v for v in self.votes if time - v[0] <= self.max_age]
            if det is not None and np.isfinite(det.point).all():
                self.votes = [v for v in self.votes if dist(v[2].point, det.point) <= self.radius]
                if all(dist(state.position, v[1]) >= self.baseline for v in self.votes):
                    self.votes.append((time, state.position, det))
                if len(self.votes) >= self.sightings:
                    x, y, _ = np.median([v[2].point for v in self.votes], axis=0)
                    self.goal = (float(x), float(y), self.waypoints[self.leg][2])
                    self.locked = True
                    reason = "target confirmed"
            # Survey corners may be rounded. The final goal and mandatory
            # inspection points always use the full arrival/hover test.
            turn = (
                self.leg + 1 < len(self.waypoints)
                and self.turn_lead > 0
                and dist(state.position, self.goal) <= self.turn_lead
            )
            if not self.locked and (reached or turn):
                if self.leg + 1 == len(self.waypoints):
                    reason = "search_exhausted"
                else:
                    self.leg += 1
                    self.goal = self.waypoints[self.leg]
                    reason = "scan leg"
        self.events.append(
            dict(
                time=time,
                goal=self.goal,
                leg=self.leg,
                locked=self.locked,
                hits=len(self.votes),
                required=self.sightings,
                det=asdict(det) if det else None,
                reason=reason,
            )
        )
        return reason
