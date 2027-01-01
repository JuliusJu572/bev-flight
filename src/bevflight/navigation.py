"""Online planning and tracking. This module has no access to scene truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .costs import CostVolume, Weights
from .mapping import Change, Observation, WorldMap
from .memory import MapMemory
from .mission import Mission
from .model import XYZ, FlightState, Grid, Limits
from .planner import NoPath, Plan, plan
from .stitch import Seam, brake, jumps, stitch
from .tracking import Command, Tracker
from .trajectory import Trajectory, make_trajectory


@dataclass(frozen=True)
class Policy:
    weights: Weights = field(default_factory=Weights)
    detail_radius: float = 80.0
    block_factor: int = 4
    replan_interval: float = 4.0
    deviation: float = 4.0
    arrival_radius: float = 1.75
    hover_time: float = 1.0
    hover_speed: float = 0.65
    smooth_handoff: bool = True
    steady_speed: bool = True
    revisit_weight: float = 4.0

    def __post_init__(self):
        if not isfinite(self.revisit_weight) or self.revisit_weight < 0:
            raise ValueError("revisit_weight must be finite and nonnegative")
        if self.hover_time < 0 or not isfinite(self.hover_time):
            raise ValueError("hover_time must be finite and non-negative")
        if not all(
            isfinite(v) and v > 0
            for v in (self.replan_interval, self.deviation, self.arrival_radius, self.hover_speed)
        ):
            raise ValueError("invalid planning policy")


@dataclass
class Revision:
    time: float
    reason: str
    plan: Plan
    reference: Trajectory
    seam: Seam | None = None


class Navigator:
    """Sensor-independent planner. Pass observations to update and query control."""

    def __init__(
        self,
        grid: Grid,
        goal: XYZ,
        limits: Limits,
        policy: Policy | None = None,
        mission: Mission | None = None,
    ):
        self.policy = policy or Policy()
        self.goal = goal
        self.mission = mission or Mission()
        self.memory = MapMemory(grid, self.policy.detail_radius, self.policy.block_factor)
        self.tracker = Tracker(limits)
        self.revision: Revision | None = None
        self.recent = np.zeros(grid.shape)
        self.last_attempt = 0.0
        self.new_goal_reason = None
        self.settled_at: float | None = None
        self.last_control: tuple[float, float] | None = None

    def retarget(self, goal: XYZ, reason: str):
        """Keep the old reference for C² stitching when a visual goal arrives."""
        if not self.memory.grid.contains(*self.memory.grid.index(*goal[:2])):
            raise ValueError("search goal outside grid")
        self.goal = goal
        self.new_goal_reason = reason
        self.recent.fill(0)
        self.settled_at = None

    def _reason(
        self, state: FlightState, time: float, m: WorldMap, change: Change, volume: CostVolume
    ) -> str | None:
        last = self.revision
        if last is None:
            return "initial"
        ref = last.reference
        elapsed = time - last.time
        if not ref.clear(volume.envelope, elapsed):
            return "blocked"
        if np.linalg.norm(ref.sample(elapsed)[0] - state.position) > self.policy.deviation:
            return "deviation"
        if self.new_goal_reason and ref.method != "C2 stop":
            return self.new_goal_reason
        if ref.method == "C2 stop":
            return "after braking" if elapsed >= ref.duration else None
        if not last.plan.frontier:
            return None
        gx, gy = m.grid.index(*self.goal[:2])
        if change.new[gy, gx]:
            return "goal visible"
        gap = float(np.linalg.norm(ref.position[-1] - state.position))
        speed = float(np.linalg.norm(state.velocity))
        brake = speed**2 / (2 * volume.limits.accel) + speed * 1.5
        if gap < max(2 * m.grid.cell, brake) or elapsed >= ref.duration:
            return "frontier"
        if elapsed >= self.policy.replan_interval and (change.new.any() or change.changed.any()):
            return "new cells"
        return None

    def update(
        self, state: FlightState, frame: Observation, time: float
    ) -> tuple[WorldMap, Change, Revision | None]:
        m, change = self.memory.ingest(frame, time, state.position)
        return m, change, self.decide(state, time, m, change)

    def decide(
        self, state: FlightState, time: float, m: WorldMap, change: Change
    ) -> Revision | None:
        """Plan on a fused snapshot. This entry point also allows logging failed attempts."""
        if m.hold_reason:
            raise NoPath(m.hold_reason)
        volume = CostVolume(m, self.tracker.limits, self.policy.weights, self.mission)
        reason = self._reason(state, time, m, change, volume)
        if reason is None:
            return None
        # A small occlusion hole can remain a cheap frontier indefinitely.
        # Price repeat visits for a few seconds without closing the only way out.
        self.recent *= np.exp(-max(0, time - self.last_attempt) / 14.0)
        self.last_attempt = time
        if reason == "frontier" and self.revision:
            target = self.revision.plan.points[-1, :2]
            if np.linalg.norm(target - state.position[:2]) < 2.5 * m.grid.cell:
                x, y = m.grid.axes()
                square = (x[None, :] - target[0]) ** 2 + (y[:, None] - target[1]) ** 2
                self.recent += self.policy.revisit_weight * np.exp(
                    -square / (2 * (2 * m.grid.cell) ** 2)
                )
        route = plan(volume, state, self.goal, frontier_penalty=self.recent)
        ref = make_trajectory(
            route.points, volume.envelope, state.velocity, steady=self.policy.steady_speed
        )
        seam = None
        previous = self.revision
        if previous is None:
            # The first plan should respect nonzero launch velocity as well.
            initial = (np.asarray(state.position), np.asarray(state.velocity), np.zeros(3))
            aligned = stitch(initial, ref, volume.envelope, steady=self.policy.steady_speed)
            if aligned is not None:
                ref, _ = aligned
            else:
                stop = brake(initial, volume.envelope)
                if stop is None:
                    raise NoPath("initial state cannot be joined or stopped within the map")
                ref = stop
        else:
            elapsed = time - previous.time
            old = previous.reference
            left = old.sample(elapsed)
            before = jumps(left, ref.sample(0.0))
            if not self.policy.smooth_handoff:
                seam = Seam(before, before, 0.0, 0.0, "raw")
            else:
                matched = stitch(left, ref, volume.envelope, steady=self.policy.steady_speed)
                if matched is not None:
                    ref, seam = matched
                elif reason not in {"blocked", "deviation"} and elapsed + 0.25 < old.duration:
                    # The old reference was just revalidated. A new map alone
                    # is not a reason to force a discontinuous replacement.
                    return None
                else:
                    stop = brake(left, volume.envelope)
                    if stop is None:
                        raise NoPath("neither a bounded handoff nor a checked stop fits")
                    seam = Seam(before, jumps(left, stop.sample(0.0)), stop.duration, 0.0, "brake")
                    ref = stop
        if ref.method != "C2 stop":
            self.new_goal_reason = None
        self.revision = Revision(time, reason, route, ref, seam)
        return self.revision

    def control(self, state: FlightState, time: float) -> Command:
        if self.revision is None:
            raise RuntimeError("observation required before control")
        return self.track(state, time, self.revision.reference, self.revision.time)

    def track(
        self, state: FlightState, time: float, reference: Trajectory, start: float
    ) -> Command:
        cmd = self.tracker.command(state, reference, time - start)
        yaw = cmd.yaw_rate
        if self.last_control is not None:
            then, last_rate = self.last_control
            if time < then:
                raise ValueError("control time must be nondecreasing")
            delta = (time - then) * 2.0 * self.tracker.limits.yaw_rate
            yaw = float(np.clip(yaw, last_rate - delta, last_rate + delta))
        self.last_control = (time, yaw)
        return Command(cmd.velocity, yaw)

    def arrived(self, state: FlightState, time: float) -> bool:
        p = self.policy
        near = np.linalg.norm(np.subtract(state.position, self.goal)) <= p.arrival_radius
        if near and (p.hover_time == 0 or np.linalg.norm(state.velocity) <= p.hover_speed):
            if self.settled_at is None:
                self.settled_at = time
            return time - self.settled_at + 1e-8 >= p.hover_time
        self.settled_at = None
        return False
