"""Online planning and tracking. This module has no access to scene truth."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from math import atan2, cos, isfinite, sin

import numpy as np

from .continuity import Horizon, continuation_price, directional_prices
from .costs import CostVolume, Weights
from .geometry import Envelope
from .mapping import Change, Observation, WorldMap
from .memory import MapMemory
from .mission import Mission
from .model import XYZ, FlightState, Grid, Limits, wrap
from .planner import NoPath, Plan, SearchBudget, inspection_plan, plan
from .stitch import Seam, brake, jumps, retain_prefix, short_stop, side_stop, stitch, turning_stop
from .tracking import Command, Tracker
from .trajectory import Trajectory, make_trajectory


def tracking_margin(points: np.ndarray, envelope: Envelope, reserve: float) -> np.ndarray:
    """Leave altitude room for closed-loop tracking without changing the A* graph.

    The real initial position and the published legal envelope are immutable.
    A raised floor may be helpful. Lowering a ceiling waypoint can intersect a
    roof, so accept the modified path only after checking every swept segment.
    A zero-width band is the exact-level task and must stay unchanged.
    """
    lim = envelope.limits
    if reserve <= 0 or lim.z_max - lim.z_min <= 2 * reserve or len(points) < 2:
        return points
    z = points[1:, 2]
    adjusted = np.clip(z, lim.z_min + reserve, lim.z_max - reserve)
    if np.array_equal(adjusted, z):
        return points
    trial = points.copy()
    trial[1:, 2] = adjusted
    return trial if envelope.clear_path(trial) else points


def occlusion_cost(unknown: np.ndarray, radius: int = 5) -> np.ndarray:
    """Bounded surcharge for a frontier next to an isolated occlusion hole.

    Count still-unobserved, non-fenced cells in a square of radius 25 m at
    5 m resolution. Only the *terminal* scores change. A small opening is
    still available if there is no other way out. Map edges never count as
    unseen space. Integral sums keep the cost linear in the map size.
    """
    if radius < 0 or unknown.ndim != 2:
        raise ValueError("expected a nonnegative radius and a 2D map")
    a = np.pad(unknown.astype(np.int32), radius)
    prefix = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    w = 2 * radius + 1
    count = prefix[w:, w:] - prefix[:-w, w:] - prefix[w:, :-w] + prefix[:-w, :-w]
    density = count / (w * w)
    return np.maximum(0.0, 1.0 - density / 0.36) ** 2


class ProgressWindow:
    """Detect a local cycle from recent aircraft positions, without map truth.

    Keep the shortest recent history covering at least the requested horizontal
    distance. Compare goal-distance reduction with actual travel. Stopping and
    hovering add no travel. A fresh objective always resets the history.
    """

    def __init__(self, length: float, resume: float = 0.45):
        if not isfinite(length) or length <= 0 or not 0.2 <= resume <= 1:
            raise ValueError("invalid progress window")
        self.length = length
        self.resume = resume
        self.samples: deque[tuple[float, float, float, float]] = deque()
        self.active = False
        self.goal: XYZ | None = None

    def add(self, p: XYZ, goal: XYZ) -> bool:
        if self.goal != goal:
            self.samples.clear()
            self.active = False
            self.goal = goal
        x, y = p[:2]
        remaining = float(np.hypot(x - goal[0], y - goal[1]))
        flown = 0.0
        if self.samples:
            a, b, _, s = self.samples[-1]
            advance = float(np.hypot(x - a, y - b))
            if advance < 1e-5:
                return self.active
            flown = s + advance
        self.samples.append((x, y, remaining, flown))
        while len(self.samples) > 1 and self.samples[1][3] < flown - self.length:
            self.samples.popleft()
        distance = flown - self.samples[0][3]
        improvement = self.samples[0][2] - remaining
        # Hysteresis avoids switching the price off at the first small improvement.
        threshold = self.resume if self.active else 0.20
        self.active = distance >= self.length and improvement < threshold * distance
        return self.active

    def price(self, g: Grid, p: XYZ, goal: XYZ, speed: float) -> np.ndarray:
        """Soft price only. Still allow a retreat when it is the only way out."""
        if not self.active or self.goal != goal:
            return np.zeros(g.shape)
        x, y = g.axes()
        current = np.hypot(p[0] - goal[0], p[1] - goal[1])
        change = current - np.hypot(x[None, :] - goal[0], y[:, None] - goal[1])
        desired = min(55.0, current) * 0.85
        return 4.0 / speed * np.maximum(0, desired - change)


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
    heuristic_weight: float = 1.0
    horizon_penalty: float = 0.0
    horizon_distance: float = 75.0
    occlusion_penalty: float = 0.0
    altitude_reserve: float = 0.0
    refine_after: int = 0
    revisit_detours: bool = False
    corridor_dwell: float = 0.0
    progress_window: float = 0.0
    renewal_lead: float = 0.0
    renewal_delay: float = 0.5
    renewal_speed: float = 2.5
    peak_window_scale: float = 1.0

    event_horizon: float = 0.0
    # For the controlled extra-update experiment. All other gates stay active.
    refresh_on_change: bool = False
    express_links: bool = True
    carry_cruise: bool = True
    terminal_view: bool = True

    def rolling(self, front: float = 200.0) -> Policy:
        """Distance-based renewal for any mission. Keep the old mode for replay comparisons."""
        return replace(
            self,
            event_horizon=front,
            horizon_distance=0.90 * front,
            horizon_penalty=0.70 * front,
            heuristic_weight=1.12,
            weights=replace(self.weights, turn=0.70),
            corridor_dwell=3.0,
            progress_window=80.0,
            revisit_detours=False,
        )

    def for_limits(self, limits: Limits, *, search: bool = False) -> Policy:
        """Prefer open detours when the entire mission has one flight level.

        An occlusion cannot be inspected by climbing. Account for lateral
        space on the as-yet unflown leg and charge for short visible prefixes.
        Searches already have a prescribed camera corridor. The physical
        footprint, clearance, envelope and tracking constraints stay unchanged.
        """
        if search:
            return self
        # Only historical regression fixtures request the old hard offset.
        policy = self
        if limits.clearance > 0 and self.weights == Weights():
            policy = replace(self, weights=replace(self.weights, proximity=1.8, influence=15.0))
        if limits.z_min != limits.z_max:
            return policy
        return replace(
            policy,
            heuristic_weight=1.0,
            horizon_penalty=10.0,
            horizon_distance=50.0,
            occlusion_penalty=6.0,
            weights=replace(policy.weights, unknown=0.125, detour_setback=1.0),
        )

    def __post_init__(self):
        if not isfinite(self.event_horizon) or self.event_horizon < 0:
            raise ValueError("invalid event horizon")
        if not all(
            isfinite(v) and v >= 0
            for v in (self.renewal_lead, self.renewal_delay, self.renewal_speed)
        ):
            raise ValueError("invalid early renewal settings")
        if not isfinite(self.peak_window_scale) or self.peak_window_scale <= 0:
            raise ValueError("invalid speed window")
        if not isfinite(self.progress_window) or self.progress_window < 0:
            raise ValueError("expected a finite nonnegative progress window")
        if not isfinite(self.corridor_dwell) or self.corridor_dwell < 0:
            raise ValueError("expected a finite nonnegative frontier dwell time")
        if type(self.refine_after) is not int or self.refine_after < 0:
            raise ValueError("refinement threshold must be a nonnegative integer")
        if not isfinite(self.altitude_reserve) or self.altitude_reserve < 0:
            raise ValueError("altitude reserve must be finite and nonnegative")
        if not isfinite(self.occlusion_penalty) or self.occlusion_penalty < 0:
            raise ValueError("occlusion penalty must be finite and nonnegative")
        if not isfinite(self.horizon_penalty) or self.horizon_penalty < 0:
            raise ValueError("horizon penalty must be finite and nonnegative")
        if not isfinite(self.horizon_distance) or self.horizon_distance <= 0:
            raise ValueError("horizon distance must be positive")
        if not isfinite(self.heuristic_weight) or self.heuristic_weight < 1:
            raise ValueError("heuristic weight must be at least one")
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
    progress_recovery: bool = False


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
        self.policy = policy or Policy().for_limits(limits).rolling()
        self.horizon: Horizon | None = None
        self.proposals = 0
        self.retry_after = 0.0
        self.goal = goal
        self.mission = mission or Mission()
        self.progress = (
            ProgressWindow(self.policy.progress_window) if self.policy.progress_window else None
        )
        self.memory = MapMemory(grid, self.policy.detail_radius, self.policy.block_factor)
        self.tracker = Tracker(limits, follow_course=bool(self.policy.event_horizon))
        self.motion_limits = limits
        self.revision: Revision | None = None
        self.recent = np.zeros(grid.shape)
        self.observations = 0
        self.last_attempt = 0.0
        self.hazard = np.zeros(grid.shape, bool)
        self.surveys = 0
        self.look_yaw = None
        self.scan_at = 0.0
        self.clear_scans = 0
        self.reverse_survey = False
        self.scan_sign = 1
        self.new_goal_reason = None
        self.guide = None
        self.corridor_guide = None
        self.survey_start: XYZ | None = None
        self.settled_at: float | None = None
        self.last_control: tuple[float, float] | None = None

    def retarget(self, goal: XYZ, reason: str, *, guide=None):
        """Keep the old reference for C² stitching when a visual goal arrives."""
        if not self.memory.grid.contains(*self.memory.grid.index(*goal[:2])):
            raise ValueError("search goal outside grid")
        self.goal = goal
        self.motion_limits = self.tracker.limits
        self.guide = guide
        self.new_goal_reason = reason
        self.retry_after = 0.0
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
        if self.new_goal_reason and ref.method != "C2 stop" and time >= self.retry_after:
            return self.new_goal_reason
        if ref.method == "C2 stop":
            return "after braking" if elapsed >= ref.duration else None
        if self.policy.event_horizon and self.horizon is not None:
            renew = time >= self.retry_after
            if self.policy.terminal_view and last.plan.frontier and renew:
                gx, gy = m.grid.index(*self.goal[:2])
                after = np.linalg.norm(ref.position[-1] - self.goal)
                if (
                    elapsed < ref.duration - 1.0
                    and after <= 2 * m.grid.cell
                    and not volume.surface[gy, gx]
                    and not volume.envelope.clear(self.goal, self.goal)
                ):
                    # The current verified stop is already at the occlusion.
                    # A slightly longer frontier alone is not worth a splice.
                    # Continue checking new risk on each observation below.
                    renew = False
                elif elapsed >= 1.0 and self.guide is None and self.survey_start is None:
                    distance = np.linalg.norm(np.subtract(self.goal, state.position))
                    if (
                        distance <= 10 * m.grid.cell
                        and after > max(distance + 2 * m.grid.cell, 5 * m.grid.cell)
                        and volume.surface[gy, gx]
                        and volume.envelope.clear(state.position, self.goal)
                    ):
                        # Only interrupt exploration for a visible destination
                        # when the old prefix would carry us well past it.
                        return "goal visible"
            reason = self.horizon.trigger(
                ref,
                elapsed,
                last.plan.frontier,
                state,
                m,
                volume,
                self.policy.event_horizon,
                renew=renew,
            )
            if reason:
                return reason
            if (
                time >= self.retry_after
                and self.policy.refresh_on_change
                and last.plan.frontier
                and elapsed >= self.policy.replan_interval
                and (change.new.any() or change.changed.any())
            ):
                return "new cells"
            return None
        if not last.plan.frontier:
            # A known goal can be connected only by a long path around an
            # occlusion. Reconsider it as the camera fills in missing cells.
            # Ignore small changes on direct legs and short final approaches.
            if (
                self.policy.revisit_detours
                and elapsed >= self.policy.replan_interval
                and change.new.any()
            ):
                index = min(int(elapsed / ref.dt), len(ref.position) - 1)
                remaining = np.linalg.norm(np.diff(ref.position[index:], axis=0), axis=1).sum()
                direct = np.linalg.norm(np.asarray(state.position) - self.goal)
                if remaining > max(1.6 * direct, direct + 30.0):
                    return "new shortcut"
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
        # Optional experiment. Ask for an extension before the reference starts
        # braking. Never change the stop profile or the validated swept volume.
        if (
            self.policy.renewal_lead
            and elapsed >= self.policy.renewal_delay
            and speed >= self.policy.renewal_speed
            and gap < speed**2 / (2 * 1.6) + self.policy.renewal_lead * speed
            and change.new.any()
        ):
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
        self.observations += 1
        if self.progress is not None:
            self.progress.add(state.position, self.goal)
        volume = CostVolume(
            m,
            self.motion_limits,
            self.policy.weights,
            self.mission,
            self.hazard,
            defer_soft=m.count.any(),
            topology=bool(self.policy.event_horizon),
            observer_position=state.position,
        )
        if self.look_yaw is not None:
            elapsed = time - self.scan_at
            if not self.revision.reference.clear(volume.envelope, time - self.revision.time):
                raise NoPath("unsafe stop during survey")
            if elapsed <= 0 or np.linalg.norm(state.velocity) > 0.15:
                return None
            if elapsed > 12:
                raise NoPath("survey found no safe exit")
            if elapsed >= 4 and m.hold_reason and not self.reverse_survey:
                # A perpendicular view can face another wall in a tight corner.
                # Turn to inspect the original approach, still stationary.
                self.look_yaw += self.scan_sign * 1.5
                self.reverse_survey = True
                self.clear_scans = 0
                return None
            self.clear_scans = 0 if m.hold_reason or not m.visible.any() else self.clear_scans + 1
            if self.clear_scans < 2 or abs(wrap(self.look_yaw - state.yaw)) > 0.18:
                return None
            self.look_yaw = None
            reason = "survey complete"
        elif m.hold_reason:
            if not m.recheck or self.revision is None or self.surveys >= 3:
                raise NoPath(m.hold_reason)
            previous = self.revision
            left = previous.reference.sample(time - previous.time)
            stop = brake(left, volume.envelope)
            if stop is None:
                raise NoPath(m.hold_reason)
            end = stop.position[-1]
            g = m.grid
            x, y = g.axes()
            x = x[None, :] - end[0]
            y = y[:, None] - end[1]
            ahead = cos(state.yaw) * x + sin(state.yaw) * y
            cross = cos(state.yaw) * y - sin(state.yaw) * x
            self.hazard |= (ahead >= g.cell) & (ahead <= 4 * g.cell) & (abs(cross) < 0.65 * ahead)
            toward = atan2(self.goal[1] - end[1], self.goal[0] - end[0])
            turn = 1 if wrap(toward - state.yaw) >= 0 else -1
            self.look_yaw = state.yaw + turn * 1.65
            self.scan_sign = turn
            self.reverse_survey = False
            self.scan_at = time + stop.duration
            self.clear_scans = 0
            self.surveys += 1
            seam = Seam(
                (0.0, 0.0, 0.0), jumps(left, stop.sample(0.0)), stop.duration, 0.0, "brake"
            )
            route = Plan(
                stop.position[[0, -1]], [], stop.duration, 0, 0, True, self.goal, 0.0, True
            )
            self.revision = Revision(time, "facade brake", route, stop, seam)
            return self.revision
        else:
            reason = self._reason(state, time, m, change, volume)
        if reason is None:
            return None
        self.proposals += 1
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
        volume.prepare()
        frontier_penalty = self.recent
        if (m.recheck or m.count.any()) and len(volume.z) == 1 and self.observations >= 3:
            risk = volume.lateral_risk()
            if volume.limits.clearance > 0:
                volume.extra += 1.4 * risk
            # The endpoint may require braking and another survey. Prefer
            # frontiers that leave lateral space for a turn at fixed height.
            frontier_penalty = self.recent + 9.0 * risk
        if self.policy.corridor_dwell and volume.task.corridor is not None:
            # If the next observation is delayed, stopping far from the
            # requested corridor also incurs a cost. Only observed evidence
            # and a limited local axis prior are used, with no map lookups.
            frontier_penalty = frontier_penalty + self.policy.corridor_dwell * volume.task.corridor
        recovery = (
            self.progress is not None and self.progress.active and volume.task.corridor is not None
        )
        if recovery:
            frontier_penalty = frontier_penalty + self.progress.price(
                m.grid, state.position, self.goal, volume.speed
            )
        if self.policy.occlusion_penalty:
            unknown = ~(volume.known | volume.excluded)
            frontier_penalty = frontier_penalty + self.policy.occlusion_penalty * occlusion_cost(
                unknown
            )
        if self.policy.event_horizon:
            direction, shortfall = directional_prices(
                m.grid, state, self.goal, self.policy.horizon_distance, self.policy.horizon_penalty
            )
            if self.guide is not None:
                # A commanded turn is intentional. Avoid charging it again
                # as an accidental deviation from the previous bearing.
                track, boundary = self.guide.prices(m.grid)
                direction = 0.20 * direction + track
                shortfall = 0.42 * shortfall + boundary
            elif self.corridor_guide is not None and volume.task.corridor is not None:
                track, terminal = self.corridor_guide.prices(m, state, self.goal, volume.speed)
                direction = direction + track
                shortfall = 0.32 * shortfall + terminal
            if self._fast_motion() and self.guide is None and volume.task.corridor is None:
                from .cruise import approach

                shortfall = shortfall + approach(volume, state, self.goal)
            volume.extra += direction
            frontier_penalty = frontier_penalty + shortfall
            if volume.task.corridor is not None:
                # A launch heading can be arbitrary. Only charge branch
                # divergence after the aircraft has a previous route.
                if self.revision is not None and self.corridor_guide is None:
                    follow = max(r.weight for r in self.mission.rules if r.effect == "follow")
                    frontier_penalty += continuation_price(m.grid, state, self.goal, follow)
                if volume.limits.target > 9.0:
                    # Duration costs shrink per metre at higher speed.
                    # Preserve some of the spatial corridor preference.
                    volume.extra += volume.task.corridor * (volume.speed / 8.0 - 1.0) * 0.35
        elif self.policy.horizon_penalty:
            # Stopping at a tiny hole in a mostly visible street, then
            # accelerating again, degrades cruise. Price the short horizon
            # quadratically without eliminating the only reachable frontier.
            x, y = m.grid.axes()
            d = np.hypot(x[None, :] - state.position[0], y[:, None] - state.position[1])
            span = min(
                self.policy.horizon_distance,
                max(
                    m.grid.cell,
                    np.hypot(self.goal[0] - state.position[0], self.goal[1] - state.position[1]),
                ),
            )
            frontier_penalty = (
                frontier_penalty + self.policy.horizon_penalty * np.maximum(0, 1 - d / span) ** 2
            )
        if self.survey_start is not None:
            # Do not drift out of a prescribed camera swath while seeking
            # a cheap frontier. A lateral detour remains possible if needed.
            x0, y0, _ = self.survey_start
            dx, dy = self.goal[0] - x0, self.goal[1] - y0
            x, y = m.grid.axes()
            lateral = np.abs((x[None, :] - x0) * dy - (y[:, None] - y0) * dx) / max(
                1.0e-5, np.hypot(dx, dy)
            )
            cost = np.minimum(2.5, (lateral / 18.0) ** 2)
            volume.extra += cost
            frontier_penalty = frontier_penalty + 5.0 * cost
        try:
            route = plan(
                volume,
                state,
                self.goal,
                frontier_penalty=frontier_penalty,
                heuristic_weight=self.policy.heuristic_weight,
                refine_after=self.policy.refine_after,
                terminal_view=bool(self.policy.terminal_view and self.policy.event_horizon),
                sightlines=bool(
                    self.policy.express_links
                    and self.policy.event_horizon
                    and self.policy.steady_speed
                    and volume.limits.target > 9.0
                    and self.guide is None
                ),
            )
        except SearchBudget:
            raise
        except NoPath:
            if not m.recheck:
                raise
            route = inspection_plan(volume, state, self.goal)
            if route is None:
                raise
            reason = "inspect goal"
        points = tracking_margin(route.points, volume.envelope, self.policy.altitude_reserve)
        pair = self._replacement(state, time, reason, route, points, volume)
        if pair is None:
            return None
        ref, seam = pair
        if (
            self._fast_motion()
            and reason == "new risk"
            and self.revision is not None
            and not self.revision.plan.frontier
            and not self.new_goal_reason
        ):
            from .cruise import keep_terminal

            if keep_terminal(
                m, volume, self.revision.reference, time - self.revision.time, ref, self.goal
            ):
                return None
        if ref.method != "C2 stop":
            self.new_goal_reason = None
        if self.policy.event_horizon:
            self.retry_after = 0.0
            self.horizon = Horizon.start(ref, m, volume)
        self.revision = Revision(time, reason, route, ref, seam, recovery and route.frontier)
        return self.revision

    def _fast_motion(self):
        p = self.policy
        return bool(
            p.event_horizon
            and p.express_links
            and p.carry_cruise
            and p.steady_speed
            and p.smooth_handoff
            and self.motion_limits.target > 9.0
        )

    def _replacement(self, state, time, reason, route, points, volume):
        """Prefer a derivative-matched level extension, fall back to a full 3-D splice."""
        # With a new risk at high speed use the unrestricted 3-D splice.
        # The level shortcut never alters a requested relative turn.
        routine = reason in ("initial", "frontier", "horizon")
        if (
            self._fast_motion()
            and self.guide is None
            and (routine or (reason == "new risk" and volume.limits.target <= 12.0))
        ):
            from .cruise import carry

            initial = (np.asarray(state.position), np.asarray(state.velocity), np.zeros(3))
            prior = self.revision
            match = carry(
                points,
                volume,
                initial,
                prior.reference if prior else None,
                time - prior.time if prior else 0.0,
            )
            if match is not None:
                return match
        ref = None
        if route.sightline and len(points) == 2:
            from .sightline import level_profile

            ref = level_profile(points, volume.envelope, state.velocity)
        ref = ref or make_trajectory(
            points,
            volume.envelope,
            state.velocity,
            steady=self.policy.steady_speed,
            peak_window_scale=self.policy.peak_window_scale,
            flowing=bool(self.policy.event_horizon),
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
                    stop = short_stop(initial, volume.envelope)
                if stop is None and self.policy.event_horizon:
                    stop = side_stop(initial, volume.envelope)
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
                matched = None
                if self.policy.event_horizon and reason in ("frontier", "horizon", "new cells"):
                    matched = retain_prefix(
                        old,
                        elapsed,
                        ref,
                        volume.envelope,
                        lead=1.0 if volume.limits.target > 9 else 1.6,
                        steady=self.policy.steady_speed,
                    )
                if matched is None:
                    matched = stitch(
                        left,
                        ref,
                        volume.envelope,
                        steady=self.policy.steady_speed,
                        turn=self.guide is not None and self.new_goal_reason is not None,
                    )
                if matched is None and self.new_goal_reason and self.policy.event_horizon:
                    # A late detection inside the braking horizon can be too
                    # close to join. Do not fly past it on the old survey leg
                    # until the target happens to become joinable from behind.
                    speed = np.linalg.norm(left[1])
                    near = speed * speed / (2 * volume.limits.accel) + speed * 2.0
                    if (
                        self.guide is not None
                        or np.linalg.norm(np.asarray(self.goal) - left[0]) <= near
                    ):
                        stop = short_stop(left, volume.envelope) or brake(left, volume.envelope)
                        if stop is not None:
                            matched = (
                                stop,
                                Seam(
                                    before,
                                    jumps(left, stop.sample(0.0)),
                                    stop.duration,
                                    0.0,
                                    "brake",
                                ),
                            )
                if matched is not None:
                    ref, seam = matched
                elif (
                    reason not in {"blocked", "deviation"}
                    and not (self.guide and self.new_goal_reason)
                    and elapsed + 0.25 < old.duration
                    and old.clear(volume.envelope, elapsed)
                ):
                    # The old reference was just revalidated. A new map alone
                    # is not a reason to force a discontinuous replacement.
                    # Delay redundant proposals only. Each observation still
                    # checks the swept path, tracking and new near-field risk.
                    if self.policy.event_horizon:
                        self.retry_after = time + min(3.0, old.duration - elapsed - 0.2)
                    return None
                else:
                    stop = brake(left, volume.envelope)
                    if stop is None and self.policy.event_horizon:
                        stop = turning_stop(left, volume.envelope)
                    if stop is None:
                        raise NoPath("neither a bounded handoff nor a checked stop fits")
                    seam = Seam(before, jumps(left, stop.sample(0.0)), stop.duration, 0.0, "brake")
                    ref = stop
        return ref, seam

    def control(self, state: FlightState, time: float) -> Command:
        if self.revision is None:
            raise RuntimeError("observation required before control")
        return self.track(state, time, self.revision.reference, self.revision.time)

    def track(
        self, state: FlightState, time: float, reference: Trajectory, start: float
    ) -> Command:
        cmd = self.tracker.command(state, reference, time - start)
        yaw = cmd.yaw_rate
        # A small terminal correction by the position loop need not
        # reverse the whole aircraft. Yaw slew still applies below.
        if (
            self._fast_motion()
            and np.linalg.norm(np.subtract(state.position, self.goal)) < 3.0
            and np.linalg.norm(state.velocity[:2]) < 2.0
        ):
            yaw = 0.0
        if self.look_yaw is not None:
            rate = self.tracker.limits.yaw_rate
            yaw = (
                float(np.clip(2 * wrap(self.look_yaw - state.yaw), -rate, rate))
                if time >= self.scan_at
                else 0.0
            )
        if self.last_control is not None:
            then, last_rate = self.last_control
            if time < then:
                raise ValueError("control time must be nondecreasing")
            limits = self.tracker.limits
            delta = (time - then) * (
                limits.yaw_accel if limits.body_model else 2.0 * limits.yaw_rate
            )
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
