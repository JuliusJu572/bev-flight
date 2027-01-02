"""Track a longer A* course by renewing short, independently verified releases.

The upper layer uses a prior patrol solely to propose a timed 3-D curve.
Its coordinates never certify space as free. The lower layer checks a short
prefix AND a complete stop every second, using only the normal onboard cost
volume. If it cannot certify either, hand off to local 3-D A* with the last
released trajectory. Inspection and the reference sweep have separate ledgers.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from math import ceil

import numpy as np

from ..bezier import dynamic_mask, hull_clear
from ..costs import CostVolume, point_distances
from ..geometry import Envelope
from ..navigation import Revision
from ..planner import Plan
from ..stitch import jumps, stitch
from ..trajectory import Trajectory, _scale, _timed_polyline, evaluate, fair_curve
from .line_guard import PERIOD, STEP, reserve
from .lookahead import Lookahead, axis


def at_clock(ref):
    """Resample at the controller period without ever speeding the curve up.

    The new quintics are verified independently. A derivative bound on the
    original spline alone would not justify the changed sample clock.
    """
    n = ceil(ref.duration / STEP)
    dilation = ref.duration / (n * STEP)
    phase = np.linspace(0, len(ref.position) - 1, n + 1)
    i = np.minimum(phase.astype(int), len(ref.position) - 2)
    p, v, a = evaluate(ref._coefficients[i], (phase - i)[:, None], ref.dt)
    v *= dilation
    a *= dilation**2
    p[-1] = ref.position[-1]
    v[-1] = 0
    a[-1] = 0
    return Trajectory(STEP, p, v, a, "survey course", integrate_velocity=True)


def envelope(grid, readings, lim, fence):
    z = readings.surface_dm.astype(float) / 10
    floor = np.where(readings.count > 0, z + lim.clearance, -np.inf)
    return Envelope(grid, np.where(fence, np.inf, floor), lim)


def altitude(points, env, start, goal):
    """Prefer a level transit. Let measured ridges shape a smooth climb.

    There is no hard 5 m gap test. The planning preference for extra room
    is clipped at the legal ceiling and fades to zero at both endpoints.
    """
    xy = points.astype(float).copy()
    xy[0] = start[:2]
    xy[-1] = goal[:2]
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    if np.any(lengths < 1e-5):
        return None
    dist = np.r_[0, np.cumsum(lengths)]
    lam = dist / dist[-1]
    low, high = env.limits.z_min, env.limits.z_max
    baseline = start[2] + (goal[2] - start[2]) * lam
    if low == high:
        return np.c_[xy, baseline]
    grid = env.grid
    x = np.floor((xy[:, 0] - grid.x0) / grid.cell + 0.5).astype(int)
    y = np.floor((xy[:, 1] - grid.y0) / grid.cell + 0.5).astype(int)
    if not (np.all((x >= 0) & (x < grid.width)) and np.all((y >= 0) & (y < grid.height))):
        return None
    import cv2

    local = cv2.dilate(env.required.astype(np.float32), np.ones((3, 3), np.uint8))[y, x]
    grade = np.maximum(lam, 1 - lam)
    extra = 1.8 + 1.8 * (1 - grade)
    preferred = np.minimum(high - 0.28, local + extra)
    # A horizontal shoulder around an exclusion can influence XY effort,
    # but a fence has no physical height and must not become a summit.
    preferred = np.where(np.isfinite(local), preferred, baseline)
    z = np.maximum(baseline, preferred)
    rise, fall = env.limits.climb, env.limits.descend
    slope = max(0.10, min(0.36, 0.68 * min(rise, fall) / env.limits.target))
    for i in range(len(z) - 2, -1, -1):
        z[i] = max(z[i], z[i + 1] - slope * lengths[i])
    for i in range(1, len(z)):
        z[i] = max(z[i], z[i - 1] - slope * lengths[i - 1])
    z = np.minimum(z, np.minimum(start[2] + 0.56 * dist, goal[2] + 0.56 * (dist[-1] - dist)))
    # A ridge is a lower bound on a proposal, not a series of commands.
    # Raise the flanks instead of allowing a symmetric filter to shave the
    # peak off a roof. On nonuniform knots a constant-grade ramp is a fixed
    # point. Endpoints are never adjusted. The timed curve is swept again.
    z[0], z[-1] = start[2], goal[2]
    floor = z[1:-1].copy()
    fraction = lengths[:-1] / (lengths[:-1] + lengths[1:])
    for _ in range(36):
        average = z[:-2] * (1.0 - fraction) + z[2:] * fraction
        z[1:-1] = np.maximum(floor, 0.18 * z[1:-1] + 0.82 * average)
    return np.c_[xy, np.clip(z, low, high)]


def clock(line, jet, goal, forecast, *, corridor):
    """Find a low-curvature proposal that respects the coarse flight band."""
    if len(line.points) < 5 or line.length < 55:
        return None
    lim = forecast.limits
    raw = altitude(line.points, forecast, jet[0], goal)
    if raw is None:
        return None
    options = (
        ((32.0, 13.0), (22.0, 10.0), (16.0, 8.0), (11.0, 6.0), (7.0, 5.0))
        if corridor
        else ((45.0, 24.0), (28.0, 17.0), (16.0, 10.0), (9.0, 6.0), (5.0, 4.0))
    )
    for span, drift in options:
        path = fair_curve(raw, jet[1], span, drift)
        if path is None or (np.linalg.norm(np.diff(path, axis=0), axis=1) < 1e-5).any():
            continue
        if lim.z_min < lim.z_max:
            raised = altitude(path[:, :2], forecast, jet[0], goal)
            if raised is None:
                continue
            path = raised
        # Cheap rejection before fitting the spline.
        if not forecast.clear_path(path):
            continue
        p = _timed_polyline(
            path, lim, jet[1], STEP, steady=True, dense=True, peak_window_scale=1.72
        )
        pilot = _scale(p, lim, STEP, "unreleased course")
        if pilot.duration * min(lim.target, 12) > max(115.0, 2.45 * line.length):
            continue
        ref = at_clock(pilot)
        if not ref.clear(forecast):
            continue
        joint = stitch(jet, ref, forecast, steady=True)
        if joint is None:
            continue
        motion, seam = joint
        if not motion.clear(forecast):
            continue
        if not dynamic_mask(motion._hulls, np.full(len(motion._hulls), STEP), lim).all():
            continue
        motion = replace(motion, integrate_velocity=True)
        return motion, seam
    return None


class Passage(Lookahead):
    """One policy for level, climb, waypoint, exclusion and corridor requests."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow = None
        self.published = 0.0
        self.fresh = True
        self.ledger = []
        self.breaks = []
        self.route_record = None

    def retarget(self, goal, reason, *, guide=None):
        self.fresh = True
        self.route_record = None
        super().retarget(goal, reason, guide=guide)

    def released(self, time):
        if self.allow is not None:
            return self.allow.motion, time - self.published
        if self.revision:
            return self.revision.reference, time - self.revision.time
        return None, 0.0

    def control(self, state, time):
        if self.allow is None:
            return super().control(state, time)
        return self.track(state, time, self.allow.motion, self.published)

    def _propose(self, state, time, m, left):
        line, answer = axis(
            m.grid,
            state,
            self.goal,
            self.motion_limits,
            self.fence,
            self.readings,
            self.corridor_guide,
            gap=self.gap,
        )
        self.course = line
        self.course_goal = self.goal
        if self.corridor_guide is not None:
            self.corridor_guide.goal = tuple(self.goal)
            self.corridor_guide.ribbon = line
        self.guide_bytes = (
            self.readings.nbytes + self.fence.nbytes + (0 if self.corridor_guide else line.nbytes)
        )
        self.route_record = dict(
            time=float(time),
            cost=answer.price,
            points=len(answer.chain),
            length=line.length,
            heading_pops=answer.heading_pops,
            relaxed_pops=answer.reverse_pops,
            accepted=False,
            checks=[],
            fallback=None,
        )
        self.orders.append(self.route_record)
        forecast = envelope(m.grid, self.readings, self.motion_limits, self.fence)
        # At launch even an old survey is supplemented by fresh, higher
        # returns. The current posterior alone decides short-term clearance.
        floor = np.where(m.known, m.top + self.motion_limits.clearance, -np.inf)
        forecast = replace(forecast, required=np.maximum(forecast.required, floor))
        return clock(line, left, self.goal, forecast, corridor=self.corridor_guide is not None)

    def _verify(self, state, time, m, left):
        if (
            m.hold_reason
            or not m.visible.any()
            or self.look_yaw is not None
            or self.guide is not None
        ):
            return None, "sensor hold"
        if np.linalg.norm(left[0] - state.position) > self.policy.deviation:
            return None, "deviation"
        if self.fresh:
            pair = self._propose(state, time, m, left)
            if pair is None:
                return None, "local planner"
            ref, seam = pair
            age = 0.0
        else:
            if time - self.published > PERIOD + 1e-7:
                return None, "missed renewal"
            ref = self.revision.reference
            seam = None
            age = time - self.revision.time
        volume = CostVolume(
            m,
            self.motion_limits,
            self.policy.weights,
            self.mission,
            self.hazard,
            topology=bool(self.policy.event_horizon),
            defer_soft=True,
            observer_position=state.position,
        )
        env = volume.envelope
        # Preview only known conflicts up to the 200 m sensor footprint.
        # This test can veto an intent. Its result never certifies a release.
        # In particular free space beyond the camera has not been measured.
        first = round(age / STEP)
        future = ref.position[first:]
        if len(future) > 1:
            travel = np.cumsum(np.linalg.norm(np.diff(future[:, :2], axis=0), axis=1))
            count = min(len(travel), int(np.searchsorted(travel, 200.0)) + 1)
            known_conflicts = Envelope(
                m.grid, np.where(m.known | volume.excluded, env.required, -np.inf), env.limits
            )
            if not hull_clear(known_conflicts, ref._hulls[first : first + count]):
                return None, "new risk"
        if not env.clear(state.position, left[0]):
            return None, "tracking offset"
        grant = reserve(ref, age, env)
        if grant is None:
            return None, "blocked"
        # Review a small soft-risk shell every sensor tick. Rejecting a
        # preview only asks the ordinary A* to price that shell and detour
        # or accept a legal close pass. It never creates a hard exclusion.
        band = self.policy.weights.influence
        if band > 0:
            dist = point_distances(
                m.grid,
                np.where(m.known, m.top, -np.inf),
                grant.motion.position,
                radius=self.motion_limits.radius,
                span=band,
            )
            if dist.min() < 0.4 * band:
                return None, "new risk"
        return (ref, seam, grant), ""

    def decide(self, state, time, m, change):
        # A plain observation has no posterior interval. A newly observed
        # high return may be larger than the legacy rolling average. Honour
        # it immediately for both the permit and the fallback local search.
        # The paired sensor already supplies a bounded upper surface.
        patch = m.visible & (m.count == 0) & (m.mean > m.top)
        if patch.any():
            m = copy(m)
            m.top = np.where(patch, m.mean, m.top)
        if not self.fresh and self.allow is None:
            return super().decide(state, time, m, change)
        old, age = self.released(time)
        left = (
            old.sample(age)
            if old
            else (np.asarray(state.position), np.asarray(state.velocity), np.zeros(3))
        )
        result, why = self._verify(state, time, m, left)
        if result is None:
            if self.route_record is not None:
                self.route_record["fallback"] = [float(time), why]
            self.breaks.append((time, why))
            if self.allow is not None:
                self.revision = replace(self.revision, reference=old, time=self.published)
                self.horizon = None
                self.new_goal_reason = why
                self.retry_after = 0.0
            self.fresh = False
            self.allow = None
            return super().decide(state, time, m, change)
        ref, seam, grant = result
        gap = max(jumps(left, grant.motion.sample(0.0)))
        if gap > 1.0e-5:
            raise RuntimeError("discontinuous renewal")
        self.observations += 1
        self.allow, self.published = grant, time
        self.route_record["accepted"] = True
        evidence = dict(
            t=float(time),
            shared=grant.shared,
            duration=grant.motion.duration,
            terminal=grant.terminal,
            join=gap,
            stop=grant.motion.position[-1].tolist(),
            final_v=float(np.linalg.norm(grant.motion.velocity[-1])),
            final_a=float(np.linalg.norm(grant.motion.acceleration[-1])),
        )
        self.ledger.append(evidence)
        self.route_record["checks"].append(evidence)

        def memory(v):
            return sum(w.nbytes for w in vars(v).values() if isinstance(w, np.ndarray))

        self.guide_bytes = (
            self.readings.nbytes
            + self.fence.nbytes
            + (0 if self.corridor_guide else self.course.nbytes)
            + memory(ref)
            + memory(grant.motion)
        )
        if not self.fresh:
            return None
        self.proposals += 1
        self.fresh = False
        self.new_goal_reason = None
        self.horizon = None
        target = Plan(
            grant.motion.position[[0, -1]],
            [],
            grant.motion.duration,
            0,
            0,
            not grant.terminal,
            self.goal,
            0.0,
        )
        # The ledger keeps the nominal reference for analysis. Only the
        # short grant can be passed to the controller.
        self.revision = Revision(
            time, "checkpoint" if old else "initial", target, ref, seam if old else None
        )
        return self.revision
