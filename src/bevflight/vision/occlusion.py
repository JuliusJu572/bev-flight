"""Slow along an existing curve when the stopping sight distance shrinks.

All ranges use the current flight's measured envelope. A previous patrol
may guide the *shape* of a long bend, but cannot certify motion. This is
a simulation study. The clock change itself counts as a new plan.
"""

from __future__ import annotations

from dataclasses import replace
from math import ceil, sqrt

import numpy as np

from ..bezier import dynamic_mask, hull_clear
from ..costs import CostVolume, point_distances
from ..geometry import Envelope
from ..stitch import Seam, jumps
from ..trajectory import Trajectory, evaluate
from .detour import conflicts, constrained, field, index_line
from .elastic import ElasticCourse, fit
from .line_guard import PERIOD, STEP, reserve
from .passages import envelope
from .renewal import exposure, first_alert


def sight_distance(speed, limits, periods=2):
    """A proposal trigger. Only the full swept brake can authorise a flight."""
    return speed * (periods * PERIOD + limits.accel / limits.jerk) + speed**2 / (2 * limits.accel)


def phase(ticks, rise, fraction, hold):
    """Integrate two cubic speed ramps, with zero acceleration at each end.

    Input and output time are in controller ticks. Rate is dimensionless
    and its derivative is per second. Extend the hold by less than one
    tick of *lost* time so the untouched suffix can be copied exactly.
    """
    if rise <= 0 or hold < 0 or not 0 <= fraction < 1 or ticks < 0:
        raise ValueError("invalid clock request")
    slip = ceil((1 - fraction) * (rise + hold))
    wait = slip / (1 - fraction) - rise
    count = ceil(2 * rise + wait)
    if count > ticks + slip:
        return None
    x = np.arange(count, dtype=float)
    elapsed = x.copy()
    rate = np.ones(count)
    accel = np.zeros(count)
    for offset, weight in ((0.0, fraction - 1), (rise + wait, 1 - fraction)):
        u = np.clip((x - offset) / rise, 0.0, 1.0)
        elapsed += weight * (rise * (u**3 - 0.5 * u**4) + np.maximum(0.0, x - offset - rise))
        rate += weight * u * u * (3 - 2 * u)
        accel += weight * 6 * u * (1 - u) / (rise * STEP)
    return elapsed, rate, accel, slip


def retime(curve, start, rise, fraction, hold):
    """Preserve p, v, a at handoff and rejoin the exact original clock later.

    The interpolant after resampling may differ slightly between samples.
    The caller must recheck both the dynamics and swept clearance.
    """
    if curve.dt != STEP or start < 0 or start >= len(curve.position):
        raise ValueError("invalid insertion tick")
    warp = phase(len(curve.position) - 1 - start, rise, fraction, hold)
    if warp is None:
        return None
    elapsed, rate, slope, slip = warp
    elapsed += start
    i = np.minimum(elapsed.astype(int), len(curve.position) - 2)
    p, v, a = evaluate(curve._coefficients[i], (elapsed - i)[:, None], STEP)
    a = a * rate[:, None] ** 2 + v * slope[:, None]
    v = v * rate[:, None]

    def join(modified, old):
        modified[0] = old[start]
        return np.concatenate((modified, old[start + len(modified) - slip :]))

    return Trajectory(
        STEP,
        join(p, curve.position),
        join(v, curve.velocity),
        join(a, curve.acceleration),
        "slower clock",
        integrate_velocity=True,
    )


def alternatives(ref, index, env, rates, hold):
    """One independently bounded candidate for each desired speed ratio."""
    limits = env.limits
    for ratio in rates:
        for rise in range(6, 81, 2):
            new = retime(ref, index, rise, ratio, hold)
            if new is None:
                break
            delta = np.diff(new.acceleration[: rise + 1], axis=0)
            if np.linalg.norm(delta, axis=1).max() > limits.jerk * STEP:
                continue
            if dynamic_mask(new._hulls, np.full(len(new._hulls), STEP), limits).all():
                grant = reserve(new, 0.0, env)
                if grant and hull_clear(env, grant.motion._hulls):
                    yield new, grant, rise, ratio
                break


def forecast(grid, readings, m, limits, fence):
    prior = envelope(grid, readings, limits, fence)
    live = np.where(m.known, m.top + limits.clearance, -np.inf)
    return replace(prior, required=np.maximum(prior.required, live))


def covered_course(grid, state, jet, navigator, m, mask, env):
    """Seek a connected, measured alternative at a blind, level passage.

    A wider opening is tried first, never required. The original legal
    line remains available even if the last proposal fails. A missing
    cell elsewhere is not a reason to replace a visible course.
    """
    lim = navigator.motion_limits
    job, weak = field(
        grid,
        state.position,
        state.yaw,
        navigator.goal,
        lim,
        navigator.fence,
        navigator.readings,
        navigator.corridor_guide,
        gap=navigator.gap,
    )
    prices, start, end, yaw, turn = job
    for margin in (grid.cell / 2, 0.26 * grid.cell, 0.0):
        clear = mask & ~navigator.fence & (env.required + margin < lim.z_max)
        answer = constrained(prices, clear, start, end, yaw, turn)
        if answer is None:
            continue
        line = index_line(grid, answer.chain, weak)
        for length in (36.0, 20.0, 12.0):
            pair = fit(
                line,
                jet,
                navigator.goal,
                env,
                scale=length,
                guard=margin + 0.1,
                pad=grid.cell / 4,
                drift=10.0 if navigator.corridor_guide is not None else 16.0,
            )
            if pair:
                return (
                    pair,
                    line,
                    dict(
                        heading_pops=answer.heading_pops,
                        cost=answer.price,
                        length=line.length,
                        span_m=length,
                        preference_m=margin,
                    ),
                )
    return None


class Sightline(ElasticCourse):
    """Keep the same direction through a slowdown for a partially hidden bend."""

    # First try a smaller speed adjustment. The wide profile gate uses two
    # observation intervals. A live slowdown uses one because the old
    # command already includes a complete emergency stop.
    rates = (0.6, 0.4, 0.2, 0.0)
    hold = 40
    periods = 1
    # A terminal handoff to local search remains available after this cap.
    limit = 8

    def decide(self, state, time, m, change):
        event = super().decide(state, time, m, change)
        if (
            event is not None
            and self.route_record
            and self.route_record.get("retime")
            and self.route_record["time"] == time
            and self.allow is not None
        ):
            self.revision = replace(event, reason="sight distance")
            return self.revision
        return event

    def _fast(self):
        lim = self.motion_limits
        return sight_distance(lim.cruise, lim) > 100

    def _propose(self, state, time, m, left):
        base = super()._propose(state, time, m, left)
        self.adjustments = 0
        lim = self.motion_limits
        if not self._fast() or lim.z_min != lim.z_max:
            return base
        mask = (self.readings.count > 0) | m.known
        env = forecast(m.grid, self.readings, m, lim, self.fence)
        suspect = ~mask | (env.required >= lim.z_max)
        crossed = conflicts(m.grid, self.course.points, suspect, lim.radius)
        if not crossed:
            return base
        better = covered_course(m.grid, state, left, self, m, mask, env)
        if better is None:
            return base
        pair, line, stats = better
        self.course = line
        if self.corridor_guide is not None:
            self.corridor_guide.ribbon = line
        self.guide_bytes = (
            self.readings.nbytes + self.fence.nbytes + (0 if self.corridor_guide else line.nbytes)
        )
        self.route_record["measured_bend"] = dict(
            stats, suspects=len(crossed), previous_s=base[0].duration if base else None
        )
        return pair

    def _verify(self, state, time, m, left):
        result, why = super()._verify(state, time, m, left)
        if (
            not self._fast()
            or self.fresh
            or (result is None and why != "blocked")
            or self.adjustments >= self.limit
        ):
            return result, why
        lim = self.motion_limits
        ref = self.revision.reference
        age = time - self.revision.time
        i = round(age / STEP)
        v = float(np.linalg.norm(ref.velocity[i])) if i < len(ref.velocity) else 0.0
        if i >= len(ref.velocity) - 1 or (
            result is not None
            and (v < 2.0 or (self.route_record.get("retime") and age < self.hold * STEP))
        ):
            return result, why

        volume = CostVolume(
            m,
            lim,
            self.policy.weights,
            self.mission,
            self.hazard,
            topology=bool(self.policy.event_horizon),
            defer_soft=True,
            observer_position=state.position,
        )
        env = volume.envelope
        threshold = sight_distance(v, lim, self.periods)
        # The look-ahead check can be cheaper when the old release is valid.
        distance = first_alert(env, ref, i, reach=threshold if result is not None else 200.0)
        if result is not None and (distance is None or distance > threshold):
            return result, why
        visible = Envelope(m.grid, np.where(m.known | volume.excluded, env.required, -np.inf), lim)
        if not env.clear(state.position, left[0]) or first_alert(visible, ref, i) is not None:
            return result, why
        prior = forecast(m.grid, self.readings, m, lim, self.fence)
        band = self.policy.weights.influence
        cap = sqrt(2 * max(lim.radius, 0.1) / lim.turn_accel)
        for path, grant, rise, rate in alternatives(ref, i, env, self.rates, self.hold):
            if not path.clear(prior):
                continue
            d = point_distances(
                m.grid,
                np.where(m.known, m.top, -np.inf),
                grant.motion.position,
                radius=lim.radius,
                span=band,
            )
            cost = exposure(d, band)
            if cost >= cap:
                continue
            # Keep the parent's original decision if the proposal fails. If
            # accepted, record both alternatives under a single new order.
            join = jumps(left, path.sample(0.0))
            if max(join) > 1.0e-5:
                continue
            previous = self.route_record.get("alerts", [])
            superseded = previous.pop() if previous and previous[-1]["t"] == time else None
            self.warning_streak = 0
            self.adjustments += 1
            self.fresh = True
            self.route_record = dict(
                time=float(time),
                cost=0.0,
                points=len(path.position),
                length=float(np.linalg.norm(np.diff(path.position, axis=0), axis=1).sum()),
                heading_pops=0,
                relaxed_pops=0,
                accepted=False,
                checks=[],
                fallback=None,
                retime=dict(
                    rate=rate,
                    ramp_s=rise * STEP,
                    delay_s=path.duration - (ref.duration - age),
                    trigger_m=threshold,
                    unseen_m=distance,
                    prior=why or "valid",
                    displaced=superseded,
                    risk_s=cost,
                    switch_s=cap,
                    entry_speed=v,
                ),
            )
            self.orders.append(self.route_record)
            return (path, Seam(join, join, 0.0, 0.0, "clock"), grant), ""
        return result, why
