"""Re-use a level survey line while rechecking the right to continue.

This experiment is deliberately limited to straight strips and complete stops
over a static simulated map. A long jerk-limited profile is an *intent*. The
tracker only receives a short, swept prefix followed by a checked stop. The
guard is renewed every sensor period. The full A* navigator takes over the
rest of a leg on obstruction, material risk, drift or insufficient evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..bezier import dynamic_mask, hull_clear
from ..costs import CostVolume, point_distances
from ..cruise import _fit
from ..navigation import Navigator, Revision
from ..planner import Plan
from ..stitch import Seam, jumps, turning_stop
from ..trajectory import Trajectory

STEP = 0.1
PERIOD = 1.0


@dataclass(frozen=True)
class Permit:
    motion: Trajectory
    shared: float
    terminal: bool


def intent(jet, goal, limits):
    """Generate a continuous rest-ending clock, without claiming free space."""
    if limits.z_min != limits.z_max or abs(goal[2] - limits.z_max) > 1e-5:
        raise ValueError("guarded lines need a fixed altitude")
    if abs(jet[0][2] - goal[2]) > 1e-5 or max(abs(jet[1][2]), abs(jet[2][2])) > 1e-5:
        raise ValueError("non-level survey start")
    if np.linalg.norm(np.subtract(jet[0], goal)) < 20:
        return None
    for fields in _fit(jet, np.asarray(goal), limits, STEP):
        curve = Trajectory(STEP, *fields, "survey intent", integrate_velocity=True)
        if dynamic_mask(curve._hulls, np.full(len(curve._hulls), STEP), limits).all():
            return curve
    return None


def reserve(ref, elapsed, env):
    """Verify every interpolated span and provide a finite stopping trajectory.

    Truncating at a sensor tick keeps position, velocity and acceleration
    identical at renewal. If data stop arriving, the released command
    sequence ends at rest within the last measured envelope.
    """
    start = round(elapsed / STEP)
    if abs(start * STEP - elapsed) > 1e-6 or start < 0 or ref.dt != STEP:
        raise ValueError("use control-clock samples")
    end = len(ref.position) - 1
    if start >= end:
        if env.clear(ref.position[-1], ref.position[-1]):
            return Permit(
                Trajectory(
                    STEP,
                    np.repeat(ref.position[-1:], 2, axis=0),
                    np.zeros((2, 3)),
                    np.zeros((2, 3)),
                    "survey hold",
                    True,
                ),
                0.0,
                True,
            )
        return None
    # When near the real stop, prefer verifying the exact remaining clock.
    if end - start <= round(13 / STEP) and hull_clear(env, ref._hulls[start:]):
        motion = Trajectory(
            STEP,
            ref.position[start:],
            ref.velocity[start:],
            ref.acceleration[start:],
            "verified arrival",
            True,
        )
        return Permit(motion, motion.duration, True)
    # Authorise at least one sensor period. Extra lookahead can help when
    # a rising acceleration is about to flatten and a stop fits more easily.
    for seconds in (PERIOD, PERIOD + 0.5, PERIOD + 1.0):
        k = start + round(seconds / STEP)
        if k >= end or not hull_clear(env, ref._hulls[start:k]):
            return None
        stop = turning_stop((ref.position[k], ref.velocity[k], ref.acceleration[k]), env, STEP)
        if stop is None:
            continue

        def join(col, k=k, stop=stop):
            return np.vstack((getattr(ref, col)[start:k], getattr(stop, col)))

        motion = Trajectory(
            STEP,
            *(join(col) for col in ("position", "velocity", "acceleration")),
            "verified prefix + stop",
            True,
        )
        if not np.allclose(motion._hulls[: k - start], ref._hulls[start:k], atol=1e-8, rtol=0):
            raise RuntimeError("changed prefix")
        return Permit(motion, seconds, False)
    return None


class GuardedNavigator(Navigator):
    def __init__(self, grid, goal, limits, policy, mission):
        if mission.rules or limits.z_min != limits.z_max:
            raise ValueError("this comparison is for level mapping patrols")
        super().__init__(grid, goal, limits, policy, mission)
        self.allow = None
        self.published = 0.0
        self.checks = []
        self.next_strip = True
        self.failures = []

    def retarget(self, goal, reason, *, guide=None):
        self.next_strip = True
        super().retarget(goal, reason, guide=guide)

    def released(self, time):
        if self.allow is not None:
            return self.allow.motion, time - self.published
        if self.revision:
            return self.revision.reference, time - self.revision.time
        return None, 0.0

    def control(self, state, time):
        if self.allow is not None:
            return self.track(state, time, self.allow.motion, self.published)
        return super().control(state, time)

    def _admit(self, state, time, m, jet):
        if m.hold_reason or not m.visible.any() or self.look_yaw is not None:
            return None, "sensor hold"
        if np.linalg.norm(jet[0] - state.position) > self.policy.deviation:
            return None, "deviation"
        starting = self.next_strip
        if starting:
            ref = intent(jet, self.goal, self.motion_limits)
            if ref is None:
                return None, "clock unavailable"
            elapsed = 0.0
        else:
            ref = self.revision.reference
            elapsed = time - self.revision.time
            if time - self.published > PERIOD + 1e-7:
                return None, "missed renewal"
        volume = CostVolume(
            m,
            self.motion_limits,
            self.policy.weights,
            self.mission,
            self.hazard,
            defer_soft=True,
            observer_position=state.position,
        )
        env = volume.envelope
        if not env.clear(state.position, jet[0]):
            return None, "tracking offset"
        permit = reserve(ref, elapsed, env)
        if permit is None:
            return None, "blocked"
        # Potential collisions retain a finite price in A*. Delegate the
        # choice to that planner instead of making the soft band impassable.
        band = self.policy.weights.influence
        if band > 0:
            d = point_distances(
                m.grid,
                np.where(m.known, m.top, -np.inf),
                permit.motion.position,
                radius=self.motion_limits.radius,
                span=band,
            )
            if d.min() < 0.4 * band:
                return None, "new risk"
        return (ref, permit), ""

    def decide(self, state, time, m, change):
        if not self.next_strip and self.allow is None:
            return super().decide(state, time, m, change)
        old, age = self.released(time)
        jet = (
            old.sample(age)
            if old
            else (np.asarray(state.position), np.asarray(state.velocity), np.zeros(3))
        )
        result, reason = self._admit(state, time, m, jet)
        if result is None:
            self.failures.append((time, reason))
            # Only a previously authorised trajectory can be given to the
            # original C² handoff. The unknown intent is discarded.
            if self.allow is not None:
                self.revision = replace(self.revision, reference=old, time=self.published)
            self.allow = None
            self.next_strip = False
            self.horizon = None
            self.new_goal_reason = reason
            self.retry_after = 0.0
            return super().decide(state, time, m, change)
        ref, permit = result
        self.observations += 1
        self.allow, self.published = permit, time
        delta = jumps(jet, permit.motion.sample(0.0))
        if max(delta) > 1e-5:
            raise RuntimeError("a renewed guard altered the outgoing jet")
        self.checks.append(
            (
                time,
                permit.shared,
                permit.motion.duration,
                permit.terminal,
                max(delta),
                *permit.motion.position[-1],
                np.linalg.norm(permit.motion.velocity[-1]),
                np.linalg.norm(permit.motion.acceleration[-1]),
            )
        )
        if not self.next_strip:
            return None
        self.next_strip = False
        self.proposals += 1
        self.horizon = None
        self.new_goal_reason = None
        seam = Seam(delta, delta, 0.0, 0.0, "stationary handoff") if old else None
        # This plan records just the permitted segment at adoption. The
        # unchanged intent is for audit. control() never tracks its blind part.
        plan = Plan(
            permit.motion.position[[0, -1]],
            [],
            permit.motion.duration,
            0,
            0,
            not permit.terminal,
            self.goal,
            0.0,
        )
        self.revision = Revision(time, "checkpoint" if old else "initial", plan, ref, seam)
        return self.revision
