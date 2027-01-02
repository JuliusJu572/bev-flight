"""Repair a soft course that passes through a measured obstruction.

A survey can suggest different ways around a ridge. It never certifies
a prefix for execution. The ordinary local 3D planner and stop verifier
remain responsible for every commanded movement.
"""

from __future__ import annotations

from dataclasses import replace
from heapq import heappop, heappush
from math import hypot, inf

import numpy as np

from ..bezier import dynamic_mask
from ..costs import DIRECTIONS, shift
from ..geometry import crossed_cells
from ..intent import index_line
from ..planner import _dijkstra, heading, turn_units
from ..stitch import stitch
from ..trajectory import _scale, _timed_polyline, fair_curve
from .course import Quote
from .launch_guard import GuardedPassage
from .line_guard import STEP
from .lookahead import field
from .passages import altitude, at_clock, clock, envelope


def edges(cost, clear):
    """Cell-centre guidance, with both side cells required at diagonal corners."""
    if (
        cost.shape != clear.shape
        or clear.dtype != bool
        or not np.isfinite(cost).all()
        or cost.min() <= 0
    ):
        raise ValueError("invalid guidance grid")
    moves = []
    for dx, dy in DIRECTIONS:
        valid = clear & shift(clear, dx, dy, False)
        if dx and dy:
            valid &= shift(clear, dx, 0, False) & shift(clear, 0, dy, False)
        weight = 0.5 * hypot(dx, dy) * (cost + shift(cost, dx, dy, 0))
        moves.append((dx + dy * clear.shape[1], np.where(valid, weight, inf).ravel()))
    return moves


def constrained(cost, clear, start, goal, yaw, turn):
    """A* on (x,y,incoming direction) using the exact heading-free relaxation.

    A failure to connect the two ends of this *proposal* only returns None.
    The local planner is still free to discover a route from new observations.
    """
    w = clear.shape[1]
    sx, sy = start
    gx, gy = goal
    if not clear[sy, sx] or not clear[gy, gx]:
        return None
    moves = edges(np.asarray(cost, dtype=np.float64), clear)
    seeds = np.full(cost.shape, inf)
    seeds[gy, gx] = 0.0
    tail = _dijkstra(seeds, moves).ravel()
    source = sy * w + sx
    finish = gy * w + gx
    if not np.isfinite(tail[source]):
        return None
    begin = (source, heading(yaw))
    best = {begin: 0.0}
    parents = {}
    queue = [(float(tail[source]), 0.0, begin)]
    expanded = 0
    while queue:
        _, score, k = heappop(queue)
        if score > best[k] + 1e-9:
            continue
        expanded += 1
        node, h = k
        if node == finish:
            found = []
            while True:
                found.append((k[0] % w, k[0] // w))
                if k == begin:
                    break
                k = parents[k]
            return Quote(np.asarray(found[::-1], dtype=np.int32), score, heading_pops=expanded)
        for j, (step, prices) in enumerate(moves):
            price = float(prices[node])
            if price == inf:
                continue
            v = node + step
            g = score + price + turn * turn_units(h, j)
            neighbor = (v, j)
            if g + 1e-9 < best.get(neighbor, inf):
                best[neighbor] = g
                parents[neighbor] = k
                heappush(queue, (g + float(tail[v]), g, neighbor))
    return None


def conflicts(grid, points, blocked, radius):
    if not 0 <= radius < 0.5 * grid.cell:
        raise ValueError("course repair requires a footprint fitting inside one cell")
    return {
        (x, y)
        for a, b in zip(points, points[1:], strict=False)
        for x, y, _, _ in crossed_cells(grid, a, b, radius)
        if not grid.contains(x, y) or blocked[y, x]
    }


def repair(grid, state, goal, limits, fence, readings, follow, observed, upper, points, *, gap):
    """Check for a path above known solid columns, across the original flight band.

    First seek a connected measured alternative. Allow an unknown in the
    proposal only if that fails. The 5 m near-obstacle price is always soft.
    """
    peak = limits.levels[-1]
    old = readings.count > 0
    known = old | observed
    high = readings.surface_dm.astype(float) / 10
    high = np.maximum(np.where(old, high, -np.inf), np.where(observed, upper, -np.inf))
    blocked = fence | (known & (high + limits.clearance >= peak))
    hits = conflicts(grid, points, blocked, limits.radius)
    if not hits:
        return None
    job, weak = field(
        grid, state.position, state.yaw, goal, limits, fence, readings, follow, gap=gap
    )
    costs, start, end, yaw, turn = job
    for measured in (True, False):
        free = ~blocked & known if measured else ~blocked
        result = constrained(costs, free, start, end, yaw, turn)
        if result is None:
            continue
        line = index_line(grid, result.chain, weak)
        if conflicts(grid, line.points, blocked, limits.radius):
            raise ValueError("disconnected proposal")
        return line, result, measured, len(hits)
    return None


def narrow(line, left, goal, forecast):
    """Reduce the smoothing length in cell-sized bends.

    The polyline can be valid while a resampled turning span crosses a
    corner. Test both the geometric route and every timed span. A successful
    proposal is still an intent, never a release on the survey alone.
    """
    limits = forecast.limits
    raw = altitude(line.points, forecast, left[0], goal)
    if raw is None or line.length < 55:
        return None
    for width in (0.7, 0.5, 0.3):
        path = fair_curve(raw, left[1], width * forecast.grid.cell, 0.85 * forecast.grid.cell)
        if path is None or np.any(np.linalg.norm(np.diff(path, axis=0), axis=1) < 1e-5):
            continue
        if limits.z_max > limits.z_min:
            path = altitude(path[:, :2], forecast, left[0], goal)
        if path is None or not forecast.clear_path(path):
            continue
        p = _timed_polyline(
            path, limits, left[1], STEP, steady=True, dense=True, peak_window_scale=1.72
        )
        ref = at_clock(_scale(p, limits, STEP, "detour proposal"))
        if ref.duration * min(limits.target, 12) > max(115, 2.45 * line.length) or not ref.clear(
            forecast
        ):
            continue
        pair = stitch(left, ref, forecast, steady=True)
        if pair is None:
            continue
        motion, seam = pair
        if not motion.clear(forecast):
            continue
        if dynamic_mask(motion._hulls, np.full(len(motion._hulls), STEP), limits).all():
            return replace(motion, integrate_velocity=True), seam
    return None


class Detour(GuardedPassage):
    """Only reconsider a rejected course that crosses the measured ceiling."""

    def _propose(self, state, time, m, left):
        result = super()._propose(state, time, m, left)
        if result is not None:
            return result
        observed = m.known & (m.count > 0)
        fixed = repair(
            m.grid,
            state,
            self.goal,
            self.motion_limits,
            self.fence,
            self.readings,
            self.corridor_guide,
            observed,
            m.top,
            self.course.points,
            gap=self.gap,
        )
        if fixed is None:
            return None
        line, answer, measured, count = fixed
        self.course = line
        if self.corridor_guide is not None:
            self.corridor_guide.ribbon = line
        self.guide_bytes = (
            self.readings.nbytes + self.fence.nbytes + (0 if self.corridor_guide else line.nbytes)
        )
        self.route_record["detour"] = dict(
            conflicts=count,
            measured=measured,
            length=line.length,
            price=answer.price,
            expanded=answer.heading_pops,
        )
        prior = envelope(m.grid, self.readings, self.motion_limits, self.fence)
        floor = np.where(m.known, m.top + self.motion_limits.clearance, -np.inf)
        prior = replace(prior, required=np.maximum(prior.required, floor))
        result = clock(line, left, self.goal, prior, corridor=self.corridor_guide is not None)
        if result is not None or not self.allow_tighter:
            return result
        self.route_record["detour"]["subcell_fit"] = True
        return narrow(line, left, self.goal, prior)

    allow_tighter = False


class SubcellStudy(Detour):
    """Diagnostic only. A feasible tighter fit can hurt transfer to local A*."""

    allow_tighter = True


class TailStudy(SubcellStudy):
    """Diagnostic only. Price the remaining flight around observed obstacles."""

    def _price(self, time, state, volume):
        # Compute only on events where the local planner has requested a
        # new horizon. A previously unmeasured ridge can separate two
        # points which look adjacent to a nearest-point progress lookup.
        rec = self.route_record and self.route_record.get("detour")
        if not rec:
            return super()._price(time, state, volume)
        g = volume.grid
        s = g.index(*state.position[:2])
        end = g.index(*self.goal[:2])
        field_cost = np.ones(g.shape, dtype=np.float64)
        blocked = volume.excluded | (volume.surface & (volume.envelope.required > volume.z[-1]))
        old = self.readings.count > 0
        blocked |= old & (self.readings.surface_dm >= 10 * volume.z[-1])
        field_cost += 0.35 * ~old
        seeds = np.full(g.shape, np.inf)
        seeds[end[1], end[0]] = 0.0
        cost = g.cell * _dijkstra(seeds, edges(field_cost, ~blocked))
        current = cost[s[1], s[0]]
        rec.setdefault("estimates", []).append(
            [float(time), round(float(current), 2) if np.isfinite(current) else None]
        )
        if not np.isfinite(current):
            return super()._price(time, state, volume)
        x, y = g.axes()
        straight = np.hypot(x[None, :] - self.goal[0], y[:, None] - self.goal[1])
        delta = np.minimum(300.0, np.maximum(0.0, cost - straight))
        reverse = np.minimum(120.0, np.maximum(0.0, cost - current))
        slow = 1 / volume.speed + volume.weights.unknown
        extra = slow * (1.35 * delta + 2 * reverse)
        volume.prepare()
        wide = np.maximum(0, self.course.distance - 10.0)
        volume.extra += 0.65 * wide**2 / (wide**2 + 24**2)
        self.recent *= np.exp(-max(0.0, time - self.last_attempt) / 14.0)
        self.last_attempt = time
        self.temporary = extra
        self.recent += extra
