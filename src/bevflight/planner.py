"""Relaxed reverse Dijkstra and A* with altitude, yaw and incoming motion."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import atan2, hypot, inf, isfinite, pi

import numpy as np

from .comfort import transition_table
from .costs import DIRECTIONS, CostVolume, shift
from .geometry import crossed_cells
from .model import EPS, XYZ, FlightState

Node = tuple[int, int, int, int, int]  # x, y, height index, yaw bin, velocity code


class NoPath(RuntimeError):
    """No executable local path, invalid endpoint, or exhausted search budget."""


def heading(yaw: float) -> int:
    return round(yaw * 4 / pi) % 8


def turn_units(a: int, b: int) -> int:
    return min((a - b) % 8, (b - a) % 8) ** 2


@dataclass(frozen=True)
class Plan:
    points: np.ndarray  # executable, includes the actual current position
    nodes: list[Node]
    cost: float
    expanded: int
    candidates: int
    frontier: bool
    goal: XYZ
    tail_cost: float
    indirect: bool = False
    comfort_cost: float = 0.0


def _dijkstra(seeds: np.ndarray, moves) -> np.ndarray:
    """A planar, multi-source lower bound. Edges encode forward arrival cost."""
    dist = seeds.ravel().tolist()
    queue = [(dist[i], int(i)) for i in np.flatnonzero(np.isfinite(dist))]
    heapify(queue)
    while queue:
        d, i = heappop(queue)
        if d > dist[i]:
            continue
        for offset, weight in moves:
            if weight[i] == inf:
                continue
            j = i + offset
            candidate = d + weight[i]
            if candidate < dist[j]:
                dist[j] = candidate
                heappush(queue, (candidate, j))
    return np.array(dist).reshape(seeds.shape)


def reverse_dijkstra(
    volume: CostVolume, seeds: np.ndarray, level: int | None = None
) -> np.ndarray:
    """Collapse altitude at a fixed peak. Drop heading and vertical costs."""
    k = -1 if level is None else level
    z = volume.z[k] + EPS
    multiplier = 1.0 if level is None else 1.0 + volume.extra[k]
    moves = []
    for a in volume.moves:
        if a.dk:
            continue
        # At constant altitude, feasibility is symmetric but cost is not.
        # The current reverse-search node is the forward arrival cell.
        cost = np.where(a.minimum <= z, a.duration * multiplier, inf)
        moves.append((a.dx + a.dy * volume.grid.width, cost.ravel().tolist()))
    return _dijkstra(seeds, moves)


def optimistic_tail(v: CostVolume, gx: int, gy: int) -> np.ndarray:
    """Detour estimate for frontiers facing a known barrier.

    Detour around barriers on a tentative 2D map. Unknown cells count toward
    the cost, but never become part of the executable path.
    """
    g = v.grid
    open_cell = ~(v.excluded | (v.surface & (v.envelope.required > v.z[-1] + EPS)))
    moves = []
    for dx, dy in DIRECTIONS:
        free = open_cell & shift(open_cell, dx, dy, False)
        if dx and dy:
            free &= shift(open_cell, 0, dy, False) & shift(open_cell, dx, 0, False)
        distance = np.where(free, hypot(dx, dy) * g.cell, inf)
        moves.append((dx + dy * g.width, distance.ravel().tolist()))
    seeds = np.full(g.shape, inf)
    seeds[gy, gx] = 0.0
    return _dijkstra(seeds, moves)


def _peak_bound(
    v: CostVolume,
    seeds: np.ndarray,
    min_tail: np.ndarray,
    target: float,
    frontier: bool,
    baseline: np.ndarray,
) -> np.ndarray:
    """Minimise the lower bound over possible maximum remaining heights.

    The upper level of each bucket relaxes geometry and proximity costs. Its
    lower level underestimates the unavoidable climb/descent. Taking the min
    across buckets therefore cannot overestimate the optimal remaining cost.
    """
    lim = v.limits
    horizontal = 2**0.5 * v.grid.cell / v.speed
    excess_up = max(0.0, 1.0 / lim.climb - horizontal / lim.dz)
    excess_down = 0.0 if frontier else max(0.0, 1.0 / lim.descend - horizontal / lim.dz)
    n = len(v.z)
    result = np.full_like(baseline, inf)
    # Using at most six planar passes bounds the extra work on fine z grids.
    for group in np.array_split(np.arange(n), min(n, 6)):
        lo, hi = int(group[0]), int(group[-1])
        if not frontier and v.z[hi] + EPS < target:
            continue
        allowed = (min_tail <= v.z[hi] + EPS) & np.isfinite(seeds)
        if not allowed.any():
            continue
        d = reverse_dijkstra(v, np.where(allowed, seeds, inf), hi)
        peak = np.maximum(v.z[: hi + 1], max(v.z[lo], target if not frontier else -inf))
        up = peak - v.z[: hi + 1]
        down = np.maximum(0.0, peak - target)
        extra = (
            (up + abs(peak - target)) * v.weights.vertical + up * excess_up + down * excess_down
        )
        result[: hi + 1] = np.minimum(result[: hi + 1], d[None] + extra[:, None, None])
    return np.maximum(result, baseline)


def _turn_bound(v: CostVolume, gx: int, gy: int) -> np.ndarray:
    """At least one step must supply each missing signed coordinate."""
    h = np.arange(8)

    # A sequence of unit turns costs no more than one squared-bin turn.
    def bins(target):
        offset = np.abs(h - target)
        return np.maximum(0, np.minimum(offset, 8 - offset) - 1)[:, None, None]

    y, x = np.indices(v.grid.shape)
    x_bound = np.where(x < gx, bins(0), np.where(x > gx, bins(4), 0))
    y_bound = np.where(y < gy, bins(2), np.where(y > gy, bins(6), 0))
    return np.maximum(x_bound, y_bound) * v.weights.turn


def _frontiers(v: CostVolume, gx: int, gy: int, sx: int, sy: int) -> np.ndarray:
    """Known cells adjacent to unobserved in-map space toward the goal."""
    yy, xx = np.indices(v.grid.shape)
    candidates = np.zeros(v.grid.shape, dtype=bool)
    for dx, dy in DIRECTIONS:
        # An out-of-bounds neighbour is never an exploration target.
        unknown = shift(~(v.known | v.excluded), dx, dy, False)
        forward = (gx - xx) * dx + (gy - yy) * dy
        candidates |= unknown & (forward > 0)
    candidates &= v.free[-1]
    candidates[sy, sx] = False
    return candidates


def _tail_heights(v: CostVolume, mask: np.ndarray, goal: XYZ) -> np.ndarray:
    """Lowest departure z that clears *known* columns on a linear continuation.

    For entry/exit fraction t, solve (1-t)*z + t*goal_z >= required.
    Unknown space contributes no evidence of clearance; it is priced separately.
    """
    g = v.grid
    floors = np.full(g.shape, inf)
    for y, x in zip(*mask.nonzero(), strict=True):
        floor = v.limits.z_min
        for i, j, u, t in crossed_cells(g, g.centre(int(x), int(y)), goal, v.limits.radius):
            if not g.contains(i, j):
                floor = inf
                break
            # A ray bound can certify space above it, but is not a surface.
            # Space below that bound stays unknown on the virtual tail.
            if v.excluded[j, i]:
                floor = inf
                break
            if not v.surface[j, i]:
                continue
            required = v.envelope.required[j, i]
            # The derivative of (required - t*goal_z)/(1-t) has constant sign.
            frac = t if required > goal[2] else u
            if frac >= 1.0 - EPS:
                if required > goal[2] + EPS:
                    floor = inf
                    break
            else:
                floor = max(floor, (required - frac * goal[2]) / (1 - frac))
            if floor > v.z[-1] + EPS:
                break
        floors[y, x] = floor
    return floors


def _anchor(v: CostVolume, p) -> tuple[int, int, int]:
    x, y = v.grid.index(*p[:2])
    if not v.grid.contains(x, y) or not v.known[y, x]:
        raise NoPath("anchor outside observed space")
    for k in np.argsort(np.abs(v.z - p[2])):
        if v.free[k, y, x] and v.envelope.clear(p, (*v.grid.centre(x, y), v.z[k])):
            return x, y, int(k)
    raise NoPath("endpoint violates a height, boundary or clearance constraint")


def plan(
    v: CostVolume,
    state: FlightState,
    goal: XYZ,
    *,
    heuristic: bool | str = True,
    max_expansions: int = 200_000,
    frontier_penalty: np.ndarray | None = None,
) -> Plan:
    """Choose a reachable goal or the best frontier plus a priced virtual tail.

    The tail ranks alternatives only. It is never passed to the controller.
    Use heuristic=False to run uniform-cost search on the same graph.
    """
    g, lim, w = v.grid, v.limits, v.weights
    if heuristic not in (True, False, "layered", "planar"):
        raise ValueError("choose layered, planar or False")
    if len(goal) != 3 or not all(map(isfinite, goal)) or not lim.z_min <= goal[2] <= lim.z_max:
        raise NoPath("goal outside altitude band or invalid")
    penalty = np.zeros(g.shape) if frontier_penalty is None else np.asarray(frontier_penalty)
    if penalty.shape != g.shape or not np.isfinite(penalty).all() or (penalty < 0).any():
        raise ValueError("frontier penalty must be a nonnegative finite 2D grid")
    sx, sy, sk = _anchor(v, state.position)
    gx, gy = g.index(*goal[:2])
    if not g.contains(gx, gy):
        raise NoPath("goal outside map")
    start = (sx, sy, sk, heading(state.yaw), 5 if w.comfort else 0)
    seeds = np.full(g.shape, inf)
    frontier = True
    indirect = np.zeros(g.shape, dtype=bool)
    tail_floor = np.full(g.shape, -inf)
    if v.surface[gy, gx] or (v.known[gy, gx] and v.envelope.clear(goal, goal)):
        gx, gy, gk = _anchor(v, goal)
        seeds[gy, gx] = 0
        relaxed = reverse_dijkstra(v, seeds)
        frontier = not np.isfinite(relaxed[sy, sx])
    if frontier:
        mask = _frontiers(v, gx, gy, sx, sy)
        tail_floor = _tail_heights(v, mask, goal)
        xs, ys = g.axes()
        distance = np.hypot(xs[None, :] - goal[0], ys[:, None] - goal[1])
        # An occluded frontier can still be useful. Compare a provisional
        # detour with the straight continuations of *other* frontier cells.
        indirect = mask & (tail_floor > v.z[-1] + EPS)
        if indirect.any():
            via = optimistic_tail(v, gx, gy)
            distance[indirect] = via[indirect]
            tail_floor[indirect] = v.floor[indirect]
        seeds = np.where(mask, distance * (1 / v.speed + w.unknown) + penalty, inf)
        relaxed = reverse_dijkstra(v, seeds)
        if not np.isfinite(relaxed[sy, sx]):
            raise NoPath("no reachable frontier or goal")
    target_z = float(goal[2]) if frontier else float(v.z[gk])
    vertical_terms = [abs(target_z - z) * w.vertical for z in v.z]
    candidates = int(np.isfinite(seeds).sum())
    # If the full route is known, even a diagonal step cannot absorb all
    # vertical travel time. Add only the unavoidable excess for each z step.
    if not frontier:
        for k in range(len(v.z)):
            step_time = lim.dz / (lim.climb if k < gk else lim.descend)
            vertical_terms[k] += abs(k - gk) * max(0.0, step_time - 2**0.5 * g.cell / v.speed)
    if not heuristic:
        relaxed = np.zeros_like(relaxed)
        vertical_terms = [0.0] * len(v.z)

    potential = relaxed[None] + np.asarray(vertical_terms)[:, None, None]
    turns_lb = np.zeros((8, *g.shape))
    if heuristic in (True, "layered"):
        potential = _peak_bound(v, seeds, tail_floor, target_z, frontier, potential)
        if not frontier:
            turns_lb = _turn_bound(v, gx, gy)

    def terminal_cost(node: Node) -> float:
        x, y, k, h, _ = node
        if not np.isfinite(seeds[y, x]):
            return inf
        if not frontier:
            return 0.0 if k == gk else inf
        if v.z[k] + EPS < tail_floor[y, x]:
            return inf
        px, py = g.centre(x, y)
        dx, dy, dz = goal[0] - px, goal[1] - py, goal[2] - v.z[k]
        d = float(distance[y, x]) if indirect[y, x] else hypot(dx, dy)
        turn = turn_units(h, heading(atan2(dy, dx))) if d > EPS else 0
        return (
            v.travel_time(d, dz)
            + w.unknown * d
            + w.vertical * abs(dz)
            + w.turn * turn
            + penalty[y, x]
        )

    # A terminal edge can have nonzero cost, so reaching the first frontier
    # does not finish the search. Stop only when the best open bound cannot win.
    queue = [(0.0, 0.0, start)]
    costs = {start: 0.0}
    parent: dict[Node, Node] = {}
    best, tail = inf, 0.0
    finish = None
    count = 0
    profiles, table = transition_table(v, state)
    moves = [
        (i, a.dx, a.dy, a.dk, a.heading, a.duration, a.minimum, profiles[i])
        for i, a in enumerate(v.moves)
    ]
    turns = [[w.turn * turn_units(i, j) for j in range(8)] for i in range(8)]
    while queue:
        f, negative, node = heappop(queue)
        if f >= best - EPS:
            break
        if -negative > costs[node]:
            continue
        cost = -negative
        count += 1
        if count > max_expansions:
            raise NoPath("search budget exhausted")
        x, y, k, h, code = node
        surcharges = table[6 * h + code]
        final = terminal_cost(node)
        if cost + final < best:
            best, finish, tail = cost + final, node, final
        z = v.z[k] + EPS
        for move_id, dx, dy, dk, entry, duration, minimum, new_code in moves:
            nk = k + dk
            if nk < 0 or nk >= len(v.z) or z < minimum[y, x]:
                continue
            nx, ny = x + dx, y + dy
            nh = h if entry is None else entry
            neighbour = (nx, ny, nk, nh, new_code)
            step = (
                duration * (1 + v.extra[nk, ny, nx])
                + turns[h][nh]
                + w.vertical * abs(dk) * lim.dz
                + surcharges[move_id]
            )
            candidate = cost + step
            if candidate >= costs.get(neighbour, inf) - EPS:
                continue
            bound = candidate + potential[nk, ny, nx] + turns_lb[nh, ny, nx]
            if bound >= best - EPS:
                continue
            costs[neighbour] = candidate
            parent[neighbour] = node
            heappush(queue, (bound, -candidate, neighbour))
    if finish is None:
        raise NoPath("no feasible altitude and heading sequence")
    nodes = [finish]
    while nodes[-1] != start:
        nodes.append(parent[nodes[-1]])
    nodes.reverse()
    centres = [(*g.centre(x, y), float(v.z[k])) for x, y, k, _, _ in nodes]
    lookup = {(m.dx, m.dy, m.dk): i for i, m in enumerate(v.moves)}
    effort = sum(
        table[6 * a[3] + a[4]][lookup[b[0] - a[0], b[1] - a[1], b[2] - a[2]]]
        for a, b in zip(nodes, nodes[1:], strict=False)
    )
    # An off-grid replan should not make the tracker fly back to the nearest
    # cell centre. Bypass that connector only after continuous validation.
    if len(centres) > 1 and v.envelope.clear(state.position, centres[1]):
        centres = centres[1:]
    points = [state.position, *centres]
    if not frontier:
        points.append(goal)
    raw = np.asarray(points, dtype=float)
    raw = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > EPS]]
    return Plan(
        raw,
        nodes,
        float(best),
        count,
        candidates,
        frontier,
        goal,
        float(tail),
        bool(indirect[finish[1], finish[0]]),
        float(effort),
    )
