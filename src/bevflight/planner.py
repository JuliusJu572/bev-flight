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

try:
    import _bevflight_rays as _fast
except ImportError:
    _fast = None

try:
    import _bevflight_astar as _native
except ImportError:
    _native = None

Node = tuple[int, int, int, int, int]  # x, y, height index, yaw bin, velocity code


class NoPath(RuntimeError):
    """No executable local path, invalid endpoint, or exhausted search budget."""


class SearchBudget(NoPath):
    """Never recover a budget exhaustion with an extra search."""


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
    sightline: bool = False


def _dijkstra(seeds: np.ndarray, moves) -> np.ndarray:
    """A planar, multi-source lower bound. Edges encode forward arrival cost."""
    if hasattr(_fast, "distances") and moves:
        offsets, costs = zip(*moves, strict=True)
        raw = _fast.distances(
            np.asarray(seeds, np.float64).tobytes(),
            np.asarray(offsets, np.int64).tobytes(),
            np.asarray(costs, np.float64).tobytes(),
        )
        return np.frombuffer(raw, np.float64).reshape(seeds.shape).copy()
    moves = [(i, w.tolist() if isinstance(w, np.ndarray) else w) for i, w in moves]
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
    volume: CostVolume, seeds: np.ndarray, level: int | None = None, *, fused: bool = True
) -> np.ndarray:
    """Collapse altitude at a fixed peak. Drop heading and vertical costs."""
    k = -1 if level is None else level
    z = volume.z[k] + EPS
    if fused and hasattr(_fast, "planar"):
        steps = tuple(
            (
                a.dx + a.dy * volume.grid.width,
                a.duration,
                np.ascontiguousarray(a.minimum, np.float64),
            )
            for a in volume.moves
            if not a.dk
        )
        raw = _fast.planar(
            np.ascontiguousarray(seeds, np.float64),
            None if level is None else np.ascontiguousarray(volume.extra[k], np.float64),
            z,
            steps,
        )
        return np.frombuffer(raw, np.float64).reshape(seeds.shape)
    multiplier = 1.0 if level is None else 1.0 + volume.extra[k]
    moves = []
    for a in volume.moves:
        if a.dk:
            continue
        # At constant altitude, feasibility is symmetric but cost is not.
        # The current reverse-search node is the forward arrival cell.
        cost = np.where(a.minimum <= z, a.duration * multiplier, inf)
        moves.append((a.dx + a.dy * volume.grid.width, cost.ravel()))
    return _dijkstra(seeds, moves)


def optimistic_tail(v: CostVolume, gx: int, gy: int) -> np.ndarray:
    """Detour estimate for frontiers facing a known barrier.

    Detour around barriers on a tentative 2D map. Unknown cells count toward
    the cost, but never become part of the executable path.
    """
    g = v.grid
    open_cell = ~(v.excluded | (v.surface & (v.envelope.required > v.z[-1] + EPS)))
    # When an overflight is impossible, a provisional bypass grazing a known
    # wall is prone to lead into a cul-de-sac. Charge the same lateral risk
    # used on the executed prefix. No unknown column is marked traversable.
    scale = 1.0
    if v.weights.detour_setback:
        scale = 1.0 + v.weights.detour_setback * v.lateral_risk()
    moves = []
    for dx, dy in DIRECTIONS:
        free = open_cell & shift(open_cell, dx, dy, False)
        if dx and dy:
            free &= shift(open_cell, 0, dy, False) & shift(open_cell, dx, 0, False)
        distance = np.where(free, hypot(dx, dy) * g.cell * scale, inf)
        moves.append((dx + dy * g.width, distance.ravel()))
    seeds = np.full(g.shape, inf)
    seeds[gy, gx] = 0.0
    return _dijkstra(seeds, moves)


def altitude_bound(v: CostVolume, ends: np.ndarray) -> np.ndarray:
    """Reverse Dijkstra with exact spatial edges but no heading or comfort.

    The relaxed problem keeps asymmetric ascent and descent times, every
    swept edge and its destination cost. Dropping only nonnegative terms
    makes this a lower bound. The native and Python loops use the same order
    of operations. Neither constructs a dense [movement, level, y, x] tensor.
    """
    if ends.shape != v.extra.shape:
        raise ValueError("expected one terminal cost for each height and cell")
    z = v.z + EPS
    steps = [
        (a.dx, a.dy, a.dk, a.duration, v.weights.vertical * abs(a.dk) * v.limits.dz)
        for a in v.moves
    ]
    if hasattr(_fast, "layer_distances"):
        raw = _fast.layer_distances(
            np.asarray(ends, np.float64).tobytes(),
            np.asarray(z, np.float64).tobytes(),
            np.asarray(v.extra, np.float64).tobytes(),
            np.asarray([a.minimum for a in v.moves], np.float64).tobytes(),
            np.asarray(steps, np.float64).tobytes(),
            v.grid.width,
            v.grid.height,
        )
        return np.frombuffer(raw, np.float64).reshape(ends.shape).copy()
    d = np.asarray(ends, np.float64).copy()
    heap = [(d.flat[i], int(i)) for i in np.flatnonzero(np.isfinite(d))]
    heapify(heap)
    nz, h, w = d.shape
    while heap:
        prior, i = heappop(heap)
        if prior > d.flat[i]:
            continue
        k, xy = divmod(i, h * w)
        y, x = divmod(xy, w)
        multiplier = 1.0 + v.extra[k, y, x]
        for a, (dx, dy, dk, duration, vertical) in zip(v.moves, steps, strict=True):
            px, py, pk = x - dx, y - dy, k - dk
            if not (0 <= px < w and 0 <= py < h and 0 <= pk < nz):
                continue
            if z[pk] < a.minimum[py, px]:
                continue
            candidate = prior + (duration * multiplier + vertical)
            if candidate < d[pk, py, px]:
                d[pk, py, px] = candidate
                heappush(heap, (candidate, (pk * h + py) * w + px))
    return d


def _tail_seeds(v, seeds, tail_floor, distance, target_z):
    """Price vertical time not already covered by a virtual horizontal leg."""
    dz = target_z - v.z[:, None, None]
    vertical = np.maximum(dz / v.limits.climb, -dz / v.limits.descend)
    extra_time = np.maximum(0.0, vertical - distance[None] / v.speed)
    values = seeds[None] + extra_time + v.weights.vertical * np.abs(dz)
    # Same unavoidable deferred-climb cost as the terminal edge.
    values += v.weights.climb_lead * np.maximum(0.0, dz - v.limits.dz)
    return np.where(v.z[:, None, None] + EPS >= tail_floor, values, inf)


def _peak_bound(
    v: CostVolume,
    seeds: np.ndarray,
    min_tail: np.ndarray,
    target: float,
    frontier: bool,
    baseline: np.ndarray,
    *,
    fused: bool = True,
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
        d = reverse_dijkstra(v, np.where(allowed, seeds, inf), hi, fused=fused)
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


def _frontiers(
    v: CostVolume, gx: int, gy: int, sx: int, sy: int, *, pending_approach: bool = False
) -> np.ndarray:
    """Known cells adjacent to unobserved in-map space toward the goal."""
    yy, xx = np.indices(v.grid.shape)
    candidates = np.zeros(v.grid.shape, dtype=bool)
    missing = ~(v.known | v.excluded)
    if pending_approach and v.known[gy, gx] and not v.surface[gy, gx] and not v.free[-1, gy, gx]:
        # A ray certifies space *above* its upper bound. At a lower flight
        # level the unsurveyed patch is still a frontier. Permit approaches
        # to its known near side. Never unlock any part of the patch.
        near = (xx - gx) ** 2 + (yy - gy) ** 2 <= 5**2
        missing |= near & ~v.surface & ~v.excluded & ~v.free[-1]
    for dx, dy in DIRECTIONS:
        # An out-of-bounds neighbour is never an exploration target.
        unknown = shift(missing, dx, dy, False)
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
    if (
        hasattr(_fast, "tails")
        and 1.0e-5 <= g.cell <= 1.0e6
        and g.width <= 10**6
        and g.height <= 10**6
        and max(abs(g.x0), abs(g.y0)) < 1.0e9
        and v.limits.radius <= g.cell * 10
        and g.contains(*g.index(*goal[:2]))
    ):
        heights = np.where(v.excluded, inf, np.where(v.surface, v.envelope.required, -inf))
        raw = _fast.tails(
            heights.astype(np.float64, copy=False).tobytes(),
            mask.astype(np.uint8).tobytes(),
            g.width,
            g.height,
            g.x0,
            g.y0,
            g.cell,
            *goal,
            v.limits.radius,
            v.limits.z_min,
            v.z[-1],
            EPS,
        )
        return np.frombuffer(raw, np.float64).reshape(g.shape).copy()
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


def _pending_footprint(v: CostVolume, goal) -> bool:
    """Is only part of the terminal footprint still unobserved?

    A turn derived from the current pose can end close to a cell edge. The
    centre can already have a return while the adjacent column still needs
    a view. Stop at a checked frontier until the whole end footprint clears.
    Do not turn an observed obstruction into an optimistic goal.
    """
    missing = False
    for x, y, _, _ in crossed_cells(v.grid, goal, goal, v.limits.radius):
        if not v.grid.contains(x, y) or v.excluded[y, x]:
            return False
        if v.envelope.required[y, x] > goal[2] + EPS:
            if v.surface[y, x]:
                return False
            missing = True
    return missing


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
    heuristic_weight: float = 1.0,
    refine_after: int = 0,
    native: bool | None = None,
    sightlines: bool = False,
    terminal_view: bool = False,
) -> Plan:
    """Choose a reachable goal or the best frontier plus a priced virtual tail.

    The tail ranks alternatives only. It is never passed to the controller.
    Use heuristic=False to run uniform-cost search on the same graph.
    Set native=False for the Python heap, native=True to require the optional
    accelerator. The default uses it when available. Cost fields and all
    continuous checks are shared by both implementations.
    """
    if not isfinite(heuristic_weight) or heuristic_weight < 1.0:
        raise ValueError("heuristic_weight must be finite and at least one")
    v.prepare()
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
    whole = v.known[gy, gx] and v.envelope.clear(goal, goal)
    if whole or (v.surface[gy, gx] and not _pending_footprint(v, goal)):
        gx, gy, gk = _anchor(v, goal)
        seeds[gy, gx] = 0
        relaxed = reverse_dijkstra(v, seeds, fused=native is not False)
        frontier = not np.isfinite(relaxed[sy, sx])
    if frontier:
        inspect = False
        if terminal_view:
            aim = np.asarray(goal[:2]) - state.position[:2]
            motion = np.asarray(state.velocity[:2])
            # Prefer this extra viewpoint only when we are already on
            # approach (or hovering). A sideways probe can force a U-turn.
            inspect = np.dot(aim, motion) >= 0.85 * np.linalg.norm(aim) * np.linalg.norm(motion)
        mask = _frontiers(v, gx, gy, sx, sy, pending_approach=inspect)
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
        relaxed = reverse_dijkstra(v, seeds, fused=native is not False)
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
        potential = _peak_bound(
            v, seeds, tail_floor, target_z, frontier, potential, fused=native is not False
        )
        if not frontier:
            turns_lb = _turn_bound(v, gx, gy)

    # The default is exact A*. On long local replans a weighted search can
    # trade globally minimal graph cost for fewer node expansions. Neither
    # the legal motion primitives nor clearance thresholds change.
    if heuristic_weight != 1:
        potential *= heuristic_weight
        turns_lb *= heuristic_weight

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
            + w.climb_lead * max(0, dz - lim.dz)
            + w.turn * turn
            + penalty[y, x]
        )

    # A terminal edge can have nonzero cost, so reaching the first frontier
    # does not finish the search. Stop only when the best open bound cannot win.
    profiles, table = transition_table(v, state)
    moves = [
        (i, a.dx, a.dy, a.dk, a.heading, a.duration, a.minimum, profiles[i])
        for i, a in enumerate(v.moves)
    ]
    turns = [[w.turn * turn_units(i, j) for j in range(8)] for i in range(8)]
    refine = refine_after if heuristic in (True, "layered") else 0

    def tighten(potential: np.ndarray) -> np.ndarray:
        if frontier:
            ends = _tail_seeds(v, seeds, tail_floor, distance, target_z)
        else:
            ends = np.full_like(v.extra, inf)
            ends[gk, gy, gx] = 0
        return np.maximum(potential, heuristic_weight * altitude_bound(v, ends))

    if native and _native is None:
        raise RuntimeError("install ./accelerators/rays to use the native A* heap")
    if (
        native is not False
        and _native is not None
        and 0 <= max_expansions <= 2**31 - 1
        and 0 <= refine <= 2**31 - 1
        and v.extra.size <= 2**31 - 1
    ):
        # No dense [height,heading,action,y,x] table. The extension pins
        # existing edge fields and stores only *reached* search states.
        def contiguous(a):
            return np.ascontiguousarray(a, dtype=np.float64)

        steps = tuple(
            (
                dx,
                dy,
                dk,
                -1 if h is None else h,
                code,
                duration,
                w.vertical * abs(dk) * lim.dz,
                contiguous(floor),
            )
            for _, dx, dy, dk, h, duration, floor, code in moves
        )
        fees = np.concatenate([contiguous(table).ravel(), contiguous(turns).ravel()])
        result = _native.solve(
            (g.width, g.height, len(v.z)),
            start,
            int(max_expansions),
            int(refine),
            EPS,
            contiguous(v.z),
            contiguous(v.extra),
            contiguous(potential),
            contiguous(turns_lb),
            fees,
            contiguous(seeds),
            steps,
            terminal_cost,
            lambda: contiguous(tighten(potential)),
        )
        if result is False:
            raise SearchBudget("search budget exhausted")
        if result is None:
            raise NoPath("no feasible altitude and heading sequence")
        nodes, best, tail, count = result
        finish = nodes[-1]
    else:
        queue = [(0.0, 0.0, start)]
        costs = {start: 0.0}
        parent: dict[Node, Node] = {}
        best, tail = inf, 0.0
        finish = None
        count = 0
        while queue:
            if refine and count >= refine:
                # Only a difficult search pays for the 3D field. Keep the frontier,
                # best candidate, parents and expansion counter. Re-key the same
                # heap once, without restarting A* or relaxing its original cap.
                potential = tighten(potential)
                rekeyed = []
                for _, neg, item in queue:
                    if -neg > costs[item]:
                        continue
                    ix, iy, ik, ih, _ = item
                    bound = -neg + potential[ik, iy, ix] + turns_lb[ih, iy, ix]
                    if bound < best - EPS:
                        rekeyed.append((bound, neg, item))
                queue = rekeyed
                heapify(queue)
                refine = 0
                if not queue:
                    break
            f, negative, node = heappop(queue)
            if f >= best - EPS:
                break
            if -negative > costs[node]:
                continue
            cost = -negative
            count += 1
            if count > max_expansions:
                raise SearchBudget("search budget exhausted")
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
    if sightlines:
        from .sightline import candidate as direct_candidate

        link = direct_candidate(
            v, state, goal, sk, seeds, tail_floor, indirect, best, terminal_cost
        )
        if link is not None:
            point, node, value, tail, effort = link
            path = np.array([state.position, point])
            if not frontier and np.linalg.norm(point - goal) > EPS:
                path = np.vstack((path, goal))
            return Plan(
                path,
                [start, node],
                value,
                count,
                candidates,
                frontier,
                goal,
                tail,
                False,
                effort,
                True,
            )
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


def inspection_plan(v: CostVolume, state: FlightState, goal: XYZ) -> Plan | None:
    """Approach a disputed distant goal only up to a reachable viewing position.

    The maximum-height relaxation selects candidate columns. The ordinary
    anchored 3D search still has to reach one in the unmodified envelope.
    No edge to the disputed destination is executed.
    """
    g = v.grid
    if (
        len(goal) != 3
        or not all(map(isfinite, goal))
        or not v.limits.z_min <= goal[2] <= v.limits.z_max
    ):
        return None
    gx, gy = g.index(*goal[:2])
    if not g.contains(gx, gy) or not v.surface[gy, gx] or v.excluded[gy, gx]:
        return None
    span = hypot(goal[0] - state.position[0], goal[1] - state.position[1])
    if span <= 6 * g.cell:
        return None
    sx, sy, _ = _anchor(v, state.position)
    origin = np.full(g.shape, inf)
    origin[sy, sx] = 0.0
    reach = reverse_dijkstra(v, origin)
    x, y = g.axes()
    distance = np.hypot(x[None, :] - goal[0], y[:, None] - goal[1])
    good = (
        v.surface
        & v.free[-1]
        & np.isfinite(reach)
        & (distance >= 3 * g.cell)
        & (distance <= span - 3 * g.cell)
    )
    if not good.any():
        return None
    # Prefer a vantage point within the nadir footprint if reachable.
    score = abs(distance - 4 * g.cell) + 0.15 * reach * v.speed
    iy, ix = np.unravel_index(np.argmin(np.where(good, score, inf)), g.shape)
    levels = v.z[v.free[:, iy, ix]]
    z = levels[np.argmin(abs(levels - state.position[2]))]
    view = (*g.centre(int(ix), int(iy)), float(z))
    route = plan(v, state, view)
    tail = (
        v.travel_time(float(distance[iy, ix]), goal[2] - z) + v.weights.unknown * distance[iy, ix]
    )
    return Plan(
        route.points,
        route.nodes,
        route.cost + tail,
        route.expanded,
        route.candidates,
        True,
        goal,
        float(tail),
        True,
        route.comfort_cost,
    )
