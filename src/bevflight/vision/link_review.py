"""Second opinion for a road or river with weak connected support.

The existing prior uses filled gaps and a broad preference for continuity.
Here a single strong *measured* posterior inside the task band can also
reduce the price. The extra route must improve the integrated penalty in
metres, not just its length-normalized average. Neither price grants motion.
"""

from __future__ import annotations

from math import ceil, exp

import numpy as np

from ..intent import index_line, route_cost
from .course import course
from .lookahead import field
from .occlusion import Sightline, forecast
from .passages import clock
from .terrain_route import terrain_cost


def deficit(probability, buffer, cell):
    """Smooth exponential price on a band of cell centres, always positive."""
    import cv2

    p = np.asarray(probability, dtype=np.float32)
    if p.ndim != 2 or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("expected a grid of probabilities")
    if cell <= 0 or not 0 <= buffer <= 20 * cell:
        raise ValueError("unsupported band")
    radius = buffer / cell
    n = ceil(radius + 0.5)
    yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
    kernel = (xx**2 + yy**2 <= (radius + 0.5) ** 2).astype("uint8")
    peak = cv2.dilate(p, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.exp(-6.0 * peak)


def burden(grid, path, price):
    """Integrate the penalty at control ticks. Units are equivalent metres."""
    ij = np.floor((path[1:, :2] - np.array([grid.x0, grid.y0])) / grid.cell + 0.5).astype(int)
    if np.any(ij < 0) or np.any(ij >= [grid.width, grid.height]):
        raise ValueError("outside the measured crop")
    length = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return float(length @ price[ij[:, 1], ij[:, 0]]), float(length.sum())


def prefer(before, after):
    # Limit both time and distance regret. A long, well-supported loop does
    # not erase the absolute cost of a poorly supported crossing.
    risk, metres, seconds = before
    alt, length, duration = after
    return (
        risk > exp(-3.0) * metres
        and alt < risk - 1e-5
        and length <= 1.05 * metres
        and duration <= 1.05 * seconds
    )


class LinkReview(Sightline):
    def _propose(self, state, time, m, left):
        original = super()._propose(state, time, m, left)
        guide = self.corridor_guide
        if original is None or guide is None or guide.posterior is None:
            return original
        g = m.grid
        price = deficit(guide.posterior, guide.rule.buffer, g.cell)

        def measure(pair):
            values = burden(g, pair[0].position, price)
            return (*values, pair[0].duration)

        previous = measure(original)
        if previous[0] <= exp(-3.0) * previous[1]:
            return original
        record = dict(before=previous, chosen=False)
        self.route_record["support_review"] = record
        lim = self.motion_limits
        (_, start, end, yaw, turn), weak = field(
            g,
            state.position,
            state.yaw,
            self.goal,
            lim,
            self.fence,
            self.readings,
            guide,
            gap=self.gap,
        )
        baseline, _ = route_cost(np.ones(g.shape), self.fence, self.gap)
        terrain = terrain_cost(self.readings, (lim.z_min, lim.z_max), self.fence)
        value = baseline + 72.0 * price + terrain
        quote = course(value, start, end, yaw, turn)
        line = index_line(g, quote.chain, weak)
        record.update(
            length=line.length, heading_pops=quote.heading_pops, relaxed_pops=quote.reverse_pops
        )
        env = forecast(g, self.readings, m, lim, self.fence)
        pair = clock(line, left, self.goal, env, corridor=True)
        if not pair:
            return original
        current = measure(pair)
        record["after"] = current
        if not prefer(previous, current):
            return original
        record["chosen"] = True
        guide.ribbon = self.course = line
        return pair
