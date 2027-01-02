"""Optional compiled search for a soft, planar, heading-priced guide.

The local 3-D planner still decides every move. Both implementations price
the same 8-neighbour grid. No reverse-table heuristic is cached across a
change of forecast, heading or destination.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np

from .chart import _path

try:
    import _bevflight_course as native
except ImportError:
    native = None


@dataclass(frozen=True)
class Quote:
    chain: np.ndarray
    price: float
    # These are measured search counts, not a memory-footprint estimate.
    reverse_pops: int | None = None
    heading_pops: int | None = None
    touched_cells: int | None = None
    reverse_queue: int | None = None
    heading_queue: int | None = None


def amount(cost, chain, heading, turn):
    from ..costs import DIRECTIONS

    directions = {d: j for j, d in enumerate(DIRECTIONS)}
    total = 0.0
    for (x, y), (u, v) in zip(chain[:-1], chain[1:], strict=True):
        dx, dy = int(u - x), int(v - y)
        k = directions[(dx, dy)]
        rotate = (k - heading + 4) % 8 - 4
        scale = 0.5 * (2.0**0.5 if dx and dy else 1.0)
        total += scale * (float(cost[y, x]) + float(cost[v, u]))
        total += turn * (rotate**2)
        heading = k
    return total


def course(cost, start, goal, yaw, turn, *, compiled=None):
    """Return the deterministic chain, including both grid endpoints.

    Pass compiled=True to require the C++ implementation. By default fall
    back to Python when the extension is absent or the grid exceeds 512.
    """
    cost = np.asarray(cost, np.float64, order="C")
    if cost.ndim != 2 or not cost.size or not (cost.min() > 0 and cost.max() <= 1.0e9):
        raise ValueError("expected finite positive course prices")
    if not isfinite(yaw) or not 0 < turn <= 1.0e9:
        raise ValueError("invalid yaw or turn price")
    height, width = cost.shape

    def xy(p):
        x, y = map(index, p)
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("endpoint outside guide")
        return x, y

    start, goal = xy(start), xy(goal)
    head = int(np.rint(yaw * (4 / np.pi))) % 8
    if compiled is None:
        compiled = native is not None and max(width, height) <= 512
    if not compiled:
        chain = _path(cost, start, goal, yaw=yaw, turn=turn)
        return Quote(chain, amount(cost, chain, head, turn))
    if native is None:
        raise RuntimeError("install the optional accelerators/rays package")
    raw, *stats = native.chain(cost.tobytes(), width, height, *start, *goal, head, turn)
    chain = np.frombuffer(raw, np.int32).reshape(-1, 2)
    if not len(chain) or tuple(chain[0]) != start or tuple(chain[-1]) != goal:
        raise ValueError("invalid guide")
    return Quote(chain, *stats)
