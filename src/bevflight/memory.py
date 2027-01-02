"""Two-resolution persistent storage, with a temporary planning view."""

from __future__ import annotations

import numpy as np

from .mapping import Change, Observation, WorldMap
from .model import Grid, Land

_FIELDS = [
    ("id", "i8"),
    ("class_bits", "u4"),
    ("lower", "f8"),
    ("mean", "f4"),
    ("sigma", "f4"),
    ("count", "u1"),
    ("ground", "f8"),
    ("top", "f8"),
    ("weight", "f4"),
    ("last_seen", "f8"),
    ("probs", "f4", len(Land)),
]
_FINE = np.dtype(_FIELDS + [("approx", "?")])
_COARSE = np.dtype(_FIELDS + [("mask", "u8")])


class MapMemory:
    """Store nearby samples and one conservative record per distant block.

    The bit mask preserves which subcells were actually observed. At 5 m
    resolution a factor of 4 gives 20 m blocks, a factor of 6 gives 30 m.
    """

    def __init__(self, grid: Grid, keep: float = 75.0, factor: int = 4):
        if type(factor) is not int or not 1 <= factor <= 8 or np.isnan(keep) or keep < 0:
            raise ValueError("expected keep >= 0 and a block factor from 1 to 8")
        self.grid = grid
        self.keep = keep
        self.factor = factor
        self.cols = (grid.width + factor - 1) // factor
        self.fine = np.empty(0, dtype=_FINE)
        self.coarse = np.empty(0, dtype=_COARSE)
        self.time = -np.inf

    @property
    def nbytes(self) -> int:
        return self.fine.nbytes + self.coarse.nbytes

    def snapshot(self) -> WorldMap:
        """Expand only observed cells. A coarse value remains approximate on return."""
        m = WorldMap(self.grid)
        m.time = self.time
        a = self.fine
        y, x = np.divmod(a["id"], self.grid.width)
        for k in (
            "ground",
            "top",
            "weight",
            "last_seen",
            "probs",
            "class_bits",
            "mean",
            "sigma",
            "count",
            "lower",
        ):
            getattr(m, k)[y, x] = a[k]
        m.approx[y, x] = a["approx"]
        f = self.factor
        a = self.coarse
        row, offset = np.nonzero(
            a["mask"][:, None] & (np.uint64(1) << np.arange(f * f, dtype=np.uint64))
        )
        by, bx = np.divmod(a["id"][row], self.cols)
        y, x = by * f + offset // f, bx * f + offset % f
        for k in (
            "ground",
            "top",
            "weight",
            "last_seen",
            "probs",
            "class_bits",
            "mean",
            "sigma",
            "count",
            "lower",
        ):
            getattr(m, k)[y, x] = a[k][row]
        m.approx[y, x] = True
        return m

    def ingest(self, frame: Observation, time: float, position) -> tuple[WorldMap, Change]:
        m = self.snapshot()
        delta = m.update(frame, time)
        self.store(m, position)
        return m, delta

    def store(self, m: WorldMap, position) -> None:
        """Pack observations for the next tick. Dense arrays are not kept here."""
        if m.grid != self.grid:
            raise ValueError("cannot change grid during a flight")
        g, f = self.grid, self.factor
        y, x = np.nonzero(m.known)
        bx, by = x // f, y // f
        # Keep a whole block if the distance to its nearest point is <= keep.
        cx = g.x0 + (bx * f + (f - 1) * 0.5) * g.cell
        cy = g.y0 + (by * f + (f - 1) * 0.5) * g.cell
        half = f * g.cell / 2
        near = (
            np.hypot(
                np.maximum(abs(position[0] - cx) - half, 0),
                np.maximum(abs(position[1] - cy) - half, 0),
            )
            <= self.keep
        )
        a = np.empty(int(near.sum()), dtype=_FINE)
        a["id"] = y[near] * g.width + x[near]
        for k in (
            "ground",
            "top",
            "weight",
            "last_seen",
            "probs",
            "approx",
            "class_bits",
            "mean",
            "sigma",
            "count",
            "lower",
        ):
            a[k] = getattr(m, k)[y[near], x[near]]
        self.fine = a
        ids, index, counts = np.unique(
            (by * self.cols + bx)[~near], return_inverse=True, return_counts=True
        )
        index = index.reshape(-1)
        y, x = y[~near], x[~near]
        b = np.zeros(len(ids), dtype=_COARSE)
        b["id"] = ids
        offsets = ((y % f) * f + x % f).astype(np.uint64)
        np.bitwise_or.at(b["mask"], index, np.uint64(1) << offsets)
        # A probability mean cannot distinguish a tiny softmax tail from a
        # real minority roof. Retain every fine cell's winning class, even
        # across repeated compression and partial remeasurement.
        winners = m.probs[y, x].argmax(axis=1).astype(np.uint32)
        support = (np.uint32(1) << winners) | m.class_bits[y, x]
        np.bitwise_or.at(b["class_bits"], index, support)
        b["weight"] = 1.0
        b["lower"] = -np.inf
        for k in ("top", "last_seen", "mean", "sigma"):
            b[k].fill(-np.inf)
            np.maximum.at(b[k], index, getattr(m, k)[y, x])
        for k in ("ground", "probs"):
            np.add.at(b[k], index, getattr(m, k)[y, x])
            b[k] /= counts if k == "ground" else counts[:, None]
        # Coarse summaries never claim stronger support than their weakest cell.
        b["count"].fill(255)
        np.minimum.at(b["count"], index, m.count[y, x])
        self.coarse = b
        self.time = m.time
