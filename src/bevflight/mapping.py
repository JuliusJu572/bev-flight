"""Fuse world-aligned, partially observed height and semantic rasters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Grid, Land


@dataclass(frozen=True)
class Posterior:
    """The sensor has already fused distinct timestamps in world coordinates."""

    mean: np.ndarray
    sigma: np.ndarray
    count: np.ndarray
    lower: np.ndarray | None = None  # valid only for certified static range bounds


@dataclass(frozen=True)
class Observation:
    """Only entries selected by visible are read. Height fields are absolute z."""

    visible: np.ndarray
    ground: np.ndarray
    top: np.ndarray
    semantic: np.ndarray  # [Y, X] integer labels or [Y, X, C] probabilities
    confidence: np.ndarray | None = None
    hold_reason: str = ""
    free_above: np.ndarray | None = None  # upper bound from rays in the current window
    recheck: bool = False
    refresh: np.ndarray | None = None
    posterior: Posterior | None = None


@dataclass(frozen=True)
class Change:
    new: np.ndarray
    changed: np.ndarray


class WorldMap:
    """A single surface envelope per column; no free tunnel under a bridge."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self.ground = np.full(grid.shape, np.nan)
        self.top = np.full(grid.shape, np.nan)
        self.probs = np.zeros((*grid.shape, len(Land)), dtype=np.float32)
        self.weight = np.zeros(grid.shape)
        self.mean = np.zeros(grid.shape, np.float32)
        self.sigma = np.zeros(grid.shape, np.float32)
        self.lower = np.full(grid.shape, -np.inf)
        self.count = np.zeros(grid.shape, np.uint8)
        self.last_seen = np.full(grid.shape, -np.inf)
        self.visible = np.zeros(grid.shape, dtype=bool)
        self.approx = np.zeros(grid.shape, dtype=bool)
        # Bitwise union of fine-cell decisions, only used in coarse cells.
        self.class_bits = np.zeros(grid.shape, dtype=np.uint32)
        self.time = -np.inf
        self.hold_reason = ""
        self.recheck = False
        self.free_above = np.full(grid.shape, np.inf)

    @property
    def known(self) -> np.ndarray:
        return self.weight > 0

    @property
    def labels(self) -> np.ndarray:
        return self.probs.argmax(axis=-1)

    def agl(self, position) -> float | None:
        x, y = self.grid.index(*position[:2])
        if not self.grid.contains(x, y) or self.weight[y, x] == 0:
            return None
        return float(position[2] - self.ground[y, x])

    def update(self, frame: Observation, time: float) -> Change:
        """Validate before mutating. Cap history to let new evidence correct it."""
        if not np.isfinite(time) or time < self.time:
            raise ValueError("observation time must be finite and nondecreasing")
        m = frame.visible
        if m.dtype != bool or any(
            a.shape != self.grid.shape for a in (m, frame.ground, frame.top)
        ):
            raise ValueError("visible must be a boolean mask and rasters must match grid.shape")
        ground, top = frame.ground[m], frame.top[m]
        if not np.all(np.isfinite(ground) & np.isfinite(top) & (top >= ground)):
            raise ValueError("visible heights require finite top >= ground")
        if frame.confidence is None:
            w = np.ones(len(ground))
        else:
            if frame.confidence.shape != m.shape:
                raise ValueError("confidence shape does not match grid")
            w = frame.confidence[m]
            if not np.all((w > 0) & (w <= 1)):
                raise ValueError("visible confidence must be in (0, 1]")
        if frame.semantic.shape == m.shape:
            labels = frame.semantic[m]
            if not np.issubdtype(labels.dtype, np.integer) or not np.all(
                (labels >= 0) & (labels < len(Land))
            ):
                raise ValueError("invalid semantic class id")
            p = np.eye(len(Land))[labels]
        elif frame.semantic.shape == self.probs.shape:
            p = frame.semantic[m]
            if not np.all(p >= 0) or not np.allclose(p.sum(-1), 1, atol=1e-5):
                raise ValueError("expected non-negative class probabilities summing to one")
        else:
            raise ValueError("expected integer semantic labels or class probabilities")

        if frame.refresh is not None and (
            frame.refresh.dtype != bool
            or frame.refresh.shape != m.shape
            or (frame.refresh & ~m).any()
        ):
            raise ValueError("rechecked cells must be visible")
        stats = frame.posterior
        if stats is not None:
            if stats.lower is not None and (
                stats.lower.shape != m.shape
                or not np.isfinite(stats.lower[m]).all()
                or (stats.lower[m] > top).any()
            ):
                raise ValueError("invalid static return interval")
            if (
                frame.refresh is not None
                or any(
                    a.shape != m.shape or not np.isfinite(a[m]).all()
                    for a in (stats.mean, stats.sigma, stats.count)
                )
                or not np.issubdtype(stats.count.dtype, np.integer)
                or (stats.count[m] < 1).any()
                or (stats.count[m] > 255).any()
                or (stats.sigma[m] < 0).any()
                or (stats.mean[m] > top + 1e-5).any()
                or (stats.mean[m] < ground - 1e-5).any()
            ):
                raise ValueError("invalid height posterior")
        if frame.free_above is not None:
            if (
                frame.free_above.shape != m.shape
                or np.isnan(frame.free_above).any()
                or np.isneginf(frame.free_above).any()
            ):
                raise ValueError("invalid free-space bound")
            self.free_above = frame.free_above.copy()
        else:
            self.free_above.fill(np.inf)
        new = m & ~self.known
        # A max-pooled far-field column should not bias a fresh fine measurement.
        refined = self.approx[m]
        old = np.where(refined, 0.0, self.weight[m])
        self.approx[m] = False
        self.class_bits[m] = 0
        # Overlapping windows must never re-count old frames as fresh evidence.
        alpha = w / (old + w) if stats is None else np.ones_like(w)
        self.mean[m] = top if stats is None else stats.mean[m]
        self.sigma[m] = 0 if stats is None else stats.sigma[m]
        self.count[m] = 0 if stats is None else stats.count[m]
        previous_top = self.top[m]
        previous_label = self.probs[m].argmax(axis=1)
        if frame.refresh is not None:
            conflict = (
                frame.refresh[m]
                & (old > 0)
                & (previous_top > top)
                & np.isin(
                    previous_label,
                    [Land.BUILDING, Land.TREE, Land.TOWER, Land.WALL, Land.ROCK, Land.BRIDGE],
                )
            )
            alpha[conflict] = 0.0
        for layer, sample in ((self.ground, ground), (self.top, top)):
            layer[m] = (1 - alpha) * np.nan_to_num(layer[m]) + alpha * sample
        if frame.refresh is not None:
            safe = (
                frame.refresh[m] & ~conflict & ((old == 0) | (previous_label == p.argmax(axis=1)))
            )
            indices = np.flatnonzero(m)[safe]
            self.top.flat[indices] = top[safe]
            self.ground.flat[indices] = ground[safe]
        if stats is not None and stats.lower is not None:
            # A certified upper bound for a static column remains valid after
            # its best range sample leaves the rolling semantic window.
            established = (old > 0) & (self.lower[m] > -np.inf)
            conflict = (stats.lower[m] > previous_top) | (self.lower[m] > top)
            consistent = established & ~conflict
            self.top[m] = np.where(
                consistent,
                np.minimum(previous_top, top),
                np.where(established, np.maximum(previous_top, top), top),
            )
            self.lower[m] = np.where(
                consistent,
                np.maximum(self.lower[m], stats.lower[m]),
                np.where(established, np.minimum(self.lower[m], stats.lower[m]), stats.lower[m]),
            )
            self.mean[m] = np.clip(self.mean[m], self.lower[m], self.top[m])
            self.ground[m] = np.minimum(self.ground[m], self.mean[m])
        else:
            self.lower[m] = -np.inf
        self.probs[m] += alpha[:, None] * (p - self.probs[m])
        self.weight[m] = np.minimum(old + w, 6.0) if stats is None else w
        self.last_seen[m] = time
        self.visible = m.copy()
        self.time = time
        self.hold_reason = frame.hold_reason
        self.recheck = frame.recheck
        changed = np.zeros_like(m)
        changed[m] = ((old > 0) | refined) & (
            (np.abs(self.top[m] - previous_top) > 0.5)
            | (self.probs[m].argmax(axis=1) != previous_label)
        )
        return Change(new, changed)
