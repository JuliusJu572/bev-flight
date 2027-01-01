"""Fuse world-aligned, partially observed height and semantic rasters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Grid, Land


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
        self.last_seen = np.full(grid.shape, -np.inf)
        self.visible = np.zeros(grid.shape, dtype=bool)
        self.approx = np.zeros(grid.shape, dtype=bool)
        self.time = -np.inf
        self.hold_reason = ""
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
        alpha = w / (old + w)
        previous_top = self.top[m]
        previous_label = self.probs[m].argmax(axis=1)
        for layer, sample in ((self.ground, ground), (self.top, top)):
            layer[m] = (1 - alpha) * np.nan_to_num(layer[m]) + alpha * sample
        self.probs[m] += alpha[:, None] * (p - self.probs[m])
        self.weight[m] = np.minimum(old + w, 6.0)
        self.last_seen[m] = time
        self.visible = m.copy()
        self.time = time
        self.hold_reason = frame.hold_reason
        changed = np.zeros_like(m)
        changed[m] = ((old > 0) | refined) & (
            (np.abs(self.top[m] - previous_top) > 0.5)
            | (self.probs[m].argmax(axis=1) != previous_label)
        )
        return Change(new, changed)
