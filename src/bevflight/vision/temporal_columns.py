"""Causal feature fusion for one to five timestamps on the same ENU grid.

Only observed columns are present. The current grid crop may move or rotate
between frames, so matching uses absolute cell IDs inside the local map.
"""

from __future__ import annotations

import numpy as np

from .urban_features import SIDE

CHANNELS = 50


def combine(estimate, frames):
    """Pool the projected pixel votes, appearance and shape of repeated cells."""
    ids = estimate.cells
    n = len(ids)
    current = frames[-1][1]
    if not np.array_equal(ids, current.cells):
        raise ValueError("fused estimate and last frame must refer to the same cells")
    weighted = np.zeros((n, 21), np.float32)
    denom = np.zeros((n, 1), np.float32)
    squares = np.zeros((n, 6), np.float32)
    total = np.zeros((n, 6), np.float32)
    for _, s in frames:
        if s.detail is None:
            raise ValueError("temporal features require range refinement")
        _, i, j = np.intersect1d(ids, s.cells, assume_unique=True, return_indices=True)
        # Channels 22–34 are a distribution, colour, contrast and log area.
        # Channels 35–42 are eight local relief measurements.
        detail = s.detail[j].astype(np.float32)
        w = (0.2 + np.clip(detail[:, 12], 0, 1))[:, None]
        weighted[i] += w * detail
        denom[i] += w
        total[i] += s.probs[j]
        squares[i] += s.probs[j] ** 2
    count = estimate.count[:, None]
    spread = np.sqrt(np.maximum(0, squares / count - (total / count) ** 2))
    fused = weighted / np.maximum(denom, 0.01)
    history = np.column_stack(
        (
            estimate.count / 5,
            estimate.sigma,
            current.returns - estimate.mean,
            (estimate.mean - estimate.ground) / 20,
            estimate.ceiling - estimate.mean,
            np.clip(current.support, 0, 1),
            denom[:, 0] / 5,
        )
    )
    x = np.column_stack(
        (np.ones(n), estimate.probs, current.probs, spread, history, fused, current.detail[:, 6:9])
    )
    if x.shape[1] != CHANNELS:
        raise ValueError("temporal input channel mismatch")
    return x.astype(np.float32)


def local_patch(grid, state, ids, x):
    ix, iy = grid.index(*state.position[:2])
    y, xid = np.divmod(ids, grid.width)
    v, u = y - iy + SIDE // 2, xid - ix + SIDE // 2
    if np.any((v < 0) | (u < 0) | (v >= SIDE) | (u >= SIDE)):
        raise ValueError("world cell outside local patch")
    a = np.zeros((1, CHANNELS, SIDE, SIDE), np.float32)
    a[0][:, v, u] = x.T
    return a, (v, u)
