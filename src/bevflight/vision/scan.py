"""Project the observed range surface into calibrated image rays.

No Scene, geographic raster, reference depth or class field is accepted here.
An unknown column never generates an intersection. The RGB-D learner can use
these cues or disregard them at visibility discontinuities.
"""

from types import SimpleNamespace

import numpy as np

from .camera import render, rig


def raster(grid, state, x, y, returns, cameras=None):
    top = np.full(grid.shape, -np.inf)
    top[y, x] = returns
    measured = SimpleNamespace(
        grid=grid,
        top=top,
        semantic=np.zeros(grid.shape, np.uint8),
        ortho=None,
        sensor_range=245.0,
        footprint=None,
    )
    images = [render(measured, cam) for cam in (cameras or rig(state))]
    depth = np.stack([a.depth for a in images])
    ids = np.stack([a.cell for a in images])
    return depth, ids


def geometry(grid, x, y, returns):
    """Local relief, slope and shape from noisy visible returns only."""
    x = x.astype(int)
    y = y.astype(int)
    top = np.full(grid.shape, np.nan, dtype=np.float32)
    top[y, x] = returns
    z = np.pad(top, 6, constant_values=np.nan)
    near = np.stack([z[y + i, x + j] for i in (5, 6, 7) for j in (5, 6, 7)])
    # Estimate the floor in a larger window using a separable min filter.
    a = np.nan_to_num(z, nan=np.inf)
    for k in (0, 1):
        a = np.minimum.reduce([np.roll(a, r, axis=k) for r in range(-6, 7)])
    floor = a[y + 6, x + 6]
    dev = near - returns
    mid = np.nanmedian(dev, axis=0)
    smooth = np.nanmedian(np.where(abs(dev) < 1.25, dev, np.nan), axis=0)
    return np.stack(
        [
            (returns - floor) / 20,
            np.nanstd(dev, axis=0) / 10,
            np.nanmax(dev, axis=0) / 10,
            -np.nanmin(dev, axis=0) / 10,
            mid / 5,
            smooth,
            np.sum(abs(dev) < 1.25, axis=0) / 9,
            np.isfinite(near).mean(axis=0),
        ],
        axis=1,
    ).astype(np.float32)


def image_geometry(grid, x, y, returns, depth, ids):
    feats = geometry(grid, x, y, returns)
    layer = np.zeros((grid.width * grid.height + 1, 8), np.float32)
    layer[y.astype(int) * grid.width + x] = feats
    return project_geometry(layer, depth, ids)


def project_geometry(layer, depth, ids):
    """Index -1 is the empty ray. Its feature vector must be all zeros."""
    a = layer[ids].transpose(0, 3, 1, 2)
    b = np.stack([depth / 100, (depth > 0).astype(np.float32)], axis=1)
    return np.concatenate([b, a], axis=1)


def aggregate_pixels(ids, cell_count, rgb, prob):
    """Average every projected pixel for a measured column, including near walls."""
    chosen = ids.ravel()
    valid = chosen >= 0
    i = chosen[valid]
    p = prob.transpose(0, 2, 3, 1).reshape(-1, 7)[valid]
    c = rgb.reshape(-1, 3)[valid]
    count = np.bincount(i, minlength=cell_count)

    def pool(v):
        return np.stack(
            [np.bincount(i, weights=f, minlength=cell_count) for f in v.T], 1
        ) / np.maximum(count[:, None], 1)

    color = pool(c)
    spread = np.sqrt(np.maximum(pool(c * c) - color**2, 0))
    return np.column_stack([pool(p[:, :6]), color, spread, np.log1p(count) / 4]).astype(np.float32)


def condition(grid, state, rgb, x, y, returns, prob, z, cameras=None):
    d, ids = raster(grid, state, x, y, returns, cameras)
    structure = image_geometry(grid, x, y, returns, d, ids)
    return scan_input(rgb, prob, z, d, structure, cameras or rig(state)), ids


def scan_input(rgb, prob, z, d, structure, cameras):
    colour = rgb.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1
    base = np.concatenate((prob, z / 100, colour, structure), 1)
    delta = (z - d[:, None]) / (d[:, None] + 5)
    rays = np.stack([cam.rays()[:, :, 2] for cam in cameras])
    return np.concatenate([base, np.clip(delta, -1, 1), rays[:, None]], axis=1).astype(np.float32)


def enrich(grid, local, x, y, returns, ids, rgb, prob):
    features = geometry(grid, x, y, returns)
    n = grid.width * grid.height
    pooled = aggregate_pixels(ids, n, rgb, prob)
    return stack_columns(local, pooled[y.astype(int) * grid.width + x], features)


def stack_columns(local, pixels, features):
    data = np.zeros((43, *local.tensor.shape[1:]), np.float32)
    v, u = local.indices
    data[:22] = local.tensor
    data[22:35, v, u] = pixels.T
    data[35:, v, u] = features.T
    return data
