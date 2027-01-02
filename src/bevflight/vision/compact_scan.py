"""One pass over the measured surface for a five-camera ONNX pack.

The IDs used for pooling live only inside this call. The returned Sample
retains world IDs for map memory and temporal posterior fusion. No tensor
or geometry is cached across poses, vehicles or camera calibrations.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..model import Grid
from ..zurich import cameras
from .context import projected_views
from .scan import aggregate_pixels, geometry, project_geometry, raster, scan_input, stack_columns
from .urban import Sample
from .urban_features import SIDE, inputs, patch, probabilities


def compact_ids(size, cells, ids):
    """Only valid range returns are addressable. Preserve the no-hit sentinel."""
    if cells.ndim != 1 or (
        cells.size and (cells[0] < 0 or cells[-1] >= size or np.any(cells[1:] <= cells[:-1]))
    ):
        raise ValueError("need distinct raster-ordered observations")
    if ids.size and (ids.min() < -1 or ids.max() >= size):
        raise ValueError("out of bounds range hit")
    lookup = np.full(size + 1, -1, np.int32)
    lookup[cells] = np.arange(len(cells), dtype=np.int32)
    result = lookup[ids]
    if np.any((ids >= 0) & (result < 0)):
        raise ValueError("projected a range not in the observation")
    return result


def infer(net, grid, state, rgb, sparse, x, y, returns):
    """Numerically equivalent path for the three active non-temporal heads."""
    if not (net.refine and net.surround) or net.temporal or net.basic:
        raise ValueError("the fused pass requires the Portable scan and refined heads")
    cams = cameras(state, True)
    raw, metric = net.forward(0, inputs(rgb, sparse, state, cams))
    cells = y.astype(int) * grid.width + x
    depth, world_ids = raster(grid, state, x, y, returns, cams)
    ids = compact_ids(grid.width * grid.height, cells, world_ids)
    del world_ids
    # Include a full six-cell border in geometry's min filter even where
    # the flight footprint ends at the edge of the 96 by 96 patch.
    ix, iy = grid.index(*state.position[:2])
    u = x.astype(int) - ix + SIDE // 2
    v = y.astype(int) - iy + SIDE // 2
    if not ((u >= 0) & (u < SIDE) & (v >= 0) & (v < SIDE)).all():
        raise ValueError("footprint outside the calibrated patch")
    relief = geometry(Grid(SIDE, SIDE), u, v, returns)
    layer = np.zeros((len(cells) + 1, 8), np.float32)
    layer[:-1] = relief
    signals = scan_input(
        rgb, probabilities(raw), metric, depth, project_geometry(layer, depth, ids), cams
    )
    del raw, metric, layer
    logits, z = net.forward(2, signals)
    del signals
    image = probabilities(logits)
    colour = rgb.astype(np.float32) / 127.5 - 1.0
    features = patch(grid, state, x, y, returns, image, z, colour, cams)
    texture = aggregate_pixels(ids, len(cells), colour, image)
    tensor = stack_columns(features, texture, relief)
    logits, top, floor = net.forward(3, tensor[None])
    posterior = probabilities(logits)[0][:, v, u].T
    sample = Sample(
        cells, posterior, top[0, 0, v, u], floor[0, 0, v, u], returns, features.support
    )
    net.last_image = image
    net.last_fraction = float((ids[:2] >= 0).mean())
    # projected_views accepts a flat table through its width and height.
    # Even a completely empty view must yield an unchanged sky prediction.
    readout = replace(sample, cells=np.arange(len(cells)))
    out = projected_views(len(cells), 1, readout, image, z[:, 0], ids, depth)
    return sample, out, z[:, 0]
