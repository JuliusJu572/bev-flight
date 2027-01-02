"""Cross-view semantic readout and optional symmetry averaging.

The first pass always predicts image semantics and depth independently. A
second readout projects the observed, estimated columns back into the cameras.
No image class or surface labels are accepted as inputs to either operation.
"""

from __future__ import annotations

import numpy as np

from ..zurich import cameras
from .scan import raster
from .urban import Networks
from .urban_features import probabilities


def projected_views(width, height, sample, image, metric_depth, ids, depth):
    """Blend only corresponding cells. Handle missing hits and sky explicitly.

    A discontinuity or large difference between two depth estimates reduces
    the feedback. A soft sky probability is left untouched. This is a second
    readout of the same evidence, never another independent map observation.
    """
    n = width * height
    if (
        image.ndim != 4
        or image.shape[1] != 7
        or image.shape[:1] + image.shape[2:] != ids.shape
        or ids.shape != depth.shape
        or metric_depth.shape != ids.shape
    ):
        raise ValueError("misaligned images and projections")
    if ids.min() < -1 or ids.max() >= n or np.any(sample.cells < 0) or np.any(sample.cells >= n):
        raise ValueError("invalid cell ids")
    p = np.zeros((n + 1, 6), np.float32)
    p[sample.cells] = sample.probs
    valid = np.zeros(n + 1, bool)
    valid[sample.cells] = True
    pred = p[ids].transpose(0, 3, 1, 2)
    existing = image[:, :6]
    # Use the total non-sky confidence instead of spuriously painting the sky.
    mass = existing.sum(1, keepdims=True)
    distance = np.abs(metric_depth - depth)
    trust = np.exp(-distance / (1.0 + 0.035 * np.maximum(depth, 0)))
    alpha = (0.76 * trust * valid[ids] * (depth > 0))[:, None]
    out = image.copy()
    out[:, :6] = existing * (1 - alpha) + mass * alpha * pred
    return out


def symmetries(features):
    """Four invertible views of a square grid of scalar-valued channels."""
    if features.ndim != 4 or features.shape[2] != features.shape[3]:
        raise ValueError("expected a square, batched BEV raster")
    return np.concatenate([np.rot90(features, k, axes=(-2, -1)) for k in range(4)])


def reduce_symmetries(features):
    if len(features) % 4:
        raise ValueError("need four equal batches")
    return np.mean(
        [np.rot90(a, -k, axes=(-2, -1)) for k, a in enumerate(np.split(features, 4))], axis=0
    )


class ContextNetworks(Networks):
    """A single image pass with a geometry-consistent semantic readout.

    The optional test-time rotations apply to scalar BEV channels only. In
    particular, they never rotate camera rays as if those were scalars.
    """

    def __init__(self, *args, rotate=True, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.refine or not self.surround:
            raise ValueError("context requires five camera views and the range heads")
        self.rotate = rotate
        self.last_image = None
        self.last_fraction = 0.0

    def forward(self, stage, features):
        if stage != 3 or not self.rotate:
            return super().forward(stage, features)
        x = symmetries(features)
        if self.device == "onnx":
            # The portable export accepts a fixed batch of one.
            predictions = [super(ContextNetworks, self).forward(stage, row[None]) for row in x]
            result = [np.concatenate(batch) for batch in zip(*predictions, strict=True)]
        else:
            result = super().forward(stage, x)
        logits, top, floor = result
        mixture = reduce_symmetries(probabilities(logits))
        return np.log(mixture.clip(1e-8)), reduce_symmetries(top), reduce_symmetries(floor)

    def infer(self, grid, state, rgb, sparse, x, y, returns):
        sample, image, metric = super().infer(grid, state, rgb, sparse, x, y, returns)
        self.last_image = image
        depth, ids = raster(grid, state, x, y, returns, cameras(state, True))
        self.last_fraction = float((ids[:2] >= 0).mean())
        out = projected_views(grid.width, grid.height, sample, image, metric, ids, depth)
        return sample, out, metric
