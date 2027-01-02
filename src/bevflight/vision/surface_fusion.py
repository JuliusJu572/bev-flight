"""Estimate the water type seen at a pixel, in a moving camera.

A 5 m column is a *second opinion*, never a second pose vote. A valid range
ray must still be consistent with its estimated local surface. In particular,
we do not attach the strongest surrounding name to every pixel in a box.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .named_water import Names, WaterMatches
from .precision import Quality
from .rig_fusion import Coupled, lookup
from .rig_pair import full_rig


def couple(scores, wet, optical, column, depth, valid):
    """Pool correlated posteriors without assuming statistical independence.

    The local map holds *joint* probabilities of water and each subtype.
    No interpolation is permitted between neighboring buildings and water.
    Return the water mass and subtype distribution of each camera ray.
    """
    names = column[..., :3].transpose(2, 0, 1)
    total = names.sum(0)
    error = abs(column[..., 3])
    level = column[..., 4]
    if not (np.isfinite(column).all() and np.all(total <= 1.00002) and np.all(names >= 0)):
        raise ValueError("invalid joint probability mass")
    comparable = (level >= 2) & valid & (depth > 1) & (depth < 240)
    agreement = np.exp(-np.square(error / (1.0 + 0.032 * depth)))
    share = np.where(comparable, agreement * (0.20 + 0.28 * np.minimum(level / 5, 1)), 0)
    p = scores[1:] * (1 - share) + names * share
    dry = 1 - p.sum(0, keepdims=True)
    named = np.concatenate([dry, p]).clip(0, 1)
    residual = 0.75 * share
    observed = wet * (1 - residual) + total * residual
    # Preserve the local network's other classes in exactly the same ratio.
    # A map alone cannot create a visible candidate. Only refine pixels
    # with some *existing* optical water support.
    prior = optical[3]
    alpha = np.minimum(1.0, prior / 0.18) * share
    value = prior * (1 - alpha) + total * alpha
    broad = optical * ((1 - value) / (1 - prior).clip(1e-7))[None]
    broad[3] = value
    broad /= broad.sum(0, keepdims=True).clip(1e-7)
    keep = share > 0
    return (
        np.where(keep[None], named, scores),
        np.where(keep, observed, wet),
        np.where(keep[None], broad, optical),
        keep,
    )


class TypedRig:
    """Read current image scores and an independent five-exposure column head."""

    def __init__(self, net, depth, names, columns, *, native):
        self.names = Names(depth, names)
        self.sensor = Coupled(net, self.names, columns, 5, True, native=native)
        self.t = None
        self.adjusted = []
        self.distance_confidence = None

    def __call__(self, grid, state, packet, pred):
        self.sensor.t = self.t
        result = self.sensor(grid, state, packet, pred)
        image = result.image
        self.distance_confidence = self.sensor.distance_confidence
        self.scores = self.names.scores.copy()
        self.wet = self.names.wet.copy()
        optical = image.probability.copy()
        layer = np.zeros((grid.height * grid.width, 5), np.float32)
        layer[:, :3] = self.sensor.map.types.reshape(-1, 3)
        ix = image.columns.cells
        layer[ix, 3] = image.columns.mean
        layer[ix, 4] = image.columns.count
        self.adjusted = []
        y, x = np.mgrid[:96, :96] * 5 + 2
        uv = np.stack([x, y], -1)
        for c, cam in enumerate(full_rig(state)):
            d = image.depth[c]
            points = cam.unproject(uv, d)
            fields = lookup(grid, layer, points)
            fields[..., 3] -= points[..., 2]
            z = result.scan[c]
            direct = (optical[c, 6] < 0.65) & ((z == 0) | (z >= d - 4.5 - 0.045 * d))
            self.scores[c], self.wet[c], optical[c], mask = couple(
                self.scores[c], self.wet[c], optical[c], fields, d, direct
            )
            self.adjusted.append(int(mask.sum()))
        return replace(result, image=replace(image, probability=optical))


def configure(pilot, net, names, columns, *, native):
    if pilot.trace or pilot.head is None or names is None:
        raise ValueError("requires an unused two-camera pilot with a surface classifier")
    pilot.temporal = TypedRig(net, pilot.head, names, columns, native=native)
    pilot.head = Quality(pilot.temporal)
    pilot.matches = WaterMatches(pilot.mode, pilot.head, pilot.noun, pilot.chart)
    return pilot
