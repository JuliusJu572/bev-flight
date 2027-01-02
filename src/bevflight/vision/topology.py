"""Optional component-level map support for conditional simulation commands.

The map inputs are an RGB chart, seven canton survey fractions and a local
class predictor trained outside the evaluation tiles. The separate roof
update uses real-time simulated range and image scores. Neither path can
create live votes, change obstacle heights, or select a route or a target.
A component is evaluated on the 1 km tile before applying the route crop.
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..model import Land
from .cover import support
from .registration import CLASSES, aligned_support

AREA = 25.0
ALL = (0, 0, 1000, 1000)
SUPPORTED = (Land.WATER, Land.ROAD, Land.BUILDING)


def connected_trust(fraction, estimate, *, channel):
    """Return a continuous reliability per component of the 5 m survey.

    Narrow flowing channels can disappear in a second map at another scale.
    For them, compare average predicted support along the whole connected
    chain. A single strong pixel cannot explain a whole channel. For ponds
    also retain area evidence because their centres are often only a few
    pixels wide. No threshold in this function is an aircraft clearance.
    """
    import cv2

    if fraction.ndim != 2 or fraction.shape != estimate.shape:
        raise ValueError("non-matching map planes")
    if not np.isfinite(fraction).all() or not np.isfinite(estimate).all():
        raise ValueError("missing prior")
    if (
        np.min(fraction) < 0
        or np.max(fraction) > 1
        or np.min(estimate) < 0
        or np.max(estimate) > 1
    ):
        raise ValueError("invalid map score")
    count, labels = cv2.connectedComponents(np.asarray(fraction > 0, np.uint8), connectivity=8)
    idx = labels.ravel()
    size = np.bincount(idx, minlength=count)
    mass = np.bincount(idx, weights=fraction.ravel(), minlength=count)
    votes = np.bincount(idx, weights=estimate.ravel(), minlength=count)
    mean = votes / np.maximum(size, 1)
    if channel:
        # A short, wide portion of a reach may be split by the tile edge.
        # Use mean support, not raw length or the number of fragments.
        value = np.clip((mean - 0.08) / 0.42, 0.0, 1.0)
    else:
        # The comparison is anchored to ~20 cell areas. Smaller components
        # can still receive full support when their local evidence warrants it.
        value = np.maximum(np.clip(mass * AREA / 500.0, 0.0, 1.0), np.minimum(1.0, mean / 0.45))
    value[0] = 0
    return value[labels].astype(np.float32)


def prior_map(kind, rgb, cover, estimate=None):
    import cv2

    if kind not in SUPPORTED:
        return rgb
    if rgb.shape != cover.shape[:2] or cover.shape[-1] != 7:
        raise ValueError("inconsistent planes")
    if kind == Land.BUILDING:
        # Only the secondary roof test reads this chart. It still requires
        # an in-frame RGB observation, range and three pose-spaced votes.
        roof = cover[..., 6]
        roof = np.minimum(roof / 0.55, 1.0)
        result = np.maximum(rgb, 0.88 * roof + 0.12 * rgb)
    else:
        if estimate is None or estimate.shape != (*rgb.shape, len(CLASSES)):
            raise ValueError("registration output required")
        if kind == Land.ROAD:
            # High-confidence imagery can recover a road absent from a survey.
            result = aligned_support(kind, rgb, cover, estimate)
        else:
            pred = estimate[..., CLASSES.index(kind)]
            kernel = np.ones((3, 3), np.uint8)
            area = support(kind, rgb, cover)
            trust = np.maximum.reduce(
                [connected_trust(cover[..., i], pred, channel=i == 1) for i in (1, 2, 3)]
            )
            nearby = cv2.dilate(trust, kernel)
            # Retain an independent high-RGB proposal. Keep a floor for
            # uncertain map components without promoting them to a lock.
            result = np.maximum(area * (0.25 + 0.75 * nearby), rgb * (0.65 + 0.35 * nearby))
    return np.clip(result, 0.0, 1.0).astype(np.float32)


class TopologyGuide:
    def __init__(self, aerial, cover, model):
        self.aerial = aerial
        self.cover = cover
        self.model = model
        self.digest = hashlib.sha256(
            ("components-v1:" + aerial.digest + cover.digest + model.digest).encode("ascii")
        ).hexdigest()

    def probability(self, key, crop, kind):
        if kind not in SUPPORTED:
            return self.aerial.probability(key, crop, kind)
        if len(crop) != 4 or any(v % 5 for v in crop):
            raise ValueError("expected a cell-aligned crop")
        x, y, u, v = (int(z // 5) for z in crop)
        if not (0 <= x < u <= 200 and 0 <= y < v <= 200):
            raise ValueError("outside map")
        rgb = self.aerial.probability(key, ALL, kind)
        cover = self.cover.read(key, ALL)
        estimate = None if kind == Land.BUILDING else self.model(cover)
        return prior_map(kind, rgb, cover, estimate)[y:v, x:u].copy()


def roof_adjustment(grid, x, y, z, key, probability, coverage):
    """Calibrate roof evidence from live range and RGB only.

    Apply one bounded odds change on visible, raised plateaux. A relatively
    flat set of high cells is more consistent with a roof than a single
    outlier is. This can also promote a tree or a bridge. The map remains
    a separate check. Never change a zero visual probability or a height.
    """
    import cv2

    from ..zurich import INDEX

    if not len(key):
        return probability
    k = INDEX[int(Land.BUILDING)]
    top = np.full(grid.shape, np.inf, dtype=np.float32)
    top[y, x] = z
    iy, ix = y[key], x[key]
    floor = cv2.erode(top, np.ones((7, 7), np.uint8))[iy, ix]
    # Neighbours need real observations. Out-of-map space cannot contribute.
    pad = np.pad(top, 1, constant_values=np.inf)
    flat = sum(
        (np.abs(pad[iy + i, ix + j] - z[key]) <= 1.6).astype(np.float32)
        for i in range(3)
        for j in range(3)
        if i != 1 or j != 1
    )
    height = np.clip((z[key] - floor - 1.5) / 3.5, 0.0, 1.0)
    weight = height * np.minimum(1.0, flat / 3.0) * (coverage >= 0.5)
    # Very weak visual evidence should not receive the full odds boost.
    gain = 1.0 + 7.0 * weight * np.clip((probability[:, k] - 0.035) / 0.09, 0.0, 1.0)
    adjusted = probability.copy()
    adjusted[:, k] *= gain
    adjusted /= adjusted.sum(axis=1, keepdims=True)
    return adjusted


class RaisedRoof:
    def __init__(self, base):
        self.base = base

    def predict(self, grid, state, cam, rgb, x, y, z):
        key, p, v = self.base.predict(grid, state, cam, rgb, x, y, z)
        return key, roof_adjustment(grid, x, y, z, key, p, v), v


def verifier(inspection, kind):
    return RaisedRoof(inspection) if kind == Land.BUILDING else inspection
