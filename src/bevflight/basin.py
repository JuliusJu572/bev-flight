"""Context for small bodies of water in the Zürich simulator.

The broad-water image model can assign a high score to a bridge shadow or
to a dry basin. Nearby survey support is stronger evidence of a *type* than
an isolated image prediction. Neither source grants a turn by itself.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .model import Land
from .vision.inspection import Inspector, features
from .vision.registration import CLASSES
from .vision.topology import ALL
from .vision.urban_features import probabilities
from .water import TYPES
from .waterways import ConnectedGuide, score_map
from .zurich import INDEX


def candidates(cover, rgb):
    """Propose unlabeled water bodies only beyond a nearby mapped feature.

    A row of small patches of roughly equal size can indicate engineered
    basins. Suppress that interpretation when the image overlaps a mapped
    road, roof or water feature. The shape inference remains fallible.
    """
    import cv2

    if (
        cover.shape != (*rgb.shape, 7)
        or not np.isfinite(cover).all()
        or not np.isfinite(rgb).all()
    ):
        raise ValueError("coverage and image probability must align")
    if min(cover.min(), rgb.min()) < 0 or max(cover.max(), rgb.max()) > 1:
        raise ValueError("expected fractions")
    n, group, boxes, xy = cv2.connectedComponentsWithStats(np.uint8(rgb >= 0.35), connectivity=8)
    size = boxes[:, cv2.CC_STAT_AREA]
    width = boxes[:, cv2.CC_STAT_WIDTH]
    height = boxes[:, cv2.CC_STAT_HEIGHT]

    def mean(a):
        return np.bincount(group.ravel(), weights=a.ravel(), minlength=n) / size.clip(1)

    wet = cover[..., 1:4].max(-1)
    hard = np.maximum(cover[..., 0], cover[..., 6])
    prior = cv2.dilate(wet, np.ones((3, 3), np.uint8))
    free = (mean(prior) < 0.05) & (mean(hard) < 0.15)
    # One observation footprint: a square 200 m to a side. If a known pond
    # or pool lies here, let the typed map and live view resolve it first.
    shore = cv2.boxFilter(
        cover[..., 2:4].max(-1), -1, (41, 41), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    local = mean(shore) < 10
    compact = np.maximum(width, height) <= 5 * np.minimum(width, height)
    valid = (size >= 6) & compact & free & local
    valid[0] = False
    average = mean(rgb)
    active = np.flatnonzero(valid & (size <= 30) & (average >= 0.45))
    grouped = np.zeros(n, dtype=bool)
    # No distance matrix proportional to the square of the tile size.
    for i in active:
        dx, dy = (xy[active] - xy[i]).T
        ratio = size[active] / size[i]
        close = (dx**2 + dy**2 <= 30**2) & (dx**2 + dy**2 >= 3**2)
        grouped[i] = np.any(close & (ratio >= 0.5) & (ratio <= 2))
    pond = valid & (size >= 10) & (average >= 0.55) & ~grouped
    return pond[group], grouped[group]


def context_map(kind, cover, rgb, registered):
    """Retain the original component guide except for anonymous patches."""
    import cv2

    if kind not in TYPES:
        raise ValueError("unknown water cue")
    base = score_map(kind, cover, rgb, registered)
    if kind == "river":
        return base
    shore = cover[..., 2 if kind == "lake" else 3]
    mapped = cv2.dilate(shore, np.ones((3, 3), np.uint8)) > 0
    ponds, basins = candidates(cover, rgb)
    proposed = ponds if kind == "lake" else basins
    strength = np.where(proposed, 0.62 + 0.32 * rgb, 0.0).astype(np.float32)
    # Compensate for one cell of registration error, just as for the
    # cadastral prior. Require the image and kinematics tests in CuePilot.
    near = cv2.dilate(strength, np.ones((3, 3), np.uint8))
    return np.maximum(np.where(mapped, base, 0), np.maximum(strength, 0.8 * near)).astype(
        np.float32
    )


class RegionGuide(ConnectedGuide):
    def __init__(self, kind, aerial, cover, model):
        super().__init__(kind, aerial, cover, model)
        self.digest = hashlib.sha256(
            ("neighbourhood-v1:" + self.digest).encode("ascii")
        ).hexdigest()

    def probability(self, key, crop, kind):
        if kind != Land.WATER or len(crop) != 4 or any(v % 5 for v in crop):
            raise ValueError("water cue and aligned crop required")
        x, y, u, v = (int(z // 5) for z in crop)
        if not (0 <= x < u <= 200 and 0 <= y < v <= 200):
            raise ValueError("outside map")
        cover = self.cover.read(key, ALL)
        rgb = self.aerial.probability(key, ALL, kind)
        return context_map(self.kind, cover, rgb, self.model(cover)[..., CLASSES.index(kind)])[
            y:v, x:u
        ].copy()


class BasinInspector:
    """Use several existing views of the *same* frame as a single score.

    The three feature heads vary in image context and training mixture. One
    deals better with dim flat patches, another with brightly lit pools.
    Select the most water-sensitive head per patch only for a basin prompt.
    This is a recall-oriented score, not a calibrated probability. We never
    count different heads as separate votes or new measurements.
    """

    def __init__(self, root):
        self.networks = [
            Inspector(root / name / "surface.onnx").model
            for name in ("inspection-focus", "inspection-context", "inspection")
        ]
        if any(net.get_inputs()[0].shape != [1, 24, 48, 48] for net in self.networks):
            raise ValueError("a model has the wrong footprint")

    def predict(self, grid, state, cam, rgb, x, y, z):
        patch, key, (j, i) = features(grid, state, cam, rgb, x, y, z)

        def read(net):
            logits = net.run(None, {"features": patch[None]})[0]
            return probabilities(logits)[0, :, j, i]

        scores = np.stack([read(net) for net in self.networks], axis=0)
        choice = scores[..., INDEX[Land.WATER]].argmax(0)
        return key, scores[choice, np.arange(len(key))], patch[13, j, i]
