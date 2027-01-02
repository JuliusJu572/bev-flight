"""Use connected shapes to propose a *type* of water for camera inspection.

Three separate sources are available before a flight: six-channel orthophoto
scores, cadastral area fractions, and a learned translation from the latter to
broad land cover. No input specifies an endpoint, a target coordinate or a
score. The candidate score only steers the gimbal and ranks live measurements.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .model import Land
from .vision.registration import CLASSES
from .vision.topology import ALL
from .water import TYPES, evidence


def _components(fraction, prob, rgb):
    """Reduce the map within each 8-connected component, in units of 5 m cells."""
    import cv2

    count, ids = cv2.connectedComponents((fraction > 0).astype(np.uint8), connectivity=8)
    membership = ids.ravel()

    def total(a):
        values = np.bincount(membership, weights=a.ravel(), minlength=count)
        values[0] = 0
        return values

    area = total(fraction)
    size = np.bincount(membership, minlength=count)
    scale = 1 / size.clip(1)
    return ids, area, total(prob) * scale, total(rgb) * scale


def _ponds(wet, rgb):
    """A compact, persistent water patch absent from the survey may be a pond.

    Reject very thin predictions and anything overlapping a mapped channel,
    pool, or lake. This is deliberately an uncertain shape inference. A new
    excavation, shadow or swimming pool can resemble an unmapped pond.
    """
    import cv2

    mask = (rgb >= 0.35).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    w = stats[:, cv2.CC_STAT_WIDTH]
    h = stats[:, cv2.CC_STAT_HEIGHT]
    dilated = cv2.dilate(wet, np.ones((3, 3), np.uint8))
    overlap = np.bincount(ids.ravel(), weights=dilated.ravel(), minlength=n)
    mean = np.bincount(ids.ravel(), weights=rgb.ravel(), minlength=n) / size.clip(1)
    # 10 cells are 250 square metres. Long ribbons and canals are ambiguous.
    accept = (size >= 10) & (overlap < 0.05 * size) & (mean >= 0.55)
    accept &= np.maximum(w, h) <= 5 * np.minimum(w, h)
    accept[0] = False
    return np.where(accept[ids], 0.62 + 0.32 * rgb, 0.0).astype(np.float32)


def score_map(kind, cover, rgb, registered):
    """Trust whole features, not one isolated fraction, before a live scan."""
    import cv2

    base = evidence(kind, cover, rgb)
    if (
        registered.shape != rgb.shape
        or not np.isfinite(registered).all()
        or registered.min() < 0
        or registered.max() > 1
    ):
        raise ValueError("invalid registration")
    channel = 1 + TYPES.index(kind)
    fraction = cover[..., channel]
    ids, area, translated, aerial = _components(fraction, registered, rgb)
    # The two sources may have different ages. A cast shadow can conceal
    # a whole reach. A survey can include a dry ditch. For a flowing channel
    # prefer evidence along its length. For a basin use surface area as well.
    if kind == "river":
        trust = np.clip((np.maximum(translated, aerial) - 0.05) / 0.10, 0, 1)
    else:
        area_weight = np.clip(area / 20, 0, 1)
        trust = np.minimum(
            1.0, np.maximum.reduce([translated / 0.45, aerial / 0.32, area_weight * 0.83])
        )
        # Conflicting evidence on a still-water polygon must not suppress a
        # stronger nearby candidate by causing a premature turn.
        if kind == "lake":
            trust *= 0.42 + 0.58 * np.clip(np.maximum(aerial / 0.10, translated / 0.65), 0, 1)
    trust[0] = 0
    kernel = np.ones((3, 3), np.uint8)
    weight = cv2.dilate(trust[ids].astype(np.float32), kernel)
    result = base * (0.16 + 0.84 * weight)
    if kind == "lake":
        result = np.maximum(result, _ponds(cover[..., 1:4].max(axis=-1), rgb))
    return np.clip(result, 0, 1).astype(np.float32)


class ConnectedGuide:
    """A fixed-size map per tile. Cropping cannot truncate a connected feature."""

    def __init__(self, kind, aerial, cover, model):
        if kind not in TYPES:
            raise ValueError("unsupported water type")
        self.kind = kind
        self.aerial = aerial
        self.cover = cover
        self.model = model
        ident = "connected-water-v1:" + kind + ":" + aerial.digest + cover.digest + model.digest
        self.digest = hashlib.sha256(ident.encode("ascii")).hexdigest()

    def probability(self, key, crop, kind):
        if kind != Land.WATER or len(crop) != 4 or any(v % 5 for v in crop):
            raise ValueError("expected a water cue and a five metre crop")
        x, y, u, v = (int(z // 5) for z in crop)
        if not (0 <= x < u <= 200 and 0 <= y < v <= 200):
            raise ValueError("outside tile")
        rgb = self.aerial.probability(key, ALL, kind)
        cover = self.cover.read(key, ALL)
        projected = self.model(cover)[..., CLASSES.index(kind)]
        return score_map(self.kind, cover, rgb, projected)[y:v, x:u].copy()
