"""Use a stored subtype probability to point an oblique camera.

The two-dimensional support is a steering preference for the gimbal. Only
the live visual recogniser can supply evidence at the current pose.
"""

from __future__ import annotations

import hashlib

import numpy as np

from ..model import Land
from .alignment import NAMES


def neighbourhood(scores):
    """One 5 m registration cell of uncertainty with distance attenuation.

    Avoid treating neighbouring, strongly correlated cells as independent
    observations. The vote count is still solely a count of camera poses.
    """
    import cv2

    if (
        scores.ndim != 2
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1.00001
    ):
        raise ValueError("expected one calibrated type plane")
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    square = np.ones((3, 3), np.uint8)
    return (
        np.maximum.reduce(
            [
                scores,
                cv2.dilate(scores, cross) * 0.85,
                cv2.dilate(scores, square) * 0.72,
            ]
        )
        .clip(0, 1)
        .astype(np.float32)
    )


class TypeGuide:
    """The only command input is a requested noun. No labelled destination."""

    def __init__(self, atlas, word, *, near=True):
        if word not in NAMES:
            raise ValueError("unknown water class")
        self.atlas = atlas
        self.kind = word
        self.near = near
        version = f"water-table-v1:{atlas.digest}:{word}:{int(near)}"
        self.digest = hashlib.sha256(version.encode()).hexdigest()

    def probability(self, key, crop, kind):
        if kind != Land.WATER:
            raise ValueError("this guide requires a water type")
        if not self.near:
            return self.atlas.typed(key, crop, self.kind)
        x, y, a, b = crop
        if not (0 <= x < a <= 1000 and 0 <= y < b <= 1000) or any(t % 5 for t in crop):
            raise ValueError("invalid crop")
        # Priors can support a nearby observed cell. An unobserved square
        # carries no evidence at all, including after spatial pooling.
        _, types, seen = self.atlas.read(key)
        plane = neighbourhood(types[..., NAMES.index(self.kind)])
        plane[~seen] = 0
        return plane[y // 5 : b // 5, x // 5 : a // 5].copy()
