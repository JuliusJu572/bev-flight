"""Optional cantonal survey support for airborne landmark prompts.

The cadastral source is an external geographic prior. It is separate from
the RGB predictor and the simulator's federal vector-tile labels. Products
can share underlying surveys, so no independence assumption is justified.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from ..instructions import local_support
from ..model import Land

KINDS = ("street", "flowing", "still", "basin", "path", "woodland", "roof")


class Cover:
    def __init__(self, root: Path):
        self.root = Path(root)
        data = (self.root / "tiles.json").read_bytes()
        self.digest = hashlib.sha256(data).hexdigest()
        info = json.loads(data)
        if (
            info["format"] != 1
            or info["crs"] != "EPSG:2056"
            or tuple(info["kind"]) != KINDS
            or info["unit"] != "percent area"
        ):
            raise ValueError("invalid survey metadata")
        self.keys = info["tiles"]

    def read(self, key, crop):
        if key not in self.keys or not re.fullmatch("[0-9]{4}-[0-9]{4}", key):
            raise ValueError("missing survey area")
        west, south, east, north = crop
        if not (
            0 <= west < east <= 1000
            and 0 <= south < north <= 1000
            and not any(t % 5 for t in crop)
        ):
            raise ValueError("invalid survey window")
        path = self.root / (key + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.keys[key]["sha256"]:
            raise ValueError("mismatched survey fractions")
        with np.load(path, allow_pickle=False) as z:
            a = z["cover"]
        if a.dtype != np.uint8 or a.shape != (200, 200, len(KINDS)) or a.max() > 100:
            raise ValueError("invalid coverage")
        return a[south // 5 : north // 5, west // 5 : east // 5].astype(np.float32) * 0.01


def support(kind, aerial, cover):
    """Support score only. It makes no claim of calibrated likelihood."""
    import cv2

    if kind not in (Land.WATER, Land.ROAD):
        return aerial
    if cover.shape != (*aerial.shape, len(KINDS)):
        raise ValueError("survey misalignment")
    # A narrow line can occupy a small fraction of a cell. Spread evidence at
    # most one cell to tolerate the shift between a river bank and its centre.
    street, flow, still, basin, _, _, _ = np.moveaxis(cover, -1, 0)
    if kind == Land.WATER:
        # Retain the basin class separately. A pool may be drained, and an
        # old channel may be buried. This can only nominate a camera view.
        water = np.maximum(flow, still)
        raw = np.maximum(np.minimum(1.0, water / 0.22), 0.86 * np.minimum(1.0, basin / 0.65))
    else:
        raw = np.minimum(1.0, street / 0.60)
    patch = local_support(raw)
    nearby = cv2.dilate(raw, np.ones((3, 3), np.uint8))
    confidence = np.maximum(raw, 0.67 * nearby) * (0.80 + 0.20 * np.minimum(1.0, patch / 0.50))
    # Both priors can be wrong. Neither is sufficient for a trigger.
    return np.clip(0.80 * confidence + 0.20 * aerial, 0.0, 1.0).astype(np.float32)


class SurveyGuide:
    """Drop-in ranking field. It cannot set yaw, goals, occupied or visible cells."""

    def __init__(self, aerial, cover):
        self.aerial = aerial
        self.cover = cover
        self.digest = hashlib.sha256((aerial.digest + cover.digest).encode("ascii")).hexdigest()

    def probability(self, key, crop, kind):
        rgb = self.aerial.probability(key, crop, kind)
        if kind not in (Land.ROAD, Land.WATER):
            return rgb
        return support(kind, rgb, self.cover.read(key, crop))
