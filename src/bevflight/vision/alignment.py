"""Compact, mass-preserving map for conditional water cues and ordinary costs.

The six-way height-map posterior and two typed amounts fit in eight bytes.
The third water amount is an exact difference, not another observation.
Unobserved squares use a reserved uniform pattern. They are never eligible
for a typed assertion. This archive is a prior and has no motion authority.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from ..model import Land
from ..zurich import IDS, INDEX
from .swath_map import SurveyMap

FORMAT = "aligned-survey-v1"
WATER_INDEX = int(INDEX[int(Land.WATER)])
NAMES = ("river", "lake", "pool")
LABELS = {
    "joint": "survey camera, range and canton coverage",
    "patrol": "survey camera and range",
    "canton": "canton coverage supervised on observed cells",
}


def _apportion(mass, units):
    """Largest remainders, breaking ties in model channel order."""
    desired = mass.astype(np.float64) * units[..., None]
    low = np.floor(desired).astype(np.int32)
    residual = units - low.sum(-1)
    if np.any(residual < 0) or np.any(residual > mass.shape[-1]):
        raise ValueError("invalid probability budget")
    order = np.argsort(-(desired - low), axis=-1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(mass.shape[-1]), order.shape), -1)
    return (low + (rank < residual[..., None])).astype(np.uint8)


def pack_typed(broad, subtypes, seen):
    if (
        broad.shape != (*seen.shape, 6)
        or seen.ndim != 2
        or seen.dtype != bool
        or subtypes.shape != (*seen.shape, 3)
        or not np.isfinite(broad).all()
        or not np.isfinite(subtypes).all()
        or min(broad.min(), subtypes.min()) < 0
        or np.max(abs(broad.sum(-1) - 1.0)) > 2.0e-5
        or np.max(abs(subtypes.sum(-1) - broad[..., WATER_INDEX])) > 2.0e-5
    ):
        raise ValueError("expected water amounts within the generic posterior")
    base = broad.astype(np.float64)
    base = base / base.sum(-1, keepdims=True)
    quant = _apportion(base, np.full(seen.shape, 255, np.int32))
    sub = subtypes.astype(np.float64)
    volume = sub.sum(-1, keepdims=True)
    conditional = np.divide(sub, volume, out=np.full_like(sub, 1.0 / 3), where=volume > 0)
    buckets = _apportion(conditional, quant[..., WATER_INDEX].astype(np.int32))
    quant[~seen] = 42
    buckets[~seen] = 0
    return np.concatenate([quant, buckets[..., :2]], axis=-1)


def unpack_typed(packed):
    if packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[-1] != 8:
        raise ValueError("expected 8 unsigned bytes per grid column")
    broad = packed[..., :6]
    observed = broad.sum(-1) == 255
    if np.any(broad[~observed] != 42) or np.any(packed[..., 6:][~observed] != 0):
        raise ValueError("invalid unknown-cell encoding")
    a, b = (x.astype(np.int16) for x in (packed[..., 6], packed[..., 7]))
    c = broad[..., WATER_INDEX].astype(np.int16) - a - b
    if np.any(c < 0):
        raise ValueError("class subtypes exceed the parent probability")
    typed = np.stack((a, b, c), axis=-1).astype(np.float32) / 255
    typed[~observed] = 0
    return broad / broad.sum(-1, keepdims=True, dtype=np.float32), typed, observed


class AlignedMap(SurveyMap):
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "tiles.json").read_bytes()
        self.meta = json.loads(raw)
        if (
            self.meta.get("format") != FORMAT
            or self.meta.get("mode") not in LABELS
            or self.meta.get("class_ids") != IDS.tolist()
            or self.meta.get("subtypes") != list(NAMES)
            or not self.meta.get("tiles")
        ):
            raise ValueError("invalid aligned survey archive")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.source_label = LABELS[self.meta["mode"]]

    def read(self, key):
        if not re.fullmatch("[0-9]{4}-[0-9]{4}", key) or key not in self.meta["tiles"]:
            raise ValueError("unregistered tile")
        file = self.root / (key + ".npz")
        if hashlib.sha256(file.read_bytes()).hexdigest() != self.meta["tiles"][key]["sha256"]:
            raise ValueError("unexpected posterior bytes")
        with np.load(file, allow_pickle=False) as pack:
            p = pack["data"]
        if p.shape != (200, 200, 8):
            raise ValueError("expected one kilometre square")
        return unpack_typed(p)

    def _open(self, key, kind):
        return self.read(key)[0][..., INDEX[int(kind)]].copy()

    def typed(self, key, crop, name):
        a, b, x, y = crop
        if (
            name not in NAMES
            or not (0 <= a < x <= 1000 and 0 <= b < y <= 1000)
            or any(t % 5 for t in crop)
        ):
            raise ValueError("expected an aligned single-tile type request")
        return self.read(key)[1][b // 5 : y // 5, a // 5 : x // 5, NAMES.index(name)].copy()
