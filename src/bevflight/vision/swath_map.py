"""Read a soft prior from an earlier, independent coverage patrol.

Only the six posterior bytes reach the corridor builder. Neither its height
history nor the JPEG is a runtime input. A hole has exactly uniform mass.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..zurich import IDS
from .chart import Chart

SOURCE = "earlier simulated mapping patrol"
MODES = ("rgb", "relief", "transfer")


def pack(prob, seen):
    if (
        prob.shape != (200, 200, 6)
        or seen.shape != prob.shape[:2]
        or seen.dtype != bool
        or not np.isfinite(prob).all()
        or np.any(prob < 0)
        or not np.allclose(prob.sum(-1), 1, rtol=0, atol=2e-5)
    ):
        raise ValueError("invalid forecast or coverage mask")
    p = np.rint(255 * prob).astype(np.uint8)
    p[~seen] = 42  # Exactly uniform after the reader's normalisation.
    return p


class SurveyMap(Chart):
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "tiles.json").read_bytes()
        self.meta = json.loads(raw)
        if (
            self.meta.get("source") != SOURCE
            or self.meta.get("mode") not in MODES
            or self.meta.get("class_ids") != IDS.tolist()
            or not self.meta.get("tiles")
        ):
            raise ValueError("unknown mapping patrol format")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.source_label = SOURCE + " / " + self.meta["mode"]
