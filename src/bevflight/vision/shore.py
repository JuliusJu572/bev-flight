"""Read a small set of measured posterior archives with specialist water heads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..zurich import IDS
from .alignment import FORMAT, NAMES, AlignedMap

SPECIALISTS = ("pixels", "objects", "context")


class ShoreMap(AlignedMap):
    """Same byte convention as AlignedMap. A distinct manifest and provenance."""

    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "tiles.json").read_bytes()
        self.meta = json.loads(raw)
        if (
            self.meta.get("format") != FORMAT
            or self.meta.get("mode") not in SPECIALISTS
            or self.meta.get("class_ids") != IDS.tolist()
            or self.meta.get("subtypes") != list(NAMES)
            or not self.meta.get("tiles")
        ):
            raise ValueError("unrecognised specialist archive")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.source_label = "survey and canton fractions / " + self.meta["mode"]
