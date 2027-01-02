"""A typed water landmark for relative turns, without a destination coordinate.

The map selects which *kind* of water to investigate. The live oblique model
can confirm broad water only. No class-specific object detector is implied.
There is no access here to the federal subtype layer used after the flight.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from .command import Request
from .instructions import local_support
from .model import Land

TYPES = ("river", "lake", "pool")
ALIASES = {
    "river": ("河流", "河道", "河", "river"),
    "lake": ("湖面", "湖泊", "湖", "lake"),
    "pool": ("水池", "泳池", "游泳池", "pool", "swimming pool"),
}
WORDS = {word: kind for kind, words in ALIASES.items() for word in words}
TOKEN = re.compile(
    r"(?:(?:看见|看到|发现|遇到|检测到)|(?:when (?:you )?(?:see|spot)|on seeing|after seeing) (?:a |the )?)"
    + "("
    + "|".join(re.escape(w) for w in sorted(WORDS, key=len, reverse=True))
    + ")"
    + r"(?=$|[ ,、一-龥])"
)


@dataclass(frozen=True)
class WaterOrder:
    request: Request
    kind: str
    prompt: str

    def __post_init__(self):
        if self.kind not in TYPES or self.request.order.cue != Land.WATER:
            raise ValueError("expected a named water feature")

    @classmethod
    def from_json(cls, obj):
        raw = obj.get("prompt")
        if not isinstance(raw, str):
            raise ValueError("missing water instruction")
        text = unicodedata.normalize("NFKC", raw).strip().lower()
        text = re.sub(r"\s+", " ", text)
        zh = bool(re.search("[一-龥]", text))
        if zh:
            text = text.replace(" ", "")
        match = TOKEN.search(text)
        if not match:
            raise ValueError("choose a river, lake or pool cue")
        # Reuse the checked bilingual leg grammar. Only the cue noun changes.
        base = text[: match.start(1)] + ("水体" if zh else "water") + text[match.end(1) :]
        q = Request.from_json(dict(obj, prompt=base))
        return cls(q, WORDS[match[1]], raw)

    def describe(self, lang):
        zh = lang == "zh"
        text = self.request.order.describe(lang)
        before = "看到河流" if zh else "when you see river"
        after = "看到" + ALIASES[self.kind][0] if zh else "when you see a " + self.kind
        return text.replace(before, after, 1)


def evidence(kind, cover, rgb):
    """Use a single survey channel. A nearby patch can guide a shifted view.

    The 7-channel cantonal chart stores flowing, standing and artificial
    water separately. The 6-class RGB chart does not. Preserve the latter
    as corroboration, never as permission to change one noun into another.
    """
    import cv2

    if kind not in TYPES or rgb.ndim != 2 or cover.shape != (*rgb.shape, 7):
        raise ValueError("a single aligned water and survey plane is required")
    if any(not np.isfinite(v).all() or v.min() < 0 or v.max() > 1 for v in (cover, rgb)):
        raise ValueError("invalid probability or survey area")
    channel = TYPES.index(kind) + 1
    fraction = cover[..., channel]
    width = (0.24, 0.32, 0.55)[channel - 1]
    vote = np.minimum(fraction / width, 1.0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    edge = cv2.dilate(vote, kernel)
    nearby = local_support(vote)
    area = np.maximum(vote, 0.72 * edge)
    area *= 0.76 + 0.24 * np.minimum(1.0, nearby / 0.45)
    # An oblique view of a bank may land in a neighbouring cell, but
    # never extend the proposal beyond the 3 x 3 neighbourhood.
    score = area * (0.88 + 0.12 * rgb)
    return np.clip(score, 0.0, 1.0).astype(np.float32)


class WaterGuide:
    def __init__(self, kind, aerial, cover):
        if kind not in TYPES:
            raise ValueError("unsupported water type")
        self.kind = kind
        self.aerial = aerial
        self.cover = cover
        self.digest = hashlib.sha256(
            ("water-type-v1:" + kind + ":" + aerial.digest + cover.digest).encode("ascii")
        ).hexdigest()

    def probability(self, key, crop, kind):
        if kind != Land.WATER:
            raise ValueError("a water prior cannot guide a different cue")
        return evidence(
            self.kind, self.cover.read(key, crop), self.aerial.probability(key, crop, kind)
        )
