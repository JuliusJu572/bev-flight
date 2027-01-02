"""Optional text-conditioned search without target coordinates.

The text gate compares the live nadir view with phrases. Geometry localises
a proposal and Search separately checks that successive poses agree. None
of the adapters receives a reference map or a semantic label.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..exploration import Detection
from .courts import clay_courts, track_stadium

TAGS = (
    "red clay tennis courts",
    "an outdoor athletics stadium with a running track",
    "a football field",
    "a school",
    "buildings",
    "a city street",
    "trees",
    "a river",
    "a parking lot",
    "a construction site",
    "grass",
)
TEMPLATES = ("an aerial photograph of {}", "a satellite image of {}", "a drone photo of {}")
KEYS = ("clay tennis courts", "running track stadium")
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
ALIASES = {
    **dict.fromkeys(
        (
            "红土网球场",
            "红土球场",
            "红土网球场地",
            "clay tennis courts",
            "clay tennis court",
            "red clay tennis courts",
            "red clay tennis court",
        ),
        KEYS[0],
    ),
    **dict.fromkeys(
        (
            "体育场",
            "环形跑道体育场",
            "田径场",
            "带跑道的体育场",
            "椭圆跑道体育场",
            "stadium",
            "athletics stadium",
            "running track stadium",
            "stadium with a running track",
        ),
        KEYS[1],
    ),
}


def target(prompt):
    """Resolve a single affirmative noun phrase. Additional clauses require a mission file."""
    text = " ".join(prompt.strip(" \t\r\n。.!！").lower().split())
    text = re.sub(r"^(?:请)?(?:飞到|飞往|寻找|找到|搜索|去)\s*", "", text)
    text = re.sub(
        r"^(?:(?:please )?(?:fly to|look for|find|search for) )?(?:(?:the|a|an) )?", "", text
    )
    if text not in ALIASES:
        raise ValueError("expected a single clay-court or athletics-stadium request")
    return ALIASES[text]


def verify(path: Path, sha: str):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    if h.hexdigest() != sha:
        raise ValueError(f"unexpected checkpoint digest for {path.name}")


@dataclass(frozen=True)
class GroundingView:
    rgb: np.ndarray
    depth: np.ndarray

    @classmethod
    def observed(cls, image):
        """Neither the class buffer nor dense target depth reaches a plugin."""
        sparse = np.zeros_like(image.depth)
        sparse[4::8, 4::8] = image.depth[4::8, 4::8]
        return cls(image.rgb.copy(), sparse)


class ClipRanker:
    """Frozen OpenAI CLIP ViT-B/32. Relative softmax scores depend on the text bank."""

    def __init__(self, path: Path, device="cpu"):
        verify(path, CLIP_SHA)
        import clip
        import torch
        from clip.model import build_model

        self.device = device
        self.torch = torch
        with torch.inference_mode():
            # The original release is a verified TorchScript file. In newer
            # PyTorch releases the public jit.load alias can be absent.
            load = getattr(torch.jit, "load", None) or torch.jit._serialization.load
            weights = load(str(path), map_location="cpu").state_dict()
            self.model = build_model(weights).float().eval().to(device)
            del weights
            bank = clip.tokenize([p.format(tag) for p in TEMPLATES for tag in TAGS]).to(device)
            vec = self.model.encode_text(bank)
            desc = torch.nn.functional.normalize(vec, dim=-1).reshape(
                len(TEMPLATES), len(TAGS), -1
            )
            self.text = torch.nn.functional.normalize(desc.mean(0), dim=-1)
            self.process = clip.clip._transform(self.model.visual.input_resolution)

    def __call__(self, rgb):
        from PIL import Image

        with self.torch.inference_mode():
            pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            x = self.process(Image.fromarray(pixels))[None].to(self.device)
            code = self.torch.nn.functional.normalize(self.model.encode_image(x), dim=-1)
            return (100 * code @ self.text.T).softmax(-1)[0].cpu().numpy()


class TextGate:
    def __init__(self, query, rank, threshold=0.35):
        if query not in KEYS or not 0 < threshold < 1:
            raise ValueError(
                "an explicit supported target and a probability threshold are required"
            )
        self.query = query
        self.index = KEYS.index(query)
        self.rank = rank
        self.threshold = threshold
        self.propose = (clay_courts, track_stadium)[self.index]
        self.records = []

    def __call__(self, cam, image, time):
        p = np.asarray(self.rank(image.rgb))
        if (
            p.shape != (len(TAGS),)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not np.isclose(p.sum(), 1, atol=1e-5)
        ):
            raise ValueError("invalid text ranking")
        score = float(p[self.index])
        best = int(np.argmax(p))
        accepted = best == self.index and score >= self.threshold
        hit = self.propose(cam, image) if accepted else None
        self.records.append(
            dict(
                time=time,
                best=TAGS[best],
                requested=score,
                accepted=accepted,
                proposal=hit is not None,
            )
        )
        if hit is not None:
            return replace(hit, score=min(hit.score, score), source="clip+" + hit.source)
        return None


def ground_box(camera, depth, boxes, threshold):
    """Use only the inner, sampled optical depths of complete RGB detections."""
    values = []
    for item in boxes:
        if len(item) != 5 or not np.isfinite(item).all():
            continue
        conf, x0, y0, x1, y1 = map(float, item)
        if not (
            threshold <= conf <= 1
            and 1 <= x0 < x1 <= camera.width - 1
            and 1 <= y0 < y1 <= camera.height - 1
        ):
            continue
        values.append((conf, x0, y0, x1, y1))
    for score, x0, y0, x1, y1 in sorted(values, reverse=True):
        u, v = (x0 + x1) / 2, (y0 + y1) / 2
        cols = np.arange(4, camera.width, 8)
        rows = np.arange(4, camera.height, 8)
        xs = cols[abs(cols - u) <= (x1 - x0) * 0.23]
        ys = rows[abs(rows - v) <= (y1 - y0) * 0.23]
        local = depth[np.ix_(ys, xs)]
        ranges = local[np.isfinite(local) & (local > 0)]
        if len(ranges) < 4:
            continue
        q1, z, q3 = np.percentile(ranges, (25, 50, 75))
        if q3 - q1 > max(3.0, 0.15 * z):
            continue
        xyz = camera.unproject(np.array([u, v]), z)
        return Detection((u, v), tuple(map(float, xyz)), score, "world", min(x1 - x0, y1 - y0) / 2)
    return None


class BoxGate:
    """A model-neutral adapter from an RGB-only box provider to the search loop."""

    def __init__(self, predict, threshold=0.12):
        if not 0 < threshold < 1:
            raise ValueError("invalid box threshold")
        self.predict = predict
        self.threshold = threshold
        self.records = []

    def __call__(self, cam, image, time):
        boxes = list(self.predict(image.rgb))
        hit = ground_box(cam, image.depth, boxes, self.threshold)
        self.records.append(dict(time=time, boxes=len(boxes), proposal=hit is not None))
        return hit
