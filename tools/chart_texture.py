"""Describe fine colour and texture details in the public RGB ortho alone.

Under the same 5 m grid, two cells can share a 14-pixel token yet differ in
fine texture or colour. Keep cell statistics rotation-invariant. D4 training
can then transform the grid without mistaking a gradient for a scalar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from east_panel import area
from PIL import Image

from bevflight.zurich import BLIND, HELD, MORE, TARGET, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

TILES = (*TRAIN, *MORE, *EXPANSION, *HELD, *BLIND, *EXTENT, *RESERVE)


def photo(root, tile):
    source = (
        root if tile == TARGET and (root / "ortho.jpg").is_file() else root / tile
    ) / "ortho.jpg"
    with Image.open(source) as im:
        if im.size != (2000, 2000):
            raise ValueError("expected a 0.5 m ortho")
        rgb = np.array(im.convert("RGB"))
    return rgb, hashlib.sha256(source.read_bytes()).hexdigest()


def texture(rgb):
    import cv2

    def cells(image, k=10):
        h, w = image.shape[:2]
        return image.reshape(h // k, k, w // k, k, -1).transpose(0, 2, 1, 3, 4)

    def mean(x):
        return cells(x).mean((2, 3))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    a = cells(rgb).astype(np.float32) / 255.0
    centre = a[:, :, 3:7, 3:7].mean((2, 3))
    average = a.mean((2, 3))
    chroma = average / (average.mean(-1, keepdims=True) + 0.03)
    s = a.std((2, 3))
    # Keep colour contrast and rotation-invariant texture anisotropy.
    out = [
        (average - 0.35) * 6,
        s * 12,
        (chroma - 1) * 6,
        (centre - average) * 12,
        a.min((2, 3)) * 4.0,
        (a.max((2, 3)) - average) * 6.0,
    ]
    del a
    for scale in (0.0, 1.4, 3.5):
        plane = cv2.GaussianBlur(gray, (0, 0), scale) if scale else gray
        x = cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=3)
        y = cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=3)
        xx, yy, xy = mean(x * x), mean(y * y), mean(x * y)
        strength = np.sqrt(xx + yy)
        coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 0.001)
        out.extend(
            [strength * (3.0 + scale), coherence * 2.0, mean(abs(plane - gray)) * 14]
            if scale
            else [strength * 3.0, coherence * 2.0]
        )
    # Excess green and blue. This feature is independent of tile coordinates.
    r, g, b = np.moveaxis(chroma, -1, 0)
    out.extend([((2 * g - r - b) * 4.0)[..., None], ((b - r) * 5.0)[..., None]])
    feat = np.concatenate(out, axis=-1)
    return np.clip(np.rint(feat[::-1] * 32.0), -127, 127).astype(np.int8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+", choices=TILES)
    p.add_argument("--field", action="store_true", help="separate eight-tile audit")
    p.add_argument("--outer", action="store_true", help="new eight-tile transfer area")
    p.add_argument("--east", action="store_true", help="Zürich east transfer panel")
    p.add_argument("--valley", action="store_true", help="Limmat valley transfer panel")
    args = p.parse_args()
    args.panel = (
        area(args.field, args.outer, args.valley, args.east)
        if args.field or args.outer or args.valley or args.east
        else None
    )
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.panel or args.only or TILES:
        rgb, digest = photo(args.map_root, name)
        start = perf_counter()
        a = texture(rgb)
        sec = perf_counter() - start
        np.save(args.out / (name + ".npy"), a, allow_pickle=False)
        meta = dict(
            spec=dict(encoder_sha256=None, arch="texture", rgb_sha256=digest, tile=name),
            seconds=round(sec, 4),
            shape=list(a.shape),
        )
        (args.out / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
        print(name, a.shape, round(sec, 4), flush=True)


if __name__ == "__main__":
    main()
