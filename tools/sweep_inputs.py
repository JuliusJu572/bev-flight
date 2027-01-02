"""Turn independent RGB surveys and measured returns into training tensors.

Supervision is geographically restricted to the original 19 fitting tiles.
Labels come from the released simulation geometry *after* all features are
constructed. Unobserved cells are ignored, including in the auxiliary loss.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from chart_texture import texture
from fusion_data import CALIBRATION
from PIL import Image
from sweep_flights import BASE, ROOT, TILES, digest, read, verify

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich import INDEX

SEED = 862314
RGB_CHANNELS = 28
SIDE = 200
CHANNELS = RGB_CHANNELS + 9
VIEW = ("clean", "dim", "bright")


def load_capture(folder, key):
    root = folder / key
    with Image.open(root / "mosaic.jpg") as im:
        if im.size != (2000, 2000):
            raise ValueError("expected 0.5 m samples in a north-up image")
        rgb = np.asarray(im.convert("RGB"))
    with np.load(root / "returns.npz", allow_pickle=False) as d:
        hits, z = d["hits"], d["top"]
    if hits.shape != (SIDE, SIDE) or not np.array_equal(hits > 0, np.isfinite(z)):
        raise ValueError("missing observations")
    return rgb, hits, z


def relief(top, seen):
    """Features invariant to global elevation. Missing heights cannot vote."""
    import cv2

    if seen.dtype != bool or top.shape != seen.shape or not np.isfinite(top[seen]).all():
        raise ValueError("invalid survey mask or measured surface")
    z = np.where(seen, top, 0).astype(np.float64)
    # Subtract a common origin before forming height moments.
    z = np.where(seen, z - np.mean(z[seen]) if seen.any() else z, 0).astype(np.float32)
    low, high = np.where(seen, z, 1e5), np.where(seen, z, -1e5)
    out = []
    for radius in (1, 3, 9):
        side = radius * 2 + 1
        kernel = np.ones((side, side), np.uint8)
        minimum = cv2.erode(low, kernel)
        maximum = cv2.dilate(high, kernel)
        out.extend([np.log1p(np.maximum(z - minimum, 0)), np.log1p(np.maximum(maximum - z, 0))])

    def box(x):
        return cv2.boxFilter(x, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)

    n = box(seen.astype(np.float32)).clip(1)
    mean = box(z) / n
    std = np.sqrt(np.maximum(0, box(z * z) / n - mean**2))
    out.extend([(z - mean) / 5, np.log1p(std), seen.astype(np.float32)])
    features = np.stack(out, axis=-1)
    features[~seen] = 0
    return np.clip(features, -4, 4).astype(np.float32)


def describe(rgb, top, seen):
    features = texture(rgb).astype(np.float32) / 32.0
    features[~seen] = 0
    extra = relief(top, seen)
    x = np.concatenate((features, extra), -1)
    if x.shape != (SIDE, SIDE, CHANNELS) or not np.isfinite(x).all():
        raise ValueError("malformed observed-cell tensor")
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def appearance(rgb, key, variant):
    """Bounded perturbations applied to the already acquired RGB mosaic."""
    if variant == "clean":
        return rgb
    if variant not in VIEW:
        raise ValueError(variant)
    import cv2

    seed = int.from_bytes(hashlib.sha256((key + variant).encode()).digest()[:4], "little")
    rng = np.random.default_rng(SEED + seed)
    gain = rng.uniform(0.68, 0.87) if variant == "dim" else rng.uniform(1.16, 1.36)
    scale = (gain * rng.uniform(0.94, 1.06, 3)).astype(np.float32)
    img = rgb.astype(np.float32)
    img *= scale
    img += rng.standard_normal(img.shape, dtype=np.float32) * rng.uniform(2, 9)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if variant == "dim":
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
    return img


def make(folder, key, root, cache):
    if key not in TILES:
        raise ValueError("no labels outside the fitting partition")
    rgb, hits, z = load_capture(folder, key)
    seen = hits > 0
    x = np.stack([describe(appearance(rgb, key, v), z, seen) for v in VIEW]).astype(np.float16)
    # No reference path, overhead RGB, class or terrain field was consumed above.
    scene = load_mesh_tile(root, key, render=False)
    y = np.where(seen, INDEX[scene.semantic], 255).astype(np.uint8)
    if y[seen].max() >= 6:
        raise ValueError("unknown training class")
    np.savez(cache, x=x, y=y, seen=seen, seed=SEED)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--storage", type=Path, default=ROOT / "runs/sweeps")
    p.add_argument("--out", type=Path, default=ROOT / "runs/sweep-features")
    p.add_argument("--only", nargs="+", choices=TILES)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    info = {}
    records = read(BASE / "train.json") if not a.only else None
    for key in a.only or TILES:
        row = verify(a.storage, key)
        if records is not None and row != records[key]:
            raise ValueError("training record mismatch")
        dst = a.out / (key + ".npz")
        receipt = a.out / (key + ".json")
        settings = dict(
            rgb=row["rgb_sha256"],
            returns=row["range_sha256"],
            seed=SEED,
            views=list(VIEW),
            split="calibration" if key in CALIBRATION else "fit",
            code=digest(Path(__file__)),
        )
        if not (a.resume and dst.exists() and receipt.exists()):
            make(a.storage, key, a.maps, dst)
            receipt.write_text(
                json.dumps(dict(settings=settings, sha256=digest(dst)), indent=2) + "\n"
            )
        saved = read(receipt)
        if saved["settings"] != settings or saved["sha256"] != digest(dst):
            raise ValueError("stale sweep features")
        with np.load(dst, allow_pickle=False) as f:
            seen = f["seen"]
            counts = np.bincount(f["y"][seen], minlength=6)
            if int(counts.sum()) != row["observed"]:
                raise ValueError("incorrect number of supervised cells")
            info[key] = dict(**saved, counts=counts.tolist())
            print(key, settings["split"], counts, flush=True)
    if not a.only:
        (a.out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
