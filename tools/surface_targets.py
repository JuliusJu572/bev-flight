"""Attach federal surface names to *training* rays using first-hit geometry.

These are weak labels. A surveyed pool may be dry or covered, and its
coarse square can include land. An occluding tree or building front keeps
its own class even above a named surface. The annotation code is never
imported into a flight controller.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from air_pairs import OUT, digest, read, unpack
from fused_maps import FIT
from hydrography import grids
from pair_dataset import TILES
from pair_features import FILE, WIDTH, item
from square_teacher import NUM, part

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision.rig_pair import full_rig

LABELS = OUT / "water/training.json"


def labels(grid, ref, pose, z, kind):
    """Rasterize three weak subtypes onto the visible surface, including foreshore uncertainty."""
    y = np.zeros(z.shape, np.uint8)
    for k, cam in enumerate(full_rig(pose)):
        # Class indices here follow Zürich's six-class network plus sky.
        # Only candidate ground pixels are eligible for the weak polygons.
        v, u = np.nonzero((z[k] > 0) & ~np.isin(kind[k], [1, 2, 6]))
        w = cam.unproject(np.column_stack((u, v)) * 5 + 2, z[k, v, u])
        ix = np.floor((w[:, 0] - grid.x0) / grid.cell + 0.5).astype(int)
        iy = np.floor((w[:, 1] - grid.y0) / grid.cell + 0.5).astype(int)
        valid = (ix >= 0) & (iy >= 0) & (ix < grid.width) & (iy < grid.height)
        ty = ref[iy[valid], ix[valid]]
        y[k, v[valid], u[valid]] = np.where(ty <= 3, ty, 0)
    return y


def summarize(y):
    counts = np.array([[np.count_nonzero(row == k) for k in range(4)] for row in y])
    return dict(
        pixels=counts.sum(0),
        views=(counts >= 5).sum(0),
        large=(counts >= 64).sum(0),
        front=counts[::2].sum(0),
        down=counts[1::2].sum(0),
    )


def collect(root, key, ref, meta):
    f = root / "paired/training" / key / "poses.json"
    card = read(f)
    path = item(root, key)
    if digest(f) != meta["poses"] or digest(path) != meta["features"]:
        raise ValueError("different pixels")
    grid = Grid(**card["grid"])
    samples = np.load(path, mmap_mode="r")
    out = np.zeros((NUM, 96, 96), np.uint8)
    for n, obs in enumerate(card["rows"]):
        use = slice(n * 2, n * 2 + 2)
        dense = samples[use]
        # Use full precision depth for reference labels. The half precision
        # feature cache is used only to check the same optical ray order.
        with np.load(f.parent / "targets" / obs["name"]) as r:
            z, k = r["z"], r["kind"]
        if not np.array_equal(dense[:, WIDTH], z.astype(np.float16)) or not np.array_equal(
            dense[:, WIDTH + 1], k
        ):
            raise ValueError("inconsistent supervision")
        out[use] = labels(grid, ref, unpack(obs["pose"]), z, k)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    reference = grids()
    before = read(FILE)
    report = dict(order=["none", "river", "lake", "pool"], source=digest(FILE), tiles={})
    for k in TILES:
        y = collect(a.storage, k, reference[k], before["tiles"][k])
        path = part(a.storage, k, "names")
        if a.check:
            if not np.array_equal(y, np.load(path)):
                raise ValueError("different reference")
        else:
            np.save(path, y)
        row = dict(fit=k in FIT, sha256=digest(path), **summarize(y))
        report["tiles"][k] = row
        print(k, row["pixels"].tolist(), row["views"].tolist(), flush=True)
    if a.check:
        if LABELS.read_text() != dumps(report) + "\n":
            raise ValueError("changed type registration")
    else:
        LABELS.parent.mkdir(parents=True, exist_ok=True)
        LABELS.write_text(dumps(report) + "\n")


if __name__ == "__main__":
    main()
