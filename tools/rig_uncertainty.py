"""Tile-paired effects on the exact same rays, including the hard pull.

Only sufficient statistics are retained here. The --check path is usable
on a clean checkout. Add --verify to re-read the offline first-hit counts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from air_pairs import OUT, digest, order_path, plans, read
from ray_benchmark import PHYSICAL
from transfer_alignment import record
from transfer_paired import draw


def summarize(root, cases, baseline):
    groups = {}
    if list(cases) != list(baseline["cases"]):
        raise ValueError("different camera order")
    for key, info in cases.items():
        path = root / "ray-accuracy" / (key + ".npz")
        with np.load(path, allow_pickle=False) as src:
            if src["stamp"].item() != baseline["cases"][key]["stamp"]:
                raise ValueError("counter source changed")
            # matched pixels, [camera, model, support / error sum / within 5]
            stats = src["stats"][:, 2][:, :, [0, 3, 5]]
            if not (stats[:, :, 0] == stats[:, 0:1, 0]).all():
                raise ValueError("nonidentical support")
        tile = info["tile"]
        groups.setdefault(tile, np.zeros_like(stats))
        groups[tile] += stats
    return {k: v.tolist() for k, v in sorted(groups.items())}


def ratio(stats, index):
    return stats[..., index] / stats[..., 0].clip(1)


def estimate(table, base, draws=4000, seed=51974):
    values = np.array(list(table.values()))
    n = len(values)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    out = {}
    if n < 2 or values.shape != (n, 2, len(PHYSICAL), 3):
        raise ValueError("wrong tile statistics")
    for name, block in zip(
        ("front", "down", "both"), (values[:, 0], values[:, 1], values.sum(1)), strict=True
    ):
        total = block.sum(0)
        for j, m in enumerate(PHYSICAL):
            ref = base["metrics"][name]["matched"][m]
            if total[j, 0] != ref["n"] or not np.allclose(
                ratio(total[j], 1), ref["mae_3d"], rtol=0, atol=1e-6
            ):
                raise ValueError("different aggregate " + name + " / " + m)
        samples = np.einsum("bt,tij->bij", weights, block)
        changes = {}
        for a, b in (
            ("compact", "pull"),
            ("compact", "range"),
            ("range", "attention"),
            ("image", "range"),
        ):
            i, j = PHYSICAL.index(a), PHYSICAL.index(b)
            result = {}
            for k, metric in [(1, "mae_3d"), (2, "within_5")]:

                def differences(stat, numerator=k, i=i, j=j):
                    delta = ratio(stat[:, j], numerator) - ratio(stat[:, i], numerator)
                    return delta[stat[:, j, 0] > 0]

                point = differences(total[None])
                boot = differences(samples)
                local = differences(block)
                holdout = differences(total[None] - block)
                if not len(point):
                    result[metric] = None
                    continue
                result[metric] = dict(
                    delta=round(float(point[0]), 8),
                    used=len(boot),
                    percentile_95=np.round(np.percentile(boot, [2.5, 97.5]), 8).tolist(),
                    leave_one_out=np.round([holdout.min(), holdout.max()], 8).tolist()
                    if len(holdout)
                    else None,
                    tile_count=len(local),
                    favorable_tiles=int((local < 0 if k == 1 else local > 0).sum()),
                )
            changes[b + " minus " + a] = result
        out[name] = changes
    return dict(seed=seed, draws=len(weights), contrasts=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("review", "transfer"), required=True)
    p.add_argument("--storage", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    source = OUT / (a.split + "-rays.json")
    path = OUT / (a.split + "-uncertainty.json")
    base = read(source)
    if a.check and not a.verify:
        table = read(path)["by_tile"]
    else:
        if not a.storage:
            p.error("raw counts require --storage")
        tasks = draw() if a.split == "transfer" else plans(a.split)
        table = summarize(order_path(a.storage, a.split), tasks, base)
    e = estimate(table, base)
    result = dict(
        source=digest(source),
        models=PHYSICAL,
        matched=base["matched"],
        sampling="Draw whole 1 km launch tiles with replacement and pool ray sums within each draw. The same draw is shared by both cameras and all models. Adjacent tiles and shared objects can still be correlated.",
        axes="front/down x models x [count, sum of Euclidean errors in m, count up to 5 m]",
        by_tile=table,
        estimates=e,
    )
    record(path, result, a.check)
    print(a.split, len(table), "tiles")
    for k, v in e["contrasts"]["both"].items():
        print(k, v["mae_3d"])


if __name__ == "__main__":
    main()
