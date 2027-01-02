"""Post-flight audit of the commanded patrol stops in the five metre map.

Only the evaluator opens the underlying bounds. The measurement passed to the
next mission contains class scores and a coverage mask, never this report.
"""

from __future__ import annotations

import argparse

import numpy as np
from sweep_flights import BASE, digest, patrol, read, settings, source, tiles

from bevflight.report import dumps


def assess(root, key):
    route = patrol(key)
    path = root / key
    with np.load(path / "surface.npz", allow_pickle=False) as f:
        ground = f["ground_dm"].astype(float) / 10
    with np.load(path / "collision.npz", allow_pickle=False) as f:
        limit = f["upper_dm"].astype(float) / 10
    if ground.shape != (200, 200) or limit.shape != ground.shape:
        raise ValueError("incorrect scale")
    corners = []
    for index, (x, y, z) in enumerate((route.start, *route.via, route.end)):
        i, j = int(x // 5), int(y // 5)
        # Every point is the exact centre of a five metre cell. The 2 m
        # horizontal acceptance radius fits inside that cell.
        if abs(x % 5 - 2.5) > 1e-6 or abs(y % 5 - 2.5) > 1e-6:
            raise ValueError("checkpoint must be centred")
        corners.append(
            dict(
                index=index,
                x=x,
                y=y,
                z=z,
                ground=ground[j, i],
                upper=limit[j, i],
                blocked=bool(limit[j, i] >= z),
            )
        )
    return dict(
        corners=corners,
        blocked=[v["index"] for v in corners if v["blocked"]],
        above_plane_cells=int((limit >= route.start[2]).sum()),
        ground_sha256=digest(path / "surface.npz"),
        bounds_sha256=digest(path / "collision.npz"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    target = BASE / (a.panel + "-stops.json")
    flights = read(BASE / (a.panel + ".json"))
    results = {k: assess(source(a, k), k) for k in tiles(a.panel)}
    for key, row in results.items():
        if row["blocked"]:
            print(key, [row["corners"][i] for i in row["blocked"]])
            if flights[key]["row"]["status"] == "arrived":
                raise ValueError("inspect a stop on or below a terrain bound")
    if a.check:
        if read(target) != results:
            raise ValueError("the stored bounds differ from the loaded simulation")
    else:
        target.write_text(dumps(results) + "\n")
    print(
        a.panel, len(results), "tiles", sum(len(r["corners"]) for r in results.values()), "stops"
    )


if __name__ == "__main__":
    main()
