"""Collect task-independent map evidence on the held-out geography.

The three rectangles are flown at the same speed and strip spacing. Only a
rounded DTM peak changes the patrol altitude. A separate passive down camera
can see the valley floor without changing the navigation camera, the active
range returns, or the 200/100/100 m horizontal observation footprint.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from math import isclose
from pathlib import Path

import numpy as np
from extended_audit import swept
from guard_study import Guard, review
from sweep_flights import GRID, MODELS, acquire, digest, read
from transfer_area import KEYS, REGIONS, REPORT, ROOT
from transfer_reference import HEIGHT

from bevflight.airframe import vehicle_limits
from bevflight.report import dumps
from bevflight.vision import sweep
from bevflight.vision.city_renderer import MeshCamera, load_mesh_tile
from bevflight.vision.urban import Networks

PASSIVE_FAR = 465.0
OUT = REPORT / "surveys.json"


@dataclass(frozen=True)
class Survey(Guard):
    heights: dict

    def setup(self, key):
        route, recipe = super().setup(key)
        h = float(self.heights[key])
        if not (180 <= h < PASSIVE_FAR and h % 5 == 0 and self.speed == 20):
            raise ValueError("invalid transfer survey height or speed")
        route = replace(
            route,
            start=(*route.start[:2], h),
            end=(*route.end[:2], h),
            via=tuple((*v[:2], h) for v in route.via),
            band=(h, h),
        )
        recipe.update(
            path=asdict(replace(route, tile="same-local-route")),
            dtm_sha256=digest(HEIGHT),
            camera_far_m=PASSIVE_FAR,
        )
        return route, recipe

    def execute(self, root, net, route, record):
        # This RGB-only camera never feeds back into this flight. Extend
        # its rendering clip plane to avoid recording sky in deep valleys.
        recorder_scene = None

        def capture(scene, state, time, sensor):
            nonlocal recorder_scene
            if recorder_scene is None:
                cam = MeshCamera(root, route.tile, PASSIVE_FAR)
                recorder_scene = replace(scene, renderer=cam)
            record(recorder_scene, state, time, sensor)

        return super().execute(root, net, route, capture)


def audit(root, folder, k, guard):
    """Audit raw photos and checkpoints against the variable-height route."""
    path = folder / k
    row = read(path / "log.json")
    photos = row.pop("cameras")
    ticks = np.asarray(row.pop("path"))
    guard.audit(row, k, ticks)
    review(row, k, guard)
    task = guard.setup(k)[0]
    status = row["row"]
    if (
        len(ticks) == 0
        or not np.isfinite(ticks).all()
        or abs(ticks[:, 3] - task.start[2]).max() > 0.001
        or not isclose(ticks[-1, 0], status["time_s"], abs_tol=1e-4)
        or not isclose(
            np.linalg.norm(np.diff(ticks[:, 1:4], axis=0), axis=1).sum(),
            status["distance_m"],
            abs_tol=0.5,
        )
        or row["images"] != len(photos)
        or row["renewals"] != sum(x[3] == "advance survey" for x in row["aims"])
        or row["rgb_sha256"] != digest(path / "mosaic.jpg")
        or row["range_sha256"] != digest(path / "returns.npz")
        or row["first_sha256"] != digest(path / "first.npz")
    ):
        raise ValueError("wrong input or trajectory " + k)
    corners = (*task.via, task.end)
    visited = [e for e in row["aims"] if e[3] == "checkpoint"]
    for number, (t, leg, _, _) in enumerate(visited, 1):
        i = np.searchsorted(ticks[:, 0], t)
        if leg != number or np.linalg.norm(ticks[i, 1:4] - corners[leg - 1]) > 2:
            raise ValueError("changed strip before reaching via")
    with np.load(path / "returns.npz", allow_pickle=False) as f:
        n, z = f["hits"], f["top"]
    with np.load(path / "first.npz", allow_pickle=False) as f:
        first = f["first"]
    if (
        n.shape != GRID.shape
        or not np.array_equal(n > 0, np.isfinite(z))
        or not np.array_equal(n > 0, first > 0)
        or first.max() > len(photos)
        or np.count_nonzero(n) != row["observed"]
        or np.count_nonzero(n > 1) != row["repeated"]
        or n.sum() != row["readings"]
        or n.sum() != sum(p["accepted"] for p in photos)
    ):
        raise ValueError("inconsistent coverage " + k)
    last = None
    for photo in photos:
        t = photo["t"]
        p = np.asarray(photo["position"])
        i = np.searchsorted(ticks[:, 0], t)
        if (
            abs(ticks[i, 0] - t) > 1e-5
            or not np.allclose(p, ticks[i, 1:4], rtol=0, atol=1e-4)
            or (last is not None and np.linalg.norm(p - last) < sweep.GAP - 1e-5)
            or photo["accepted"] > photo["cells"]
            or len(photo["sha256"]) != 64
        ):
            raise ValueError("unmatched exposure " + k)
        last = p
    scene = load_mesh_tile(root, k, render=False)
    gap, ban, checks = swept(
        GRID,
        scene.top,
        np.zeros(GRID.shape, bool),
        ticks[:, 1:4],
        vehicle_limits(task.band, task.speed).radius,
    )
    if gap.min() <= 0 or ban.any() or not status["collision_free"]:
        raise ValueError("independent geometry check failed " + k)
    row.update(
        swept_tests=checks,
        reviewed_gap_m=round(float(gap.min()), 4),
        original=digest(path / "log.json"),
    )
    return row


def produce(a):
    from transfer_lock import frozen

    frozen()
    g = Survey(20, read(HEIGHT)["altitude_m"])
    folder = a.storage / "survey"
    net = None if a.check else Networks(MODELS)
    old = read(OUT) if a.check else {}
    rows = {}
    for k in KEYS:
        path = folder / k / "log.json"
        if not a.check and (not a.resume or not path.exists()):
            acquire(a.maps, k, folder, net, guard=g)
        r = audit(a.maps, folder, k, g) if not a.check or a.verify else old[k]
        review(r, k, g)
        rows[k] = r
        print(k, g.heights[k], r["row"]["status"], r["observed"], len(r["fallbacks"]), flush=True)
    if a.check:
        if old != rows:
            raise ValueError("changed survey ledger")
    else:
        OUT.write_text(dumps(rows) + "\n")
    for region, tiles in {"all": KEYS, **REGIONS}.items():
        print(
            region,
            sum(rows[k]["row"]["status"] == "arrived" for k in tiles),
            sum(rows[k]["observed"] for k in tiles),
            len(tiles) * 40000,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/transfer24")
    p.add_argument("--storage", type=Path, default=ROOT / "runs/transfer")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    produce(p.parse_args())
