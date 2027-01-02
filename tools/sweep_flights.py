"""Acquire an RGB mosaic via fixed, task-independent Zürich patrols.

One identical local route per 1 km tile, independent of mission endpoints.
The standard Lite sensor and planner control the flight. A passive stabilised
RGB recorder sees neither reference labels nor the simulator's depth image.
Its mosaics are independent of the later low-altitude tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from inspection_data import TILES
from PIL import Image
from score_zurich import score

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision import coverage, swath, sweep
from bevflight.vision.urban import Networks
from bevflight.zurich_flights import Route, fly
from bevflight.zurich_splits import FIELD

ROOT = Path(__file__).resolve().parents[1]
GRID = Grid(200, 200, 5, 2.5, 2.5)
SEED = 847173
MODELS = ROOT / "examples/zurich/compact"
BASE = ROOT / "reports/sweeps"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiles(panel):
    if panel == "train":
        return tuple(TILES)
    name = {"district": "district-tasks", "expansion": "expansion/tasks"}[panel]
    cases = read(ROOT / "reports" / (name + ".json"))["tasks"]
    # Only the tile IDs leave this selection. No task, label or endpoint.
    keys = {q["task"]["tile"] for q in cases.values() if q["group"] in ("road", "river")}
    if keys & set(TILES) or len(keys) != (15 if panel == "district" else 11):
        raise ValueError("review collection geography")
    return tuple(sorted(keys))


def patrol(key):
    pts = []
    for i, y in enumerate((82.5, 252.5, 417.5, 582.5, 747.5, 917.5)):
        ends = (82.5, 917.5)
        pts.extend((x, y, 180.0) for x in (ends[::-1] if i % 2 else ends))
    return Route(
        key,
        (0, 0, 1000, 1000),
        pts[0],
        pts[-1],
        (180.0, 180.0),
        speed=20.0,
        via=tuple(pts[1:-1]),
        timeout=840,
    )


def protocol(unguided=False, rolling=False):
    info = dict(
        seed=SEED,
        path=asdict(patrol("same-local-route")),
        views=["Lite", "nadir RGB"],
        resolution=sweep.SIDE,
        fov=sweep.FOV,
        pitch=sweep.PITCH,
        step_m=sweep.GAP,
        recorder_sha256=digest(Path(sweep.__file__)),
        sensor={k: digest(MODELS / k) for k in ("view.onnx", "columns.onnx")},
    )

    if not unguided:
        info["swath_sha256"] = digest(Path(swath.__file__))
    if rolling:
        info.update(
            rolling_sha256=digest(Path(coverage.__file__)),
            lead_m=coverage.LEAD,
            renew_m=coverage.RENEW,
        )
    return info


def acquire(source, key, folder, net, unguided=False, rolling=False, *, guard=None):
    target = folder / key
    target.mkdir(exist_ok=True, parents=True)
    record = coverage.Timeline(GRID) if rolling or guard else sweep.Recorder(GRID)
    start = perf_counter()
    extra = {}
    if guard:
        if rolling or unguided:
            raise ValueError("choose one kind of survey")
        route, design = guard.setup(key)
        run, extra = guard.execute(source, net, route, record)
    else:
        design = protocol(unguided, rolling)
        route = patrol(key)
    if unguided:
        run = fly(
            source,
            net,
            "sweep-" + key,
            route=route,
            seed=SEED,
            viewer=False,
            observer=record,
        )
    elif rolling:
        run = coverage.execute(source, net, route, SEED, record)
    elif not guard:
        run = swath.execute(source, net, route, SEED, record)
    if run.chart_digest or run.corridor_guide or run.scene.grid != GRID:
        raise ValueError("a mapping flight cannot read a prior")
    rgb, hits, top = record.mosaic.finish()
    stats = score(run, "patrol", route)
    if stats["safe"] != 1 or stats["seam_max_jump"] >= 1e-4:
        raise ValueError("inspect sweep safety on " + key)
    image = target / "mosaic.jpg"
    ranges = target / "returns.npz"
    # JPEG is the actual RGB input to all downstream methods.
    Image.fromarray(rgb).save(image, quality=95, subsampling=0)
    np.savez_compressed(ranges, hits=hits, top=top)
    info = dict(
        protocol=design,
        key=key,
        row=stats,
        visited=run.search.leg,
        images=len(record.rows),
        pixels_per_cell=record.mosaic.n**2,
        observed=int((hits > 0).sum()),
        repeated=int((hits > 1).sum()),
        readings=int(hits.sum()),
        mosaic_bytes=record.mosaic.nbytes,
        rgb_sha256=digest(image),
        range_sha256=digest(ranges),
        elapsed_s=round(perf_counter() - start, 4),
    )
    if rolling or guard:
        sight = target / "first.npz"
        np.savez_compressed(sight, first=record.first)
        info.update(
            first_sha256=digest(sight),
            renewals=getattr(run.search, "renewals", 0),
            aims=[
                (round(q["time"], 3), q["leg"], q["goal"], q["reason"])
                for q in run.search.events
                if q["reason"]
            ],
        )
    movie = dict(
        **info,
        **extra,
        cameras=record.rows,
        path=[
            [round(t.time, 3), *np.round(t.state.position, 4), round(t.state.yaw, 6)]
            for t in run.ticks
        ],
    )
    (target / "log.json").write_text(dumps(movie) + "\n")
    return info


def validate(row, key, unguided=False, rolling=False, *, guard=None):
    design = guard.setup(key)[1] if guard else protocol(unguided, rolling)
    s = row["row"]
    if (
        key != row["key"]
        or s["tile"] != key
        or s["safe"] != 1
        or s["collision_free"] != 1
        or s["seam_max_jump"] >= 1e-4
        or not 0 < row["repeated"] <= row["observed"] <= 40000
        or not 1 <= row["images"] <= s["observations"]
        or row["protocol"] != json.loads(dumps(design))
        or row["mosaic_bytes"] != sweep.Mosaic(GRID).nbytes
        or not np.isclose(s["cruise_target_mps"], guard.speed if guard else 20)
    ):
        raise ValueError("wrong flight settings " + key)


def verify(folder, key, unguided=False, rolling=False, *, guard=None):
    target = folder / key
    row = read(target / "log.json")
    path = np.asarray(row.pop("path"))
    photos = row.pop("cameras")
    validate(row, key, unguided, rolling, guard=guard)
    if guard:
        guard.audit(row, key, path)
    with np.load(target / "returns.npz", allow_pickle=False) as pack:
        hits, z = pack["hits"], pack["top"]
    if rolling or guard:
        sight = target / "first.npz"
        with np.load(sight, allow_pickle=False) as pack:
            first = pack["first"]
        if (
            digest(sight) != row["first_sha256"]
            or not np.array_equal(first > 0, hits > 0)
            or first.max() > row["images"]
            or row["renewals"] != sum(e[3] == "advance survey" for e in row["aims"])
        ):
            raise ValueError("unmatched rolling coverage")
        if row["row"]["status"] == "arrived":
            route = patrol(key)
            corners = (*route.via, route.end)
            checkpoints = [e for e in row["aims"] if e[3] == "checkpoint"]
            if len(checkpoints) != len(route.via) or row["visited"] != len(route.via):
                raise ValueError("patrol skipped a required corner")
            for t, leg, _, _ in checkpoints:
                i = int(np.searchsorted(path[:, 0], t))
                if np.linalg.norm(path[i, 1:4] - corners[leg - 1]) > 2.0:
                    raise ValueError("premature checkpoint")
    if (
        digest(target / "mosaic.jpg") != row["rgb_sha256"]
        or digest(target / "returns.npz") != row["range_sha256"]
        or len(photos) != row["images"]
        or abs(path[-1, 0] - row["row"]["time_s"]) > 1e-4
        or (np.diff(path[:, 0]) <= 0).any()
        or abs(
            np.linalg.norm(np.diff(path[:, 1:4], axis=0), axis=1).sum() - row["row"]["distance_m"]
        )
        > 0.5
        or hits.shape != GRID.shape
        or not np.array_equal(hits > 0, np.isfinite(z))
        or np.count_nonzero(hits) != row["observed"]
        or np.count_nonzero(hits > 1) != row["repeated"]
        or hits.sum() != row["readings"]
        or row["readings"] != sum(p["accepted"] for p in photos)
    ):
        raise ValueError("different survey or RGB source " + key)
    last = None
    for p in photos:
        i = int(np.searchsorted(path[:, 0], p["t"]))
        x = np.array(p["position"])
        if (
            abs(p["t"] - path[i, 0]) > 1e-5
            or not np.allclose(x, path[i, 1:4], atol=1e-4, rtol=0)
            or (last is not None and np.linalg.norm(x - last) < sweep.GAP - 1e-5)
            or len(p["sha256"]) != 64
            or p["cells"] < p["accepted"]
        ):
            raise ValueError("unmatched camera position " + key)
        last = x
    return row


def settings(p):
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--storage", type=Path, default=ROOT / "runs/sweeps")
    p.add_argument("--panel", choices=["district", "expansion", "train"], required=True)


def source(a, key):
    if a.panel == "expansion":
        return a.field if key in FIELD else a.outer
    return a.maps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--out", type=Path, default=BASE)
    p.add_argument("--only", nargs="+")
    p.add_argument(
        "--unguided-pilot", action="store_true", help="original patrol on the first train tile"
    )
    p.add_argument(
        "--rolling",
        action="store_true",
        help="advance a local look point without changing the required checkpoints",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    keys = tiles(a.panel)
    if a.only and (not set(a.only) <= set(keys) or a.check):
        p.error("use valid tiles and run checks on a complete panel")
    if a.unguided_pilot:
        if a.panel != "train" or a.only:
            p.error("the pilot uses the first training tile only")
        keys = ("2677-1250",)
        a.storage = a.storage / "pilot"
    if a.rolling:
        if a.unguided_pilot:
            p.error("choose a single patrol design")
        a.storage = a.storage / "rolling"
        a.out = a.out / "rolling"
    result = a.out / ("pilot.json" if a.unguided_pilot else a.panel + ".json")
    published = read(result) if a.check else None
    if published and list(published) != list(keys):
        raise ValueError("unexpected coverage")
    model = None if a.check else Networks(MODELS)
    rows = {}
    for k in a.only or keys:
        if a.check:
            r = published[k]
            validate(r, k, a.unguided_pilot, a.rolling)
            if a.verify and r != verify(a.storage, k, a.unguided_pilot, a.rolling):
                raise ValueError("different raw archive " + k)
        else:
            if not a.resume or not (a.storage / k / "log.json").is_file():
                acquire(source(a, k), k, a.storage, model, a.unguided_pilot, a.rolling)
            r = verify(a.storage, k, a.unguided_pilot, a.rolling)
        rows[k] = r
        print(
            k,
            r["row"]["status"],
            r["row"]["time_s"],
            r["images"],
            r["observed"],
            r["row"]["replans"],
            r["elapsed_s"],
            flush=True,
        )
    if not a.only and not a.check:
        a.out.mkdir(exist_ok=True, parents=True)
        result.write_text(dumps(rows) + "\n")


if __name__ == "__main__":
    main()
