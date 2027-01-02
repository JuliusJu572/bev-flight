"""Recover the reveal time of every surveyed cell for post-flight display.

Replay saved poses against the original RGB and range sensors after landing.
Require each combined camera checksum and equality of the complete stored
hit and measured height maps. A rounded heading may move a saturation
boundary by a fraction of a millimetre. In that case fall back to a
deterministic full flight with all the original sensor digests checked.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from rounded_pose import verify_frame
from sweep_flights import GRID, MODELS, SEED, patrol, read, settings, source, tiles, verify

from bevflight.model import FlightState
from bevflight.vision import coverage, swath, sweep
from bevflight.vision.camera import render
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.urban import Networks
from bevflight.zurich_flights import fly


def check_counts(record, folder, history):
    with np.load(folder / "returns.npz", allow_pickle=False) as sample:
        hits, top = sample["hits"], sample["top"]
    m = history.mosaic
    mask = m.hits > 0
    height = m.height[mask] / m.weight[mask]
    return (
        np.array_equal(hits.ravel(), m.hits)
        and np.array_equal(top.ravel()[mask], height.astype(top.dtype))
        and np.count_nonzero(history.first) == record["observed"]
    )


def replay(root, key, log):
    scene = replace(
        load_mesh_tile(root, key, render=True), initial=FlightState(tuple(log["path"][0][1:4]))
    )
    if not scene.footprint or scene.sensor_range < 200:
        raise ValueError("wrong sensor footprint")
    headings = {q[0]: q[-1] for q in log["path"]}
    history = coverage.Timeline(GRID)
    for i, frame in enumerate(log["cameras"], 1):
        t = frame["t"]
        state = FlightState(tuple(frame["position"]), (0, 0, 0), headings[t])
        cam = sweep.nadir(state)
        rgb = np.rint(render(scene, cam).rgb * 255).astype(np.uint8)
        sample = verify_frame(scene, state, frame, SEED + round(t * 1000), rgb)
        if sample is None:
            return None
        used = history.mosaic.add(cam, rgb, *sample)
        if frame["accepted"] != used:
            return None
        history.mark(i)
    return history


def reflight(root, key, log, rolling, pilot):
    net = Networks(MODELS)
    history = coverage.Timeline(GRID)
    route = patrol(key)
    if pilot:
        run = fly(
            root, net, "sweep-" + key, route=route, seed=SEED, viewer=False, observer=history
        )
    else:
        engine = coverage if rolling else swath
        run = engine.execute(root, net, route, SEED, history)
    if [p["sha256"] for p in history.rows] != [
        p["sha256"] for p in log["cameras"]
    ] or run.status != log["row"]["status"]:
        raise ValueError("flight failed to reproduce " + key)
    return history


def process(a, key):
    prefix = "pilot" if a.pilot else "rolling" if a.rolling else ""
    folder = a.storage / prefix
    out = a.histories / prefix
    out.mkdir(exist_ok=True, parents=True)
    path = out / (key + ".npz")
    row = verify(folder, key, a.pilot, a.rolling)
    mode = "cached"
    if a.rolling:
        with np.load(folder / key / "first.npz", allow_pickle=False) as data:
            np.savez_compressed(
                path, first=data["first"], source=row["range_sha256"], mode="recorder"
            )
        mode = "recorder"
    elif not (a.resume and path.exists()):
        log = read(folder / key / "log.json")
        root = source(a, key)
        history = replay(root, key, log)
        mode = "pose"
        if history is None or not check_counts(row, folder / key, history):
            mode = "full"
            print("re-flying with original sensor", key, flush=True)
            history = reflight(root, key, log, a.rolling, a.pilot)
        if not check_counts(row, folder / key, history):
            raise ValueError("incompatible stored history " + key)
        np.savez_compressed(path, first=history.first, source=row["range_sha256"], mode=mode)
    with np.load(path, allow_pickle=False) as result:
        first = result["first"]
        if (
            first.max() > row["images"]
            or str(result["source"]) != row["range_sha256"]
            or np.count_nonzero(first) != row["observed"]
        ):
            raise ValueError("stale history cache")
    print(a.panel, key, mode, row["images"], row["observed"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--histories", type=Path, default=Path("runs/first-sighting"))
    p.add_argument("--only", nargs="+")
    p.add_argument("--resume", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--rolling", action="store_true")
    g.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    keys = tiles(a.panel)
    if a.pilot:
        keys = ("2677-1250",)
    if a.only and not set(a.only) <= set(keys):
        p.error("wrong tile choice")
    for key in a.only or keys:
        process(a, key)


if __name__ == "__main__":
    main()
