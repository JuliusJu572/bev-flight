"""Publish the 10 Hz departure replay from two independently audited flights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from build_patrol import preview
from extended_audit import recompute
from extended_trial import ROOT, SURVEY, digest, fingerprint, parse_route, read
from transfer_alignment import record

from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import read_roofs

KEY = "roofs-07"
ASSETS = Path(__file__).resolve().parent / "braking"
PUBLIC = SURVEY / "control/departure.json"


def sample(a, name, task):
    base = a.storage / "tracks" / name / (KEY + ".npz")
    meta = read(base.with_suffix(".json"))
    if digest(base) != meta["trace_sha256"] or meta["task_sha"] != fingerprint(task):
        raise ValueError("wrong release or raw trace")
    audit = recompute(a.east, task, meta, base)
    with np.load(base, allow_pickle=False) as f:
        state = f["state"]
    if not np.allclose(state[:, 0], np.arange(len(state)) * 0.1, atol=1e-8, rtol=0):
        raise ValueError("clock")
    proof = None if name == "passage" else read(base.with_suffix(".screen.json"))
    return meta, audit, state, proof


def publish(a):
    task = read(SURVEY / "tasks.json")["tasks"][KEY]
    route, _ = parse_route(task["task"])
    if not route.roofs or route.boxes:
        raise ValueError("expected a roof exclusion")
    grid = load_mesh_tile(a.east, route.tile, crop=route.crop, render=False)
    fence = read_roofs(a.east, route.tile, route.crop) | (grid.semantic == Land.BUILDING)
    before, first, old, _ = sample(a, "passage", task)
    after, second, new, proof = sample(a, "brake-passage", task)
    if not (
        first["geofence_touches"]
        and not second["geofence_touches"]
        and min(first["min_gap"], second["min_gap"]) > 0
        and after["pass_mission"]
        and before["status"] == "zone_violation"
        and np.array_equal(old[0, :13], new[0, :13])
    ):
        raise ValueError("departure mismatch")
    if (
        old.shape[0] != 17
        or not np.all(old[:, 16:19] == 0)
        or abs(proof["physical_radius_m"] - 1) > 1e-8
    ):
        raise ValueError("unexpected control inputs")
    radius = proof["physical_radius_m"]
    x, y = grid.grid.index(*old[0, 1:3])
    cx, cy = grid.grid.centre(x, y)
    edge = cy - 0.5 * grid.grid.cell
    if not fence[y - 1, x] or fence[y, x]:
        raise ValueError("the local southern edge is not restricted")

    def clip(raw):
        rows = []
        for s in raw[:31]:
            if (
                abs(s[1] - cx) + radius >= grid.grid.cell / 2
                or abs(s[2] - cy) + radius >= grid.grid.cell * 1.5
            ):
                raise ValueError("footprint leaves the displayed column")
            rows.append(
                [
                    round(float(v), 8)
                    for v in (
                        s[0],
                        s[1] - cx,
                        s[2] - edge,
                        s[7],
                        s[2] - edge - radius,
                        np.linalg.norm(s[4:6]),
                        *s[4:6],
                        *s[10:12],
                        *s[16:18],
                    )
                ]
            )
        return rows

    def logs(meta, audit, state):
        rows = clip(state)
        distance = [r[4] for r in rows]
        return dict(
            trace=meta["trace_sha256"],
            status=meta["status"],
            duration=meta["time_s"],
            replans=meta["replans"],
            contact=not meta["collision_free"],
            zone_ticks=audit["geofence_touches"],
            closest_sample=int(np.argmin(distance)),
            samples=rows,
        )

    patrol = a.storage / "guarded/20" / route.tile / "mosaic.jpg"
    if digest(patrol) != read(SURVEY / "east-patrol.json")[route.tile]["rgb_sha256"]:
        raise ValueError("different source photograph")
    report = dict(
        key=KEY,
        tile=route.tile,
        crop=list(route.crop),
        origin=[cx, edge],
        radius=radius,
        rate=10,
        supplied_task=task["task"],
        source_rgb=digest(patrol),
        scope="First three seconds of a departure. Signed distance to the local roof-exclusion edge with the full horizontal footprint. Flight ends at the first violation. Original and supplemental runs share a single initial condition.",
        fields=[
            "time_s",
            "east_from_origin_m",
            "north_from_edge_m",
            "yaw_rad",
            "edge_distance_m",
            "speed_mps",
            "vx",
            "vy",
            "ax",
            "ay",
            "command_vx",
            "command_vy",
        ],
        original=logs(before, first, old),
        braked=logs(after, second, new),
        screen=proof,
        flown_xy=np.round(new[:, 1:3], 3).tolist(),
    )
    record(PUBLIC, report, a.check)
    web = dict(report, rgb=preview(patrol))
    markup = (
        (ASSETS / "index.html")
        .read_text()
        .replace("/*STYLE*/", (ASSETS / "view.css").read_text())
        .replace("/*SCRIPT*/", (ASSETS / "view.js").read_text())
    )
    payload = dumps(web, compact=True).replace("</", "<\\/")
    markup = markup.replace("/*PAYLOAD*/", payload)
    destinations = [ROOT / "docs/braking.html"]
    if a.standalone:
        destinations.append(a.standalone / "Zurich-Braking.html")
    for path in destinations:
        if a.check:
            if markup != path.read_text():
                raise ValueError("changed replay")
        else:
            path.write_text(markup)
    for label in ("original", "braked"):
        r = report[label]
        print(label, r["samples"][r["closest_sample"]][:5], r["status"], r["zone_ticks"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--east", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--standalone", type=Path)
    publish(p.parse_args())
