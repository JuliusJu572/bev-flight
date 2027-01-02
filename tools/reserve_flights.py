"""Post-selection closed-loop check on the eight reserve tiles.

Generate missions independently of aircraft policy, freeze their geometry
before flying and keep the first outcome of each mission. This is a new
check, separate from the development benchmark and from perception scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from math import ceil, dist, isfinite
from pathlib import Path

import numpy as np
from score_zurich import score
from zurich_cases import STARTS

from bevflight.geometry import crossed_cells
from bevflight.mission import Mission
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import Route, fly
from bevflight.zurich_splits import RESERVE

BASE = Path(__file__).resolve().parents[1]
SEED = 61933
FAMILIES = ("fixed", "relief", "closures")
SPAN = (360, 480, 510)
HEIGHT = (20, 30, 38)
CROP = (0, 0, 1000, 1000)


def endpoints(rng, metres):
    """Draw a horizontal chord without reference to a pilot or controller."""
    for _ in range(500):
        x, y = rng.integers(25, 175, size=2).tolist()
        phi = rng.uniform(-np.pi, np.pi)
        dx, dy = np.rint(np.array([np.cos(phi), np.sin(phi)]) * metres / 5).astype(int).tolist()
        if min(x + dx, y + dy) >= 25 and max(x + dx, y + dy) < 175:
            return ((x, y), (x + dx, y + dy))
    raise ValueError("no chord inside tile")


def make_route(tile, scene, t, k, used):
    """Use geometry to check task feasibility only. Never retain a reference path."""
    import cv2

    seed = SEED + 3 * t + k
    rng = np.random.default_rng(seed)
    g = scene.grid
    which = FAMILIES[k]
    first = None
    for attempt in range(128):
        pair = endpoints(rng, SPAN[k])
        if any(pos in used for pos in pair):
            continue
        homes = [g.centre(*p) for p in pair]
        # AGL at each endpoint provides the nominal altitude. Do not start
        # inside the surface of a roof or a tall group of trees.
        z = 5 * ceil(
            max(
                max(
                    float(scene.ground[y, x]) + HEIGHT[k],
                    float(scene.top[y - 1 : y + 2, x - 1 : x + 2].max()) + 2,
                )
                for x, y in pair
            )
            / 5
        )
        if z + (55 if k == 1 else 0) > 180:
            continue
        bounds = ((z, z), (z - 5, z + 55), (z - 10, z + 20))[k]
        boxes = ()
        if which == "closures":
            (x0, y0), (x1, y1) = homes
            rect = []
            for f in (1 / 3, 2 / 3):
                cx, cy = round((x0 + (x1 - x0) * f) / 5) * 5, round((y0 + (y1 - y0) * f) / 5) * 5
                rect.append((cx - 40, cy - 50, cx + 40, cy + 50))
            boxes = tuple(rect)
        blocked = Mission(no_fly_boxes=boxes).geofences(g)
        # Existence of a path using only cell-centre cardinal steps at
        # the top allowed level is sufficient. It is not passed to fly().
        free = (~blocked) & (scene.top + scene.limits.radius < bounds[1])
        _, ids = cv2.connectedComponents(free.astype("uint8"), connectivity=4)
        (xa, ya), (xb, yb) = pair
        if not ids[ya, xa] or ids[ya, xa] != ids[yb, xb]:
            continue
        levels = [z, z + 55] if which == "relief" else [z, z]
        if t % 2:
            levels.reverse()
        a, b = ((*xy, level) for xy, level in zip(homes, levels, strict=True))
        route = Route(tile, CROP, a, b, bounds, boxes=boxes, speed=5.5 if k == 0 else 7.0)
        obstructed = sum(
            int(not free[y, x]) for x, y, *_ in crossed_cells(g, a, b, scene.limits.radius)
        )
        result = (pair, route, attempt + 1, obstructed)
        if first is None:
            first = result
        if k != 0 or obstructed >= 3:
            return result
    if first is None:
        raise ValueError(f"no connected endpoint pair in {tile} for {which}")
    # Over the lake the direct chord can be clear throughout the tile.
    return first


def plan(root):
    tasks = {}
    for t, tile in enumerate(RESERVE):
        used = set()
        scene = load_mesh_tile(root, tile, render=False)
        for k, group in enumerate(FAMILIES):
            pair, route, chosen, obstructed = make_route(tile, scene, t, k, used)
            used.update(pair)
            kind = tuple(STARTS)[(t + k) % 3]
            launch, noise = STARTS[kind]
            key = f"{tile}-{group}-{kind}"
            tasks[key] = dict(
                group=group,
                seed=SEED + 500 + t * 3 + k,
                launch=launch,
                perturb=noise,
                chosen_draw=chosen,
                blocked_chord_cells_at_upper_level=obstructed,
                route=asdict(route),
            )
    return dict(
        seed=SEED,
        profile="large",
        tiles=RESERVE,
        purpose="Separate post-selection simulation only. No tuning on these outcomes.",
        tasks=tasks,
    )


def body(doc):
    return json.dumps(doc, indent=2, allow_nan=False) + "\n"


def restore(spec):
    fields = dict(spec["route"])
    for name in ("start", "end", "band", "crop", "rules", "via"):
        fields[name] = tuple(fields[name])
    fields["boxes"] = tuple(tuple(box) for box in fields["boxes"])
    return Route(**fields)


def measure(a, doc):
    if a.profile != doc["profile"] or a.refine:
        raise ValueError("use the registered deployment profile")
    model = load_profile(a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    writer = None
    with a.out.open("w", newline="", encoding="utf8") as f:
        for i, (key, spec) in enumerate(doc["tasks"].items(), 1):
            r = restore(spec)
            hit = [0]

            def inspect(scene, state, _time, _sensor, *, r=r, hit=hit):
                if r.tile == "2683-1244":
                    from bevflight.world import visibility

                    hit[0] += int(visibility(scene, state)[60:62, 0].sum())

            run = fly(
                a.map_root,
                model,
                key,
                route=r,
                viewer=False,
                seed=spec["seed"],
                launch=spec["launch"],
                perturb=spec["perturb"],
                observer=inspect,
            )
            record = score(run, spec["group"], r)
            record.update(
                profile=a.profile,
                device=model.device,
                seed=spec["seed"],
                spike_observations=hit[0],
            )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(record), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            print(
                f"{i:2d}/24", key, run.status, record["time_s"], record["distance_m"], flush=True
            )


def audit(doc, rows):
    tasks = doc["tasks"]
    if (
        doc["profile"] != "large"
        or doc["seed"] != SEED
        or tuple(doc["tiles"]) != RESERVE
        or len(tasks) != 24
        or [r["case"] for r in rows] != list(tasks)
    ):
        raise ValueError("all 24 frozen cases must be present once in order")
    groups = {name: dict(passed=0, total=0) for name in FAMILIES}
    positions = set()
    failed = []
    unsafe = []
    for row in rows:
        key = row["case"]
        spec = tasks[key]
        route = restore(spec)
        group = row["group"]
        r = {
            k: float(v)
            for k, v in row.items()
            if k not in {"tile", "case", "group", "device", "detail", "status", "profile"}
            and v != ""
        }
        if (
            not all(isfinite(v) for v in r.values())
            or spec["group"] != group
            or route.tile != row["tile"]
            or row["profile"] != "large"
            or spec["seed"] != r["seed"]
            or r["band_m"] != 5
            or r["hard_offset_m"] != 0
            or r["band_weight"] != 0.85
            or r["cruise_target_mps"] != route.speed
            or tuple(route.crop) != CROP
            or route.timeout != 210
            or abs(dist(route.start[:2], route.end[:2]) - SPAN[FAMILIES.index(group)]) >= 4
            or (group == "closures" and (r["fence_cells_on_chord"] <= 0 or len(route.boxes) != 2))
            or (group == "fixed" and route.band[0] != route.band[1])
            or (group == "relief" and abs(route.start[-1] - route.end[-1]) != 55)
        ):
            raise ValueError(f"task parameters differ for {key}")
        for pos in (route.start, route.end):
            positions.add((route.tile, *pos[:2]))
        safe = (
            r["safe"] == r["collision_free"] == 1
            and r["seam_max_jump"] < 1e-4
            and r["min_z_m"] >= route.band[0] - 0.100001
            and r["peak_z_m"] <= route.band[1] + 0.100001
            and r["peak_accel_mps2"] <= 3.000001
            and r["peak_jerk_mps3"] <= 4.000001
            and r["horizontal_peak_mps"] <= 9.000001
            and r["climb_peak_mps"] <= 3.500001
            and r["descent_peak_mps"] <= 2.500001
            and row["status"] not in ("outside", "collision", "zone_violation")
        )
        if not safe:
            unsafe.append(key)
        success = (
            safe
            and row["status"] == "arrived"
            and r["pass_mission"] == 1
            and r["time_s"] <= 210.000001
            and r["goal_error_m"] <= 1.750001
            and r["final_speed_mps"] <= 0.650001
        )
        groups[group]["total"] += 1
        groups[group]["passed"] += int(success)
        if not success:
            failed.append(key)
    if (
        len(positions) != 48
        or any(g["total"] != 8 for g in groups.values())
        or any(
            {r["group"] for r in rows if r["tile"] == tile} != set(FAMILIES) for tile in RESERVE
        )
    ):
        raise ValueError("each tile needs all three tasks and distinct endpoints")
    return dict(
        manifest_sha256=hashlib.sha256(body(doc).encode()).hexdigest(),
        device=sorted({r["device"] for r in rows}),
        passed=len(rows) - len(failed),
        total=len(rows),
        groups=groups,
        failed=failed,
        unsafe=unsafe,
        contacts=[r["case"] for r in rows if r["collision_free"] != "1"],
        entered_band=sum(float(r["time_in_band_s"]) > 0 for r in rows),
        spike_observations=sum(int(r["spike_observations"]) for r in rows),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="large")
    p.add_argument("--map-root", type=Path, default=Path("runs/urban"))
    p.add_argument("--manifest", type=Path, default=BASE / "reports/transfer-tasks.json")
    p.add_argument("--out", type=Path, default=Path("runs/transfer-flights.csv"))
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--plan", type=Path, help="write the tasks without loading the policy")
    opt.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.plan:
        a.plan.parent.mkdir(exist_ok=True, parents=True)
        a.plan.write_text(body(plan(a.map_root)), encoding="utf8")
        return
    doc = json.loads(a.manifest.read_text(encoding="utf8"))
    if not a.check:
        if body(plan(a.map_root)) != body(doc):
            raise ValueError("different geographic task set")
        measure(a, doc)
    with a.out.open(encoding="utf8", newline="") as f:
        result = audit(doc, list(csv.DictReader(f)))
    a.out.with_suffix(".json").write_text(body(result), encoding="utf8")
    print(body(result))


if __name__ == "__main__":
    main()
