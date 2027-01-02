"""Paired flights on the 16 additional tiles, independent of the 120-route set.

Design uses only static task geometry. Lock both configurations and the task
inventory before any trial. Route selection never calls a planner or network.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from math import dist
from pathlib import Path
from types import SimpleNamespace

from district_study import digest, flight, passed, summarize
from district_tasks import centres, choose
from field_trial import ROOT, load
from field_trial import digest as file_hash
from outer_panel import OUTER

from bevflight.report import dumps
from bevflight.zurich_splits import FIELD

BASE = ROOT / "reports"
DATA = ROOT / "examples/zurich"
DEST = BASE / "expansion"
TRIALS = DEST / "tasks.json"
LOCK = DEST / "protocol.json"
TYPES = ("low", "canopy", "double", "roofs", "relief", "checkpoints", "road", "river")
TILES = tuple(z for pair in zip(FIELD, OUTER, strict=True) for z in pair)
# Include shorter water features as well as lake shorelines and long tributaries.
WATER = ("2681-1244", "2682-1244", "2683-1250", "2684-1245", "2685-1244")
SEED = 719203
ARMS = ("lite", "fp8fit")


def protected_points():
    out = []
    for row in load(BASE / "district-tasks.json")["tasks"].values():
        task = row["task"]
        out.extend(centres(task["tile"], (task["start"], task["goal"])))
    for name in ("field", "north", "south", "west"):
        for task in load(BASE / f"commands-{name}.json").values():
            out.extend(centres(task["tile"], (task["start"],)))
    return out


def check_layout(tasks):
    if set(tasks) != {f"{k}-{i + 1:02d}" for k in TYPES for i in range(12)}:
        raise ValueError("incomplete inventory")
    earlier = protected_points()
    points = []
    tiles = Counter()
    speeds = Counter()
    for name, s in tasks.items():
        task = s["task"]
        tile = task["tile"]
        if (
            name.split("-")[0] != s["group"]
            or tile not in TILES
            or s["group"] in ("river", "road")
            and not 0.5 <= s["chord_corridor"] < 0.8
        ):
            raise ValueError("unmatched task " + name)
        points.extend(centres(tile, (task["start"], task["goal"])))
        tiles[tile] += 1
        speeds[str(int(task["cruise_mps"]))] += 1
    gap = min(dist(x, y) for x, y in combinations(points, 2))
    orig = min(dist(x, y) for x in points for y in earlier)
    if min(gap, orig) < 25 or set(tiles) != set(TILES):
        raise ValueError("near duplicates or missing tile")
    return dict(
        tiles=dict(tiles),
        endpoints=len(points),
        min_separation_m=round(gap, 3),
        min_to_earlier_m=round(orig, 3),
        speeds=dict(speeds),
        perturb=sum(int(v["perturb"]) for v in tasks.values()),
    )


def design(a):
    used = protected_points()
    tasks = {}
    for j, kind in enumerate(TYPES):
        for i in range(12):
            candidates = WATER if kind == "river" else TILES
            for n in range(36):
                # Rotate deterministically after a geometrically infeasible draw.
                if kind == "river":
                    allocation = Counter(
                        q["task"]["tile"] for q in tasks.values() if q["group"] == kind
                    )
                    candidates = tuple(sorted(candidates, key=lambda x: allocation[x]))
                    tile = candidates[n % len(candidates)]
                else:
                    tile = candidates[(i + j * 3 + n) % len(candidates)]
                root = a.outer if tile in OUTER else a.field
                points = used.copy()
                try:
                    span = (
                        (180, 360) if kind == "river" and (tile == "2683-1250" or n >= 5) else None
                    )
                    spec = choose(
                        root,
                        kind,
                        i,
                        points,
                        seed_base=SEED + 10000 * n,
                        district=tile,
                        max_share=0.8,
                        lengths=span,
                    )
                except ValueError as err:
                    if "no feasible" not in str(err):
                        raise
                    continue
                if kind in ("road", "river") and spec["chord_corridor"] >= 0.8:
                    continue
                used = points
                spec["draw_group"] = n + 1
                key = f"{kind}-{i + 1:02d}"
                tasks[key] = spec
                print(key, tile, spec["chord_m"], spec["chord_corridor"], flush=True)
                break
            else:
                raise ValueError("cannot design " + kind + " " + str(i))
    return dict(seed=SEED, **check_layout(tasks), tasks=tasks)


def arm_config(name):
    return dict(
        profile=name,
        device="onnx",
        link_price=5.0,
        link_turn=0.0,
        lattice=False,
        previous_approach=False,
        corridor_guide=False,
        inspector=None,
        chart="aerial RGB on follow tasks only",
        shared_projection=name == "fp8fit",
        fast_texture=name == "fp8fit",
    )


def freeze():
    from field_trial import protocol

    from bevflight.model import Land
    from bevflight.vision.chart import Chart

    files = [
        ROOT / k for k in protocol()["sha256"] if k.startswith(("src/", "tools/", "accelerators/"))
    ]
    files.extend(
        [
            ROOT / "tools" / (s + ".py")
            for s in ("expansion_study", "district_tasks", "district_study", "outer_panel")
        ]
    )
    files.extend(
        ROOT / "src/bevflight/vision" / (s + ".py")
        for s in ("deployment", "fusion", "compact_scan", "chart", "inspection", "scan")
    )
    files.extend([DATA / "compact" / f for f in ("view.onnx", "columns.onnx")])
    files.extend((DATA / "deploy/portable-fp8fit-r1").glob("*.onnx"))
    files.extend(
        [
            DATA / "deploy/portable-fp8fit-r1/manifest.json",
            DATA / "fusion/fp8fit.onnx",
            DATA / "fusion/manifest.json",
            TRIALS,
        ]
    )
    files.extend([ROOT / "accelerators/rays" / n for n in ("texture.c", "rays.c", "bounds.h")])
    for source, keys in (("field", FIELD), ("outer", OUTER)):
        path = DATA / source
        chart = Chart(path)
        if chart.meta["model_sha256"] != file_hash(DATA / "charts/decoder.safetensors"):
            raise ValueError("aerial model changed")
        for k in keys:
            chart.probability(k, (0, 0, 1000, 1000), Land.ROAD)
        files.extend([path / "tiles.json", BASE / (source + "-tiles.json")])
    return dict(
        arms=[arm_config(s) for s in ARMS],
        min_per_group_exclusive=0.90,
        min_follow_share=0.80,
        max_unsafe=0,
        sha256={f.relative_to(ROOT).as_posix(): file_hash(f) for f in sorted(set(files))},
    )


def check_maps(a):
    folders = {}
    for source in ("field", "outer"):
        part = load(BASE / (source + "-tiles.json"))
        root = getattr(a, source)
        for name, expected in part["sha256"].items():
            if file_hash(root / name) != expected:
                raise ValueError("map digest mismatch: " + name)
        for tile in part["split"][source]:
            folders[tile] = (root, DATA / source)
    if set(folders) != set(TILES):
        raise ValueError("wrong geographic panel")
    return folders


def inspect(name, raw):
    doc = load(TRIALS)
    spec = doc["tasks"]
    if {k: v for k, v in doc.items() if k not in ("tasks", "seed")} != check_layout(spec):
        raise ValueError("invalid extent")
    stamp = digest([file_hash(LOCK), name])
    results = raw["cases"]
    if raw["arm"] != arm_config(name) or raw["protocol"] != file_hash(LOCK):
        raise ValueError("check flight policy")
    if any(r["settings_sha"] != stamp for r in results.values()):
        raise ValueError("mixed evaluations")
    summary = summarize(spec, results)
    if summary != raw["summary"]:
        raise ValueError("scores do not match summary")
    return summary


def make_net(arm):
    if arm == "lite":
        from bevflight.vision.urban import Networks

        return Networks(DATA / "compact")
    from bevflight.vision.deployment import Pack
    from bevflight.vision.fusion import Fusion

    return Fusion(
        Pack(DATA / "deploy/portable-fp8fit-r1", "portable", reuse_scan=True),
        DATA / "fusion/fp8fit.onnx",
        fast_texture=True,
    )


def run(a, arm, storage):
    net = make_net(arm)
    doc = load(TRIALS)
    panel = doc["tasks"]
    config = arm_config(arm)
    settings = SimpleNamespace(**config)
    records = {}
    folder = a.cache / arm
    folder.mkdir(parents=True, exist_ok=True)
    stamp = digest([file_hash(LOCK), arm])
    for i, (key, spec) in enumerate(panel.items(), 1):
        root, chart = storage[spec["task"]["tile"]]
        settings.chart = chart if spec["group"] in ("road", "river") else None
        f = folder / (key + ".json")
        if a.resume and f.is_file() and f.with_suffix(".json.gz").is_file():
            row = load(f)
            if row["task_sha"] != digest(spec) or row["settings_sha"] != stamp:
                raise ValueError("stale case " + key)
        else:
            row = flight(root, net, key, spec, folder, stamp, settings)
        records[key] = row
        print(
            f"{i}/{len(panel)}",
            arm,
            key,
            row["status"],
            "PASS" if passed(row) else "FAIL",
            row["within_20m_road"] if row["group"] == "road" else row["within_20m_water"],
            "safe",
            row["safe"],
            "calls",
            row["replans"],
            round(row["wall_s"], 1),
            flush=True,
        )
    out = dict(
        arm=config, protocol=file_hash(LOCK), cases=records, summary=summarize(panel, records)
    )
    inspect(arm, out)
    target = a.out / (arm + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps(out) + "\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/expansion")
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--resume", action="store_true")
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--design", action="store_true")
    flags.add_argument("--freeze", action="store_true")
    flags.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.design or a.freeze:
        if LOCK.exists() or any((DEST / (k + ".json")).is_file() for k in ARMS):
            p.error("the release protocol is already frozen")
        DEST.mkdir(parents=True, exist_ok=True)
        if a.design:
            check_maps(a)
            TRIALS.write_text(dumps(design(a)) + "\n")
            return
        check_layout(load(TRIALS)["tasks"])
        LOCK.write_text(dumps(freeze()) + "\n")
        print("protocol", file_hash(LOCK))
        return
    if freeze() != load(LOCK):
        raise ValueError("frozen task, model or code changed")
    storage = {} if a.check else check_maps(a)
    for name in a.arms:
        data = load(a.out / (name + ".json")) if a.check else run(a, name, storage)
        print(name, inspect(name, data), flush=True)


if __name__ == "__main__":
    main()
