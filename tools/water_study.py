"""Does one changed noun lead to the right decision in an identical scene?

Each method flies every request and the matched absent-type command. Score
the trigger against a federal reference only after landing. A successful
pair must both finish the correct manoeuvre and withhold the incorrect one.
This is an exploratory study on a reused geography. Protocol hashes detect
drift. They are not evidence of an independently timestamped registration.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from hydrography import BASE, OUT, PANELS, ROOT, digest, grids, locations, read
from score_zurich import score
from topology_study import EAST_LOCK
from water_pairs import DESIGN, paths, validate

from bevflight.active_survey import fly_active
from bevflight.report import dumps
from bevflight.survey_cli import assess
from bevflight.vision.urban import Networks
from bevflight.water import TYPES, WaterOrder
from bevflight.water_cli import METHODS, grade, provider, reader

LOCK = OUT / "protocol.json"
MODELS = ROOT / "examples/zurich"
SIDES = ("asked", "foil")


def protocol():
    paths = [
        DESIGN,
        OUT / "subtypes.npz",
        OUT / "inventory.json",
        EAST_LOCK,
        Path(__file__).resolve(),
    ]
    paths += [
        ROOT / "tools" / (part + ".py")
        for part in (
            "hydrography",
            "water_pairs",
            "water_audit",
            "tune_oblique",
            "focus_views",
            "score_zurich",
        )
    ]
    paths += [
        ROOT / "src/bevflight" / (part + ".py")
        for part in (
            "water",
            "water_cli",
            "survey_cli",
            "active_survey",
            "instructions",
            "command",
            "vision/inspection",
            "vision/topology",
            "simulation",
            "navigation",
            "planner",
        )
    ]
    paths += [BASE / (part + "-tiles.json") for part in PANELS]
    paths += [
        MODELS / (part + "/tiles.json")
        for part in (
            "charts",
            "field",
            "outer",
            "valley",
            "east",
            "survey-map",
            "valley-cover",
            "east-cover",
        )
    ]
    paths += [
        MODELS / p
        for p in (
            "registration/registration.onnx",
            "compact/view.onnx",
            "compact/columns.onnx",
            "inspection-context/surface.onnx",
            "inspection-focus/surface.onnx",
            "inspection-focus/training.json",
        )
    ]
    tasks = read(DESIGN)
    summary = validate(tasks)
    focus = read(MODELS / "inspection-focus/training.json")
    if (set(focus["fit"]) | set(focus["validation"])) & set(summary["tiles"]):
        raise ValueError("inspection tuning area in trial")
    return dict(
        design=summary,
        methods=list(METHODS),
        side=list(SIDES),
        interpretation="One changed water noun per pair. Same camera, random seed, range and heading.",
        area="Reused evaluation areas. Not a new geographic holdout.",
        pass_rule="Marker within 10 m of the requested subtype, three live votes, all turns valid and safe. Absent noun must stop without turning. Each group must exceed 90%.",
        sources="Aerial forecast and GIS-ZH survey guide the camera. Weak swisstopo water classes are used only for design and grading. Map products may share surveys.",
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)},
    )


def trace(run):
    ticks = run.ticks
    return dict(
        track=[
            [
                round(t.time, 3),
                *np.round(t.state.position, 4),
                round(t.state.yaw, 6),
                *np.round(t.state.velocity, 4),
            ]
            for t in ticks
        ],
        proof=run.search.optical_proof,
        revisions=[
            dict(time=x.time, reason=x.reason, path=np.round(x.plan.points, 3).tolist())
            for x in run.revisions
        ],
    )


def launch(root, raw, method, net, ins, area, path):
    # Route and search depend only on the request and the two non-reference models.
    item = WaterOrder.from_json(raw)
    q = item.request
    prior = provider(MODELS, area, item.kind, method)
    flight = fly_active(root, net, q, ins, prior, name="water", viewer=True)
    r = assess(flight, q)
    data = trace(flight)
    packed = dumps(data, compact=True).encode()
    path.write_bytes(gzip.compress(packed, compresslevel=3, mtime=0))
    measures = score(flight, "fixed", q.route())
    if r["safe"] != bool(measures["safe"]) or r["collision_free"] != bool(
        measures["collision_free"]
    ):
        raise ValueError("inconsistent safety review")
    r.update(
        original=raw,
        kind=item.kind,
        method=method,
        protocol=digest(LOCK),
        archive=digest(path),
        confirmation=[{k: v for k, v in fr.items() if k != "photo"} for fr in data["proof"]],
        metrics={
            k: measures[k]
            for k in (
                "distance_m",
                "time_s",
                "observations",
                "replans",
                "risk_updates",
                "peak_jerk_mps3",
                "seam_max_jump",
                "horizontal_peak_mps",
                "final_speed_mps",
                "yaw_travel_deg",
                "min_gap_m",
                "safe",
                "collision_free",
            )
        },
    )
    return r


def inspect(r, raw, method, side, maps, archive=None):
    expected = WaterOrder.from_json(raw)
    if (
        r["original"] != raw
        or r["kind"] != expected.kind
        or r["method"] != method
        or r["protocol"] != digest(LOCK)
        or r["order"] != expected.request.order.as_dict()
        or r["request"]["start"] != raw["start"]
        or r["request"]["seed"] != raw["seed"]
        or len(r["archive"]) != 64
        or r["metrics"]["safe"] != int(r["safe"])
    ):
        raise ValueError("unexpected flight inputs")
    proof = r["confirmation"]
    if r["legs"]:
        times = [f["time"] for f in proof]
        if (
            len(times) != 3
            or sorted(set(times)) != times
            or times[-1] - times[0] > 5.0
            or any(v["pixel"] is None or v["prob"] < 0.05 - 1.0e-6 for v in proof)
            or r["legs"][0]["landmark"]["chart"] < 0.4 - 1.0e-6
        ):
            raise ValueError("missing live vote")
    elif proof:
        raise ValueError("proof without trigger")
    if archive is not None:
        if digest(archive) != r["archive"]:
            raise ValueError("different raw trace")
        stored = json.loads(gzip.decompress(archive.read_bytes()))
        if [{k: v for k, v in f.items() if k != "photo"} for f in stored["proof"]] != proof:
            raise ValueError("different raw confirmation")
        t = np.array(stored["track"])
        if abs(t[-1, 0] - r["metrics"]["time_s"]) > 0.0001 or not np.allclose(
            t[-1, 1:4], r["final_position"], rtol=0, atol=0.00012
        ):
            raise ValueError("flight ended at another point")
        if proof:
            pos = [t[np.argmin(abs(t[:, 0] - z["time"])), 1:3] for z in proof]
            if np.min(np.linalg.norm(np.diff(pos, axis=0), axis=1)) < 3.0 - 0.0002:
                raise ValueError("stationary repeat counted as a vote")
    return grade(expected, r, maps[expected.request.tile], absent=side == "foil")


def evaluate(pairs):
    def group(p):
        scores = {s: Counter(pair[s]["outcome"] for pair in p) for s in SIDES}
        both = sum(all(r[s]["passed"] for s in SIDES) for r in p)
        return dict(n=len(p), both=both, **{s: dict(y) for s, y in scores.items()})

    stats = {k: group([r for name, r in pairs.items() if name.startswith(k + "-")]) for k in TYPES}
    # Regroup the negatives by the word actually requested.
    absent = {
        k: sum(x["foil"]["passed"] and x["foil"]["kind"] == k for x in pairs.values())
        for k in TYPES
    }
    all_rows = [r[s] for r in pairs.values() for s in SIDES]
    hazards = [(n, s) for n, r in pairs.items() for s in SIDES if not r[s]["safe"]]
    return dict(
        by_scene=stats,
        withheld_by_word=absent,
        overall=group(list(pairs.values())),
        safe=sum(q["safe"] for q in all_rows),
        contacts=sum(not q["collision_free"] for q in all_rows),
        unsafe=[list(z) for z in hazards],
        flight_km=round(sum(q["metrics"]["distance_m"] for q in all_rows) / 1000, 4),
        both_above_target=all(z["both"] > z["n"] * 0.9 for z in stats.values()) and not hazards,
        words_above_target=all(z["asked"].get("pass", 0) > z["n"] * 0.9 for z in stats.values())
        and min(absent.values()) > 21
        and not hazards,
    )


def fly_batch(a, method, orders, net, inspector, maps):
    folders = locations()
    cases = {}
    work = a.cache / method
    if not a.check:
        work.mkdir(parents=True, exist_ok=True)
    dest = OUT / (method + ".json")
    previous = read(dest) if a.check else None
    for label, trial in orders.items():
        area = folders[trial["asked"]["tile"]][0]
        results = {}
        for side, raw in trial.items():
            path = work / f"{label}-{side}.json"
            movie = path.with_suffix(".json.gz")
            if not a.check and (not a.resume or not path.is_file() or not movie.is_file()):
                data = launch(getattr(a, area), raw, method, net, inspector, area, movie)
                path.write_text(dumps(data) + "\n")
            r = previous["pairs"][label][side] if a.check else read(path)
            result = inspect(
                r, raw, method, side, maps, movie if not a.check or a.verify else None
            )
            if a.check and any(r[k] != v for k, v in result.items()):
                raise ValueError("changed grade " + label)
            r.update(result)
            results[side] = r
        if method == "generic" and any(
            results["asked"][k] != results["foil"][k]
            for k in ["final_position", "status", "metrics", "legs", "confirmation"]
        ):
            raise ValueError("the generic policy must see the same water command")
        cases[label] = results
        if not a.check:
            print(
                method,
                label,
                *(r["outcome"] for r in results.values()),
                *(r["typed_gap_m"] for r in results.values()),
                flush=True,
            )
    body = dict(method=method, protocol=digest(LOCK), summary=evaluate(cases), pairs=cases)
    if not a.check:
        dest.write_text(dumps(body) + "\n")
    if read(dest) != body:
        raise ValueError("different water results")
    print(method, body["summary"]["overall"], body["summary"]["safe"], "safe", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    paths(p)
    p.add_argument("--method", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--cache", type=Path, default=ROOT / "runs/water-pairs")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.freeze:
        if any((OUT / (m + ".json")).exists() for m in METHODS):
            p.error("freeze before results")
        LOCK.write_text(dumps(protocol()) + "\n")
        print(digest(LOCK))
        return
    if read(LOCK) != protocol():
        raise ValueError("trial files changed")
    orders = read(DESIGN)
    maps = grids()
    net = None if a.check else Networks(MODELS / "compact")
    for method in a.method:
        ins = None if a.check else reader(MODELS, method)
        fly_batch(a, method, orders, net, ins, maps)


if __name__ == "__main__":
    main()
