"""Paired A* measurements on live, probabilistic Zürich cost volumes.

The reference already has the optional C ray, tail and Dijkstra helpers.
The new variant fuses planar sweeps and uses a sparse compiled open set.
Neither the Python controller nor both field-building steps can see truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from zurich_cases import cases

from bevflight import navigation
from bevflight.gallery import GALLERY
from bevflight.planner import NoPath, plan
from bevflight.zurich_cli import load_profile
from bevflight.zurich_flights import fly

# Include easy renewals, long climbs, exact-level obstacles, a detour, a
# change of goal, a river bend and a road. Select before profiling.
SETS = (
    "fixed-2-level",
    "corridor-3-level",
    "closures-1-rest",
    "relief-1-level",
    "relief-4-rest",
    "search-1-level",
    "bend",
    "boulevard",
    "bendwest",
    "terrace",
)


def summary(values):
    return {
        name: round(float(np.percentile(values, k)), 4)
        for name, k in (("p50_ms", 50), ("p95_ms", 95), ("peak_ms", 100))
    } | {"sum_ms": round(sum(values), 4)}


def probe(a):
    import _bevflight_rays

    if not hasattr(_bevflight_rays, "planar"):
        raise RuntimeError("rebuild ./accelerators/rays first")
    net = load_profile(
        argparse.Namespace(root=a.root, profile="lite", device="onnx", encoder=None, refine=None)
    )
    records = []
    flights = {}

    def measure(*args, **kwargs):
        v, state, goal = args

        def solve(native):
            start = perf_counter_ns()
            try:
                result = plan(*args, **kwargs, native=native)
            except NoPath as e:
                result = e
            dt = (perf_counter_ns() - start) * 1e-6
            return result, dt

        def key(r):
            if isinstance(r, NoPath):
                return (type(r).__name__, str(r))
            return (
                r.nodes,
                r.cost,
                r.expanded,
                r.candidates,
                r.frontier,
                r.tail_cost,
                r.indirect,
                r.comfort_cost,
                r.points.tobytes(),
            )

        reference, _ = solve(False)
        signature = key(reference)
        measurements = [[], []]
        for i in range(a.repeats):
            for native in (True, False) if (len(records) + i) % 2 else (False, True):
                r, dt = solve(native)
                if key(r) != signature:
                    raise ValueError(f"changed result on {name}, search {len(records)}")
                measurements[native].append(dt)
        digest = hashlib.sha256(repr(signature).encode()).hexdigest()
        records.append(
            dict(
                case=name,
                position=state.position,
                goal=goal,
                shape=v.extra.shape,
                expanded=getattr(reference, "expanded", None),
                error=str(reference) if isinstance(reference, NoPath) else None,
                sha256=digest,
                reference_ms=round(float(np.median(measurements[0])), 5),
                native_ms=round(float(np.median(measurements[1])), 5),
                samples_ms=np.asarray(measurements).round(5).tolist(),
            )
        )
        if isinstance(reference, NoPath):
            raise reference
        return reference

    with patch.object(navigation, "plan", measure):
        for name in a.only or SETS:
            if name in GALLERY:
                route = replace(GALLERY[name])
                launch, noise, seed = (0.0, 2.0, 0.0), False, 7
            else:
                _, route, launch, noise, seed = cases()[name]
            r = fly(
                a.root,
                net,
                name,
                route=route,
                launch=launch,
                perturb=noise,
                seed=seed,
                viewer=False,
            )
            entries = [row for row in records if row["case"] == name]
            if not entries:
                raise ValueError("no search samples")
            flights[name] = dict(
                status=r.status,
                calls=len(entries),
                tile=route.tile,
                speed=route.speed,
                expanded=r.metrics()["expanded"],
            )
            print(
                name,
                r.status,
                len(entries),
                summary([q["reference_ms"] for q in entries]),
                summary([q["native_ms"] for q in entries]),
                flush=True,
            )
    return dict(
        repeats=a.repeats,
        profile="lite",
        runtime="onnx",
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        flights=flights,
        records=records,
    )


def check(data):
    records = data["records"]
    result = {}
    for k, rows in [
        ("all", records),
        ("under_500", [r for r in records if (r["expanded"] or 0) < 500]),
        ("500_plus", [r for r in records if (r["expanded"] or 0) >= 500]),
    ]:
        if not rows:
            continue
        ref = summary([r["reference_ms"] for r in rows])
        native = summary([r["native_ms"] for r in rows])
        result[k] = dict(
            calls=len(rows),
            reference=ref,
            native=native,
            faster=sum(r["native_ms"] < r["reference_ms"] for r in rows),
            aggregate_speedup=round(ref["sum_ms"] / native["sum_ms"], 4),
        )
    for row in records:
        times = np.array(row["samples_ms"])
        if times.shape != (2, data["repeats"]) or not np.isfinite(times).all() or times.min() <= 0:
            raise ValueError("bad timing")
        if not np.allclose(
            np.median(times, axis=1),
            [row["reference_ms"], row["native_ms"]],
            rtol=0.0,
            atol=0.000011,
        ):
            raise ValueError("bad median")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--only", nargs="+", choices=SETS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/search-profile.json"))
    a = p.parse_args()
    if a.repeats < 1:
        p.error("positive repeats required")
    if a.check:
        data = json.loads(a.out.read_text())
        if (
            list(data["flights"]) != list(SETS)
            or data["repeats"] < 3
            or any(m["status"] != "arrived" for m in data["flights"].values())
            or check(data) != data["summary"]
        ):
            raise ValueError("unexpected A* study")
    else:
        data = probe(a)
        data["summary"] = check(data)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["summary"])


if __name__ == "__main__":
    main()
