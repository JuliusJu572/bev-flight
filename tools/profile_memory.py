"""Separate allocation audit for paired A* calls and rolling Zürich maps.

Memory tracing is intentionally isolated from latency measurement. For native
A*, both the heap and the record allocator use PyMem, including bucket resize
peaks. These are traced allocation requests, not driver bytes or OS RSS. We
measure above the already prepared cost volume. For map storage we compare
the same set of known cells, using one fine record per cell as the reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import numpy as np
from profile_search import SETS
from zurich_cases import cases

from bevflight import navigation
from bevflight.gallery import GALLERY
from bevflight.memory import MapMemory
from bevflight.planner import NoPath, plan
from bevflight.route_io import parse_route
from bevflight.zurich_cli import load_profile
from bevflight.zurich_flights import fly

SEEDED = ("across-01", "across_blocked-02")
SAMPLE = (
    "fixed-2-level",
    "corridor-3-level",
    "relief-1-level",
    "relief-4-rest",
    "bend",
    "boulevard",
    *SEEDED,
)


def signature(plan):
    if isinstance(plan, NoPath):
        return (type(plan).__name__, str(plan))
    return (
        plan.nodes,
        plan.points.tobytes(),
        plan.cost,
        plan.expanded,
        plan.candidates,
        plan.frontier,
        plan.tail_cost,
        plan.indirect,
        plan.comfort_cost,
        plan.sightline,
    )


def record(a):
    import _bevflight_astar

    if not getattr(_bevflight_astar, "tracked_allocator", 0):
        raise RuntimeError("rebuild the optional accelerators first")
    net = load_profile(
        argparse.Namespace(root=a.root, profile="lite", device="onnx", encoder=None, refine=None)
    )
    tasks = cases()
    districts = json.loads(a.manifest.read_text())["tasks"]
    flights = {}
    calls = []
    saved = MapMemory.store

    def measure(*args, **kwargs):
        volume = args[0]

        def solve(native):
            try:
                return plan(*args, **kwargs, native=native)
            except NoPath as e:
                return e

        # Initialise caches, Python imports and per-profile motion tables.
        warm = solve(True)
        reference = signature(warm)
        sizes = []
        for native in (False, True):
            tracemalloc.start(1)
            try:
                tracemalloc.reset_peak()
                start = tracemalloc.get_traced_memory()[0]
                trial = solve(native)
                size = tracemalloc.get_traced_memory()[1] - start
            finally:
                tracemalloc.stop()
            if signature(trial) != reference:
                raise ValueError("unequal memory trial solutions")
            sizes.append(size)
        calls.append(
            dict(
                case=name,
                shape=list(volume.extra.shape),
                expanded=getattr(warm, "expanded", 0),
                match_sha256=hashlib.sha256(repr(reference).encode()).hexdigest(),
                python_peak=sizes[0],
                native_peak=sizes[1],
            )
        )
        if isinstance(warm, NoPath):
            raise warm
        return warm

    def capture(self, m, pos):
        saved(self, m, pos)
        known = m.known
        fine = int(known.sum())
        uncompressed = fine * self.fine.dtype.itemsize
        dense = sum(arr.nbytes for arr in vars(m).values() if isinstance(arr, np.ndarray))
        restored = self.snapshot()
        if not np.array_equal(known, restored.known):
            raise ValueError("lost visibility mask")
        if np.any(restored.top[known] < m.top[known] - 1.0e-8):
            raise ValueError("coarsening understates a measured column")
        maps.append((fine, len(self.fine), len(self.coarse), uncompressed, self.nbytes, dense))

    with patch.object(navigation, "plan", measure), patch.object(MapMemory, "store", capture):
        for name in a.only or SAMPLE:
            if name in GALLERY:
                r = GALLERY[name]
                launch, noise, seed = (0.0, 2.0, 0.0), False, 7
            elif name in districts:
                spec = districts[name]
                r, launch = parse_route(spec["task"])
                noise, seed = spec["perturb"], spec["seed"]
            else:
                _, r, launch, noise, seed = tasks[name]
            maps = []
            run = fly(
                a.map_root,
                net,
                name,
                launch=launch,
                route=r,
                perturb=noise,
                seed=seed,
                viewer=False,
            )
            totals = np.asarray(maps, dtype=np.int64)
            peaks = totals.max(axis=0)
            flights[name] = dict(
                status=run.status,
                tile=r.tile,
                frames=len(maps),
                calls=sum(q["case"] == name for q in calls),
                peak_known=int(peaks[0]),
                peak_fine=int(peaks[1]),
                peak_coarse=int(peaks[2]),
                peak_full_resolution=int(peaks[3]),
                peak_two_resolution=int(peaks[4]),
                peak_dense_numpy=int(peaks[5]),
                peak_with_history=max(q.stored_bytes for q in run.maps),
                last=maps[-1],
                total_full=int(totals[:, 3].sum()),
                total_packed=int(totals[:, 4].sum()),
            )
            print(
                name,
                run.status,
                "frames",
                len(maps),
                "calls",
                flights[name]["calls"],
                "stored",
                maps[-1][3:5],
                flush=True,
            )
    return dict(
        python=platform.python_version(),
        system=platform.system(),
        profile="lite",
        device="onnx",
        columns=["known", "fine", "coarse", "full", "two_resolution", "dense_numpy"],
        calls=calls,
        flights=flights,
    )


def summary(data):
    calls = data["calls"]
    flights = data["flights"]
    if not calls or any(
        q["calls"] != sum(c["case"] == k for c in calls) for k, q in flights.items()
    ):
        raise ValueError("missing search calls")
    result = {
        "search_calls": len(calls),
        "observations": sum(r["frames"] for r in flights.values()),
    }
    for key in ("python_peak", "native_peak"):
        v = np.array([r[key] for r in calls])
        if v.min() <= 0:
            raise ValueError("incomplete memory trace")
        result[key] = dict(
            p50_bytes=round(np.median(v)),
            p95_bytes=round(np.percentile(v, 95)),
            max_bytes=int(v.max()),
        )
    result.update(
        native_smaller=sum(r["python_peak"] > r["native_peak"] for r in calls),
        compression_saving=1
        - sum(q["total_packed"] for q in flights.values())
        / sum(q["total_full"] for q in flights.values()),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--map-root", type=Path)
    p.add_argument("--manifest", type=Path, default=Path("reports/district-tasks.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+", choices=(*SETS, *SEEDED))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        data = json.loads(a.out.read_text())
        if (
            tuple(data["flights"]) != SAMPLE
            or any(r["status"] != "arrived" for r in data["flights"].values())
            or data["summary"] != summary(data)
        ):
            raise ValueError("memory report mismatch")
    else:
        a.map_root = a.map_root or a.root
        data = record(a)
        data["summary"] = summary(data)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["summary"])


if __name__ == "__main__":
    main()
