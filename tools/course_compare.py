"""Check the optional C++ guide search against Python on 96 measured price fields.

Run export to materialise reproducible inputs, validate for exact cell and
objective agreement, and timing on a quiet host for elapsed-cost estimates.
No simulator stepping, image inference or terrain I/O is timed here.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from extended_trial import FOLLOW, area, ceiling, parse_route, roots
from fused_maps import OUTPUT, ROOT, digest, read
from terrain_trial import OUT, SURVEY, inputs

from bevflight.governor import launch_scene
from bevflight.intent import HeadingGuide
from bevflight.report import dumps
from bevflight.vision.course import course
from bevflight.vision.lookahead import field
from bevflight.vision.shore import ShoreMap

BASE = OUT / "native"
SOURCE = BASE / "inputs.json"
PARITY = BASE / "equality.json"
TIMES = BASE / "speed.json"
SEED = 1046187


def tasks():
    table = read(SURVEY / "tasks.json")["tasks"]
    chosen = {k: s for k, s in table.items() if s["group"] in FOLLOW}
    if Counter(s["group"] for s in chosen.values()) != {g: 24 for g in FOLLOW}:
        raise ValueError("unmatched routes")
    return chosen


def write(path, record, check):
    text = dumps(record) + "\n"
    if check:
        if path.read_text() != text:
            raise ValueError("archive mismatch " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def export(a):
    guide = ShoreMap(OUTPUT / "context/maps")
    meta = dict(tasks=digest(SURVEY / "tasks.json"), guide=guide.digest, files={})
    folder = a.storage / "pricing"
    folder.mkdir(exist_ok=True, parents=True)
    for i, (key, spec) in enumerate(tasks().items(), 1):
        r, launch = parse_route(spec["task"])
        region = area(r.tile)
        root = getattr(a, region)
        scene = launch_scene(root, key, r, launch, False, "main", ceiling(r))
        readings = inputs(root, a.storage / "guarded/20", region, r)
        rule = next(t for t in r.rules if t.effect == "follow")
        p = guide.probability(r.tile, r.crop, rule.kind)
        link = HeadingGuide(scene.grid, rule, p, scene.mission, scene.limits)
        args, _ = field(
            scene.grid, r.start, scene.initial.yaw, r.end, scene.limits, link.fence, readings, link
        )
        path = folder / (key + ".npz")
        data = dict(zip(("cost", "start", "goal", "yaw", "turn"), args, strict=True))
        if a.check:
            with np.load(path) as original:
                if any(not np.array_equal(val, original[k]) for k, val in data.items()):
                    raise ValueError("nonreproducible forecast " + key)
        else:
            np.savez(path, **data)
        meta["files"][key] = digest(path)
        if i % 12 == 0:
            print("inputs", i, key, flush=True)
    write(SOURCE, meta, a.check)


def finite_cases():
    rng = np.random.default_rng(SEED)
    for i in range(96):
        h, w = rng.integers(1, 40, 2)
        c = np.ones((h, w)) if i % 3 == 0 else rng.uniform(0.2, 12, (h, w))
        if i % 4 == 1:
            c[:, w // 2] += 1000
        yaw = i * np.pi / 16 if i % 3 else rng.normal()
        yield (c, (0, 0), (int(w - 1), int(h - 1)), float(yaw), float(rng.uniform(0.015, 7)))


def sample(a, key):
    p = a.storage / "pricing" / (key + ".npz")
    if digest(p) != read(SOURCE)["files"][key]:
        raise ValueError("archive changed")
    with np.load(p) as d:
        return d["cost"], tuple(d["start"]), tuple(d["goal"]), float(d["yaw"]), float(d["turn"])


def pair(job):
    py, native = (course(*job, compiled=flag) for flag in (False, True))
    if not np.array_equal(py.chain, native.chain) or not np.isclose(
        py.price, native.price, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("different solution")
    return dict(
        cost=py.price,
        difference=abs(native.price - py.price),
        cells=job[0].size,
        route=len(py.chain),
        visited=native.touched_cells,
        reverse=native.reverse_pops,
        heading=native.heading_pops,
        peak_reverse=native.reverse_queue,
        peak_heading=native.heading_queue,
    )


def audit(a):
    rows = {}
    stress = [pair(job) for job in finite_cases()]
    for i, k in enumerate(tasks(), 1):
        rows[k] = pair(sample(a, k))
        if i % 8 == 0:
            print("parity", i, k, flush=True)
    write(
        PARITY,
        dict(
            input=digest(SOURCE),
            module=digest(ROOT / "accelerators/rays/course.cpp"),
            synthetic=len(stress),
            equal_cell_for_cell=len(rows),
            jobs=rows,
        ),
        a.check,
    )


def speed(a):
    parity = read(PARITY)
    keys = list(tasks())
    if parity["input"] != digest(SOURCE) or parity["module"] != digest(
        ROOT / "accelerators/rays/course.cpp"
    ):
        raise ValueError("rerun the parity check")
    rows = {}
    if not a.check:
        for job in list(finite_cases())[:5]:
            pair(job)
        counter = np.random.default_rng(SEED)
        for k in counter.permutation(keys):
            job = sample(a, k)
            samples = {"python": [], "native": []}
            order = (False, True) if int(counter.integers(2)) else (True, False)
            for fast in order:
                for _ in range(5 if fast else 1):
                    start = perf_counter_ns()
                    result = course(*job, compiled=fast)
                    ns = perf_counter_ns() - start
                    if not np.isclose(result.price, parity["jobs"][k]["cost"]):
                        raise ValueError("unstable price")
                    samples["native" if fast else "python"].append(int(ns))
            rows[str(k)] = samples
            print(
                k,
                round(samples["python"][0] / 1.0e6, 2),
                round(np.median(samples["native"]) / 1.0e6, 2),
                flush=True,
            )
    else:
        rows = read(TIMES)["runtime_ns"]
    x, y = np.array(
        [[np.median(rows[k][n]) / 1.0e6 for n in ("python", "native")] for k in keys]
    ).T
    if set(rows) != set(keys) or min(x.min(), y.min()) <= 0:
        raise ValueError("missing timings")
    write(
        TIMES,
        dict(
            parity=digest(PARITY),
            scope="Only the planar heading-priced preflight guide. The local 3D planner, model, tracking and sensor are excluded.",
            python_ms=np.quantile(x, [0.5, 0.95]).tolist(),
            native_ms=np.quantile(y, [0.5, 0.95]).tolist(),
            median_paired=float(np.median(x / y)),
            runtime_ns=rows,
        ),
        a.check,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stage", choices=("export", "parity", "timing"), required=True)
    a = parser.parse_args()
    {"export": export, "parity": audit, "timing": speed}[a.stage](a)
