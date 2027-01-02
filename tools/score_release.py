"""Run end-to-end tests on the four-file Portable + Fusion release.

The 18-run precision panel is nested in the full evaluation. Expand a
partially completed panel with --full and --resume without counting any
case twice. This runner only accepts matched, verified model files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from deployment_flights import audit, suite
from score_bends import bends, check, chord_share
from score_zurich import score
from verify_flights import assess
from zurich_cases import cases

from bevflight.report import dumps
from bevflight.vision.deployment import Pack
from bevflight.vision.fusion import Fusion
from bevflight.zurich_flights import fly


def inventory():
    tasks = {}
    for case, (group, route, init, noise, seed) in cases().items():
        tasks[case] = (case, group, route, init, noise, seed, "main")
    for case, (route, init, noise, seed) in bends().items():
        for mode in ["main", "no_follow"]:
            key = case if mode == "main" else case + "-plain"
            tasks[key] = (case, "corridor", route, init, noise, seed, mode)
    if len(tasks) != 123 or not set(suite()).issubset(tasks):
        raise ValueError("incomplete or unmatched tasks")
    return tasks


def inputs(root, key):
    folder = root / "deploy" / ("portable-" + key + "-r1")
    head = root / "fusion" / (key + ".onnx")
    weights = {}
    for directory, names in [
        (folder, ("refined.onnx", "scan.onnx", "view.onnx")),
        (head.parent, (head.name,)),
    ]:
        manifest = json.loads((directory / "manifest.json").read_text())["files"]
        for name in names:
            p = directory / name
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            desc = manifest.get(name, manifest.get(p.stem))
            if desc["sha256"] != digest or p.stat().st_size != desc["bytes"]:
                raise ValueError(f"wrong file {p}")
            weights[p.relative_to(root).as_posix()] = dict(sha256=digest, bytes=desc["bytes"])
    return folder, head, weights


def assignment(tasks):
    data = {
        name: dict(case=k, group=g, route=asdict(r), start=init, perturb=q, seed=s, variant=v)
        for name, (k, g, r, init, q, s, v) in tasks.items()
    }
    return hashlib.sha256(dumps(data, compact=True).encode()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(dumps(obj) + "\n", encoding="utf8")
    tmp.replace(path)


def tabulate(path, data, check_only):
    if not check_only:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if rows != [{k: "" if v is None else str(v) for k, v in r.items()} for r in data]:
        raise ValueError(f"CSV mismatch {path}")
    return rows


def run(a):
    tasks = inventory()
    folder, head, weights = inputs(a.root, a.precision)
    a.out.mkdir(exist_ok=True, parents=True)
    dest = a.out / (a.precision + ".json")
    identity = dict(
        format=a.precision,
        model="portable-r1+fusion",
        terminal_view=True,
        tasks_sha=assignment(tasks),
        files=weights,
        total_bytes=sum(v["bytes"] for v in weights.values()),
    )
    log = dict(identity=identity, rows={})
    if a.check or a.resume and dest.exists():
        log = json.loads(dest.read_text())
        if log["identity"] != identity:
            raise ValueError("changed settings or task inventory")
    subset = suite()
    selected = list(subset)
    if a.full:
        selected.extend(k for k in tasks if k not in subset)
    rows = log["rows"]
    if set(rows) - tasks.keys():
        raise ValueError("unrecognized case")
    if not a.check:
        net = Fusion(Pack(folder, "portable"), head)
        for n, k in enumerate(selected, 1):
            if k in rows:
                continue
            name, group, r, launch, perturb, seed, variant = tasks[k]
            start = perf_counter()
            run = fly(
                a.root,
                net,
                name,
                variant,
                route=r,
                launch=launch,
                seed=seed,
                perturb=perturb,
                viewer=False,
                terminal_view=True,
            )
            result = score(run, group, r)
            result.update(pack=a.precision, wall_s=round(perf_counter() - start, 3))
            if name in bends():
                result.update(
                    variant="rules" if variant == "main" else "plain",
                    chord_share=chord_share(a.root, r),
                )
            rows[k] = result
            del run
            write(dest, log)
            print(
                f"{n}/{len(selected)}",
                a.precision,
                k,
                result["status"],
                result["pass_mission"],
                result["safe"],
                result["wall_s"],
                flush=True,
            )
    panel = audit({k: rows[k] for k in subset}, a.precision, subset)
    if a.check and panel != log["panel"]:
        raise ValueError("matched summary differs")
    log["panel"] = panel
    print(panel, flush=True)
    if a.full:
        if set(rows) != set(tasks):
            raise ValueError("incomplete full evaluation")
        urban = tabulate(
            a.out / (a.precision + "-missions.csv"), [rows[k] for k in cases()], a.check
        )
        twist = tabulate(
            a.out / (a.precision + "-bends.csv"),
            [v for k in tasks if (v := rows[k])["case"] in bends()],
            a.check,
        )
        result = assess(urban)
        turns = check(twist)
        complete = dict(
            routes=result,
            bends=turns,
            accepted=result["accepted"] and turns["accepted"],
            positive=result["arrivals"] + turns["rules"]["passed"],
            total=96,
        )
        if a.check and complete != log["full"]:
            raise ValueError("full summary differs")
        log["full"] = complete
        print("primary", complete["positive"], "/96", complete["accepted"], flush=True)
    if not a.check:
        write(dest, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--out", type=Path, default=Path("reports/fusion/flights"))
    p.add_argument("--precision", choices=("fp32", "fp16", "fp8", "fp8fit"), required=True)
    p.add_argument("--full", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
