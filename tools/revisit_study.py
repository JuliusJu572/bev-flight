"""A second visit using only the six semantic bytes per observed cell.

Run district_study.py --oblique-guide --only road river --cache ... first.
Use the first pass once, including its misses. This is a development study,
not a blind evaluation or a claim about first-time flights.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

from district_study import digest, passed, summarize
from score_zurich import score

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.vision.inspection import Inspector
from bevflight.vision.revisit import from_records, repeat_flight
from bevflight.zurich_cli import load_profile, options

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def read_strip(folder, name, spec, row):
    with gzip.open(folder / (name + ".json.gz"), "rt", encoding="utf8") as f:
        r = json.load(f)
    route, _ = parse_route(spec["task"])
    if (
        r["scene"] != name
        or r["chart_digest"] is not None
        or r["guide_source"] != "onboard"
        or row["task_sha"] != digest(spec)
        or r["mode"] != "urban-five"
        or r["metrics"]["seed"] != spec["seed"]
        or r["metrics"]["status"] != row["status"]
        or abs(r["metrics"]["distance_m"] - row["distance_m"]) > 0.001
        or list(route.start) != r["start"]
        or list(route.end) != r["goal"]
        or len(r["maps"]) != row["observations"]
    ):
        raise ValueError("different approach flight: " + name)
    # Deliberately whitelist the only fields allowed to cross the boundary.
    evidence = ({k: s[k] for k in ("visible", "time", "evidence")} for s in r["maps"])
    return from_records(route.tile, Grid(**r["grid"]), evidence)


def collect(tasks, rows, old, settings):
    original = {name: old["cases"][name] for name in tasks}
    if not old["settings"].get("oblique_guide") or "chart_sha" in old["settings"]:
        raise ValueError("first pass must be the unaided oblique camera")
    if any(row["settings_sha"] != digest(settings) for row in rows.values()):
        raise ValueError("different settings in a single report")
    if any(v["settings_sha"] != digest(old["settings"]) for v in original.values()):
        raise ValueError("different settings in first pass")
    first, second = summarize(tasks, original), summarize(tasks, rows)
    for name, r in rows.items():
        key = "within_20m_road" if name.startswith("road") else "within_20m_water"
        if (
            r["prior_share"] != original[name][key]
            or not 0 <= r["prior_share"] <= 1
            or not 0 < r["observed"] <= r["prior_bytes"] // 7
            or r["source_sha"] != digest(original[name])
            or len(r["prior_sha"]) != 64
            or r["prior_bytes"] % 7
        ):
            raise ValueError("invalid evidence for " + name)
    out = dict(
        first=first,
        second=second,
        total_km=round(first["flown_km"] + second["flown_km"], 4),
        all_s=round(sum(a["time_s"] for table in (original, rows) for a in table.values()), 3),
        gained=[k for k in tasks if passed(rows[k]) and not passed(original[k])],
        lost=[k for k in tasks if not passed(rows[k]) and passed(original[k])],
        max_prior_bytes=max(r["prior_bytes"] for r in rows.values()),
        strict_pair=sum(passed(original[k]) and passed(rows[k]) for k in tasks),
        observations=sum(a["observations"] for table in (original, rows) for a in table.values()),
    )
    return out


def experiment(net, inspector, maps, key, spec, cached, previous, settings, control=False):
    route, launch = parse_route(spec["task"])
    strip = read_strip(cached, key, spec, previous)
    start = perf_counter()
    run = repeat_flight(
        maps,
        net,
        key,
        inspector,
        route,
        launch,
        spec["seed"],
        spec["perturb"],
        None if control else strip,
        gap=settings["gap"],
        turn=settings["turn"],
    )
    elapsed = perf_counter() - start
    row = score(run, spec["criterion"], route)
    row.update(
        task_sha=digest(spec),
        settings_sha=digest(settings),
        end=list(run.ticks[-1].state.position),
        wall_s=round(elapsed, 3),
        legs=None,
        prior_sha=strip.digest,
        prior_bytes=strip.nbytes,
        observed=int((strip.counts > 0).sum()),
        source_sha=digest(previous),
        prior_share=previous["within_20m_road" if spec["group"] == "road" else "within_20m_water"],
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--manifest", type=Path, default=ROOT / "reports/district-tasks.json")
    p.add_argument("--first", type=Path, default=ROOT / "reports/districts/context.json")
    p.add_argument("--evidence", type=Path, default=ROOT / "runs/district-context")
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--out", type=Path, default=ROOT / "reports/districts/revisit.json")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/revisit")
    p.add_argument("--gap", type=float, default=5)
    p.add_argument("--turn", type=float, default=0)
    p.add_argument("--control", nargs="+", help="verify the baseline adapter, without any prior")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    data = load(a.manifest)
    tasks = {k: v for k, v in data["tasks"].items() if v["group"] in ("road", "river")}
    old = load(a.first)
    if digest(data) != old["manifest_sha"] or len(tasks) != 24:
        raise ValueError("need a complete and matching 24-route set")
    path = a.root / "inspection-context/surface.onnx"
    settings = dict(
        source_sha=digest(old),
        manifest_sha=digest(data),
        gap=a.gap,
        turn=a.turn,
        source="onboard six-class visit",
        inspector_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if (
        a.profile != "lite"
        or a.device not in (None, "onnx")
        or a.deploy
        or a.fusion
        or a.refine
        or a.half
        or a.encoder
        or old["settings"]["profile"] != "lite"
        or old["settings"]["inspector_sha"] != settings["inspector_sha"]
    ):
        p.error("expected matched Lite and inspection models")
    if a.check:
        d = load(a.out)
        result = collect(tasks, d["cases"], old, settings)
        if result != d["summary"] or settings != d["settings"]:
            raise ValueError("inconsistent revisit scores")
        print(
            result["first"]["passed"], result["second"]["passed"], result["gained"], result["lost"]
        )
        return
    net = load_profile(a)
    inspect = Inspector(path)
    a.cache.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i, key in enumerate(a.control or tasks, 1):
        spec = tasks[key]
        prev = old["cases"][key]
        f = a.cache / (key + ".json")
        if a.resume and not a.control and f.exists():
            r = load(f)
            if r["settings_sha"] != digest(settings) or r["task_sha"] != digest(spec):
                raise ValueError("different study in cache")
        else:
            r = experiment(
                net, inspect, a.maps, key, spec, a.evidence, prev, settings, bool(a.control)
            )
            if a.control:
                for metric in (
                    "distance_m",
                    "status",
                    "time_s",
                    "observations",
                    "replans",
                    "pass_mission",
                    "safe",
                    "within_20m_road",
                    "within_20m_water",
                    "min_gap_m",
                    "seam_max_jump",
                ):
                    if r[metric] != prev[metric]:
                        raise ValueError(
                            f"adapter mismatch: {key} {metric} {r[metric]} {prev[metric]}"
                        )
            else:
                f.write_text(dumps(r) + "\n")
        rows[key] = r
        print(
            i,
            key,
            "match" if a.control else passed(r),
            r["status"],
            r["prior_share"],
            r["within_20m_road" if spec["group"] == "road" else "within_20m_water"],
            "safe",
            r["safe"],
            round(r["wall_s"], 1),
            flush=True,
        )
    if not a.control:
        summary = collect(tasks, rows, old, settings)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(dumps(dict(settings=settings, summary=summary, cases=rows)) + "\n")


if __name__ == "__main__":
    main()
