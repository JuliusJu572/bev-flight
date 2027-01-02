"""No-chart corridor runs with a single oblique camera or the three-view verifier.

The main two RGB cameras, height sensor, mission, dynamics and link policy
are unchanged. The extra camera count and its model change together. Opening
observations are used to distinguish a semantic gain from a different route.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from district_study import digest, passed, summarize
from score_zurich import score

from bevflight.report import dumps
from bevflight.route_io import parse_route
from bevflight.vision.inspection import Inspector
from bevflight.vision.revisit import repeat_flight
from bevflight.vision.wide import WideInspector
from bevflight.zurich import IDS, INDEX
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_splits import FIELD

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(p.read_text())


def first_frame(run):
    # Deliberately score only after touchdown. Never feed reference IDs to
    # the map accumulator, inspection cameras or planner.
    m = run.maps[0]
    bits = np.frombuffer(m.evidence, np.uint8).reshape(-1, 11)
    ids = m.visible
    label = INDEX[run.scene.semantic.ravel()[ids]].astype(int)
    if m.time or not len(ids) or len(bits) != len(ids) or np.any(label >= 6):
        raise ValueError("missing opening estimates")
    counts = np.bincount(label * 6 + bits[:, :6].argmax(1), minlength=36).reshape(6, 6)
    signature = hashlib.sha256()
    for item in (
        ids.astype("<i4"),
        label.astype(np.uint8),
        bits[:, 6:10],
        m.views[0],
        np.array(run.scene.initial.position),
    ):
        signature.update(np.ascontiguousarray(item).tobytes())
    return dict(columns=len(ids), input_sha=signature.hexdigest(), confusion=counts.tolist())


def summarize_opening(rows):
    v = np.stack([r["opening"]["confusion"] for r in rows]).sum(0)
    if (
        not np.issubdtype(v.dtype, np.integer)
        or (v < 0).any()
        or v.shape != (6, 6)
        or np.trace(v) == 0
    ):
        raise ValueError("invalid semantic metrics")
    diag = v.diagonal()
    den = v.sum(0) + v.sum(1) - diag
    iou = diag / den.clip(1)
    return dict(
        n=int(v.sum()),
        iou=iou.tolist(),
        miou=float(iou[v.sum(1) > 0].mean()),
        confusion=v.tolist(),
    )


def results(tasks, rows, settings):
    s = summarize(tasks, rows)
    if len(tasks) != 24 or set(s["groups"]) != {"road", "river"}:
        raise ValueError("complete all 24 corridor missions")
    for row in rows.values():
        q = row["opening"]
        if digest(settings) != row["settings_sha"] or q["columns"] != np.sum(q["confusion"]):
            raise ValueError("mixed runs or invalid counts")
    s.update(
        vision={
            k: summarize_opening(
                [r for name, r in rows.items() if cond is None or tasks[name]["perturb"] == cond]
            )
            for k, cond in [("all", None), ("clean", False), ("perturbed", True)]
        },
        distance_share={
            k: float(
                np.mean(
                    [
                        r["within_20m_road" if k == "road" else "within_20m_water"]
                        for name, r in rows.items()
                        if tasks[name]["group"] == k
                    ]
                )
            )
            for k in ("road", "river")
        },
        replans=sum(r["replans"] for r in rows.values()),
        observations=sum(r["observations"] for r in rows.values()),
    )
    return s


def experiment(root, net, camera, name, spec, settings):
    route, launch = parse_route(spec["task"])
    start = perf_counter()
    run = repeat_flight(
        root,
        net,
        name,
        camera,
        route,
        launch,
        spec["seed"],
        spec["perturb"],
        None,
        keep=True,
        continuation=settings.get("policy"),
    )
    elapsed = perf_counter() - start
    if run.chart_digest or run.corridor_guide.posterior is not None:
        raise ValueError("no prior allowed")
    row = score(run, spec["criterion"], route)
    row.update(
        task_sha=digest(spec),
        settings_sha=digest(settings),
        end=list(run.ticks[-1].state.position),
        legs=None,
        wall_s=round(elapsed, 3),
        opening=first_frame(run),
    )
    return row


def linked(a, b):
    if a["settings"]["manifest_sha"] != b["settings"]["manifest_sha"]:
        raise ValueError("different missions")
    gains = []
    losses = []
    for name, x in a["cases"].items():
        y = b["cases"][name]
        if (
            x["task_sha"] != y["task_sha"]
            or x["opening"]["input_sha"] != y["opening"]["input_sha"]
        ):
            raise ValueError("unpaired start " + name)
        if passed(x) != passed(y):
            (gains if passed(y) else losses).append(name)
    return dict(gained=gains, lost=losses)


def show(version, d):
    s = d["summary"]
    print(
        version,
        s["passed"],
        s["unsafe"],
        s["failed"],
        "miou",
        round(s["vision"]["all"]["miou"], 5),
        "replans",
        s["replans"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/wide")
    p.add_argument("--scope", choices=("district", "expansion"), default="district")
    p.add_argument("--out", type=Path, default=ROOT / "reports/wide")
    p.add_argument("--arms", nargs="+", choices=("context", "wide"), default=["context", "wide"])
    p.add_argument("--native", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (
        a.profile != "lite"
        or a.device not in (None, "onnx")
        or a.deploy
        or a.fusion
        or a.half
        or a.refine
        or a.encoder
    ):
        p.error("requires the common Lite primary cameras")
    design = load(
        ROOT
        / "reports"
        / ("district-tasks.json" if a.scope == "district" else "expansion/tasks.json")
    )
    tasks = {k: v for k, v in design["tasks"].items() if v["group"] in ("road", "river")}
    a.out.mkdir(exist_ok=True, parents=True)
    net = None if a.check else load_profile(a)
    all_results = {}
    for arm in a.arms:
        path = a.root / ("inspection-" + arm) / "surface.onnx"
        settings = dict(
            manifest_sha=digest(design),
            scope=a.scope,
            base="lite",
            prior=None,
            class_order=IDS.tolist(),
            arm=arm,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        output = a.out / (a.scope + "-" + arm + ".json")
        if a.check:
            d = load(output)
            if d["settings"] != settings or d["summary"] != results(tasks, d["cases"], settings):
                raise ValueError("inconsistent results")
        else:
            cam = WideInspector(path, native=a.native) if arm == "wide" else Inspector(path)
            cache = a.cache / a.scope / arm
            cache.mkdir(exist_ok=True, parents=True)
            rows = {}
            for i, (name, spec) in enumerate(tasks.items(), 1):
                source = (
                    a.maps
                    if a.scope == "district"
                    else (a.field if spec["task"]["tile"] in FIELD else a.outer)
                )
                dest = cache / (name + ".json")
                if a.resume and dest.exists():
                    r = load(dest)
                    if r["settings_sha"] != digest(settings) or r["task_sha"] != digest(spec):
                        raise ValueError("stale cache")
                else:
                    r = experiment(source, net, cam, name, spec, settings)
                    dest.write_text(dumps(r) + "\n")
                rows[name] = r
                print(
                    i,
                    a.scope,
                    arm,
                    name,
                    r["status"],
                    passed(r),
                    r["within_20m_road" if spec["group"] == "road" else "within_20m_water"],
                    r["safe"],
                    r["wall_s"],
                    flush=True,
                )
            d = dict(settings=settings, summary=results(tasks, rows, settings), cases=rows)
            output.write_text(dumps(d) + "\n")
        if a.scope == "district" and arm == "context":
            old = load(ROOT / "reports/districts/context.json")
            for key, r in d["cases"].items():
                if any(
                    old["cases"][key][n] != r[n]
                    for n in (
                        "status",
                        "distance_m",
                        "replans",
                        "time_s",
                        "within_20m_road",
                        "within_20m_water",
                        "safe",
                        "min_gap_m",
                    )
                ):
                    raise ValueError("oblique baseline changed " + key)
        show(arm, d)
        all_results[arm] = d
    if set(all_results) == {"context", "wide"}:
        print(linked(all_results["context"], all_results["wide"]))


if __name__ == "__main__":
    main()
