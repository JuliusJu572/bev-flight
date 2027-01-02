"""Ablate local route price, directional support and short branch memory.

No geographic prior, past flight strip, reference label or desired centreline
is available to the controller. Compare each opening measurement and every
launch ID against the already flown oblique or wide-camera controls.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from district_study import digest, passed
from wide_study import ROOT, experiment, linked, load, results, show

from bevflight.report import dumps
from bevflight.vision import continuation
from bevflight.vision.inspection import Inspector
from bevflight.vision.wide import WideInspector
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_splits import FIELD

ARMS = {
    "steer": dict(extrapolate=False, inertia=False),
    "lines": dict(extrapolate=True, inertia=False),
    "carry": dict(extrapolate=True, inertia=True),
}


def paired(data, old):
    counts = linked(old, data)
    if data["summary"]["vision"] != old["summary"]["vision"]:
        raise ValueError("different opening probabilities")
    keys = ("comfort_rms", "time_s", "replans", "speed_reversals", "distance_m", "share")
    after, before = data["cases"], old["cases"]
    for metric in keys:

        def values(table, metric=metric):
            return np.array(
                [
                    table[k][metric]
                    if metric != "share"
                    else table[k][
                        "within_20m_road" if k.startswith("road") else "within_20m_water"
                    ]
                    for k in before
                ],
                dtype=float,
            )

        x, y = values(before), values(after)
        if not np.isfinite((x, y)).all():
            raise ValueError("missing paired measure")
        counts[metric] = dict(
            before=float(x.mean()),
            after=float(y.mean()),
            smaller=int((y < x).sum()),
            larger=int((y > x).sum()),
            median_change=float(np.median(y - x)),
        )
    return counts


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--cache", type=Path, default=ROOT / "runs/local")
    p.add_argument("--scope", choices=("district", "expansion"), default="district")
    p.add_argument("--camera", choices=("context", "wide"), default="context")
    p.add_argument("--out", type=Path, default=ROOT / "reports/wide")
    p.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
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
        p.error("requires the same Lite primary cameras")
    design = load(
        ROOT
        / "reports"
        / ("district-tasks.json" if a.scope == "district" else "expansion/tasks.json")
    )
    tasks = {k: v for k, v in design["tasks"].items() if v["group"] in ("road", "river")}
    path = a.root / ("inspection-" + a.camera) / "surface.onnx"
    name = a.scope + "-" + a.camera
    base = load(a.out / (name + ".json"))
    if (
        base["settings"]["manifest_sha"] != digest(design)
        or base["settings"]["sha256"] != sha(path)
        or base["settings"]["prior"] is not None
        or base["summary"] != results(tasks, base["cases"], base["settings"])
    ):
        raise ValueError("changed control")
    net = None if a.check else load_profile(a)
    for arm in a.arms:
        title = name + "-" + arm
        settings = dict(
            **base["settings"],
            policy=ARMS[arm],
            code_sha256=sha(Path(continuation.__file__)),
            control_sha256=digest(base),
        )
        output = a.out / (title + ".json")
        if a.check:
            log = load(output)
            data = log["cases"]
        else:
            cam = WideInspector(path, native=a.native) if a.camera == "wide" else Inspector(path)
            cache = a.cache / title
            cache.mkdir(exist_ok=True, parents=True)
            data = {}
            for i, (key, spec) in enumerate(tasks.items(), 1):
                source = (
                    a.maps
                    if a.scope == "district"
                    else a.field
                    if spec["task"]["tile"] in FIELD
                    else a.outer
                )
                dest = cache / (key + ".json")
                if a.resume and dest.exists():
                    row = load(dest)
                    if row["settings_sha"] != digest(settings) or row["task_sha"] != digest(spec):
                        raise ValueError("stale case " + key)
                else:
                    row = experiment(source, net, cam, key, spec, settings)
                    if row["opening"] != base["cases"][key]["opening"]:
                        raise ValueError("unmatched initial image or range return")
                    dest.write_text(dumps(row) + "\n")
                data[key] = row
                share = row["within_20m_road" if spec["group"] == "road" else "within_20m_water"]
                print(
                    i,
                    title,
                    key,
                    row["status"],
                    passed(row),
                    share,
                    row["safe"],
                    row["replans"],
                    row["wall_s"],
                    flush=True,
                )
        current = dict(settings=settings, cases=data, summary=results(tasks, data, settings))
        current["differences"] = paired(current, base)
        if a.check:
            if log != current:
                raise ValueError("stale online result")
        else:
            output.write_text(dumps(current) + "\n")
        show(title, current)
        if current["summary"]["unsafe"]:
            print("review motion failures", flush=True)


if __name__ == "__main__":
    main()
