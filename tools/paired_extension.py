"""Supplement the registered historical comparisons. Never change the main ranking.

Two predeclared ablations on the same 144 test launches. We choose between
identical-size students using their original three development tiles only.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from air_pairs import KIT, OUT, ROOT, digest, order_path, plans, read, root_for, settings
from pair_flights import verify
from pair_protocol import LOCK as FIRST
from pair_protocol import frozen
from pair_scores import summary
from transfer_paired import pick, trial, write

from bevflight.report import dumps
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks

SPLIT = "review"
HERE = OUT / SPLIT


def designs(part):
    best = frozen()
    if part == "ranking":
        return [("ranked-" + best, m) for m in ("pair", "hybrid")]
    _, extra, _ = pick()
    return [(new, mode) for new in (extra, "ranked-" + extra) for mode in ("pair", "hybrid")] + [
        ("ranked-" + extra, m) for m in ("front", "down", "dense")
    ]


def recipe(part):
    entries = designs(part)
    files = [
        FIRST,
        Path(__file__).resolve(),
        ROOT / "tools/transfer_paired.py",
        ROOT / "src/bevflight/vision/precision.py",
        ROOT / "src/bevflight/vision/square_head.py",
    ]
    if part == "square":
        for mode in ("pupil", "native", "small"):
            files += [
                OUT / "square" / (mode + ".json"),
                KIT / "paired" / ("square-" + mode) / "head.onnx",
                KIT / "paired" / ("square-" + mode) / "model.json",
            ]
        files.extend(
            ROOT / "tools" / (f + ".py") for f in ("square_teacher", "square_model", "fit_square")
        )
    return dict(
        scope="Supplementary matched ablation on the historical review set. Not a new test set.",
        endpoints="Identical to reports/paired/protocol.json. No map prior.",
        ranking="With rough or calibrated range confidence. Same proof and safety thresholds.",
        development=pick()[-1] if part == "square" else {},
        files={str(f.relative_to(ROOT)): digest(f) for f in files},
        arms=[s + "-" + m for s, m in entries],
    )


def locked(part, seal=False):
    f = OUT / (part + "-protocol.json")
    current = recipe(part)
    if seal:
        with f.open("x") as dest:
            dest.write(
                dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=current)) + "\n"
            )
    if read(f)["recipe"] != current:
        raise ValueError("registered comparison changed")
    return digest(f)


def compare(tasks, check):
    old, extra, _ = pick()
    methods = [old + "-" + m for m in ("pair", "hybrid")]
    methods += [s + "-" + m for p in ("ranking", "square") for s, m in designs(p)]
    pairs = [
        (s + "-" + m, t + "-" + m)
        for s, t in (
            (old, "ranked-" + old),
            (old, extra),
            (extra, "ranked-" + extra),
            ("ranked-" + old, "ranked-" + extra),
        )
        for m in ("pair", "hybrid")
    ]
    prefix = "ranked-" + extra + "-"
    pairs += [
        (prefix + m, prefix + t)
        for m, t in (("front", "pair"), ("down", "pair"), ("pair", "hybrid"), ("dense", "hybrid"))
    ]
    protocols = {s: locked(s) for s in ("ranking", "square")}
    # Reuse the original verdict, sensitivity, safety, and paired-change code.
    folder = HERE / "supplements"
    folder.mkdir(exist_ok=True, parents=True)

    # The summary reader uses the same path for inputs and outputs.
    class Results:
        def __truediv__(self, name):
            return (folder if name.startswith("comparison.") else HERE) / name

    summary(Results(), methods, tasks, pairs, protocols, check)


def run(a, tasks, version):
    if (a.design, a.mode) not in designs(a.part):
        raise ValueError("unlisted method")
    folder = order_path(a.storage, SPLIT)
    subject = a.design + "-" + a.mode
    log = folder / "flights" / subject
    log.mkdir(exist_ok=True, parents=True)
    file = HERE / (subject + ".json")
    file.parent.mkdir(exist_ok=True, parents=True)
    past = read(file) if a.check else None
    net = head = None
    if not a.check:
        net = Networks(KIT / "compact")
        head = load(KIT / "paired" / a.design.removeprefix("ranked-") / "head.onnx")
    records = {}
    for i, (k, spec) in enumerate(tasks.items(), 1):
        a.maps = root_for(a, spec)
        path = log / (k + ".gz")
        entry = path.with_suffix(".json")
        stamp = dict(
            protocol=version,
            method=subject,
            images=digest(folder / "index" / (k + ".json")),
            detector=digest(folder / "boxes-mps" / (k + ".json")),
        )
        if a.check:
            row = past["rows"][k]
        elif a.resume and path.exists() and entry.exists() and read(entry)["stamp"] == stamp:
            row = read(entry)["row"]
        else:
            row = trial(a, folder, k, spec, net, head, path)
            write(entry, dict(stamp=stamp, row=row), False)
        verify(row, k, spec, a, path if a.verify else None)
        if read(entry) != dict(stamp=stamp, row=row):
            raise ValueError("flight changed")
        records[k] = row
        print(subject, i, k, row["verdict"], row["frames"], row["status"], flush=True)
    data = dict(
        protocol=version,
        method=subject,
        n=len(records),
        rows=records,
        reasons=Counter(r["verdict"] for r in records.values()),
        contacts=sum(r["swept_contact"] for r in records.values()),
        fences=sum(r["fence"] for r in records.values()),
    )
    write(file, data, a.check)
    print(subject, data["reasons"], data["contacts"], data["fences"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--part", choices=("ranking", "square"), default="ranking")
    p.add_argument("--seal", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--design")
    p.add_argument("--mode")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    version = locked(a.part, a.seal)
    if a.compare:
        compare(plans(SPLIT), a.check)
    elif a.design:
        run(a, plans(SPLIT), version)
    else:
        print(version, designs(a.part))
