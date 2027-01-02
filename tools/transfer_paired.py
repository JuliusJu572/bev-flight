"""Reflight of the calibrated two-camera task on unseen Zürich ground.

Every prompt starts from a unique location. A detector sees the live
rendering at that pose, never a preflight chart. An exact-content cache
is used for repeatable detector comparisons on the common initial track.
All steps following recognition are rendered online under closed-loop control.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, ROOT, Request, digest, order_path, read, tag
from air_pairs import verify as verify_packet
from extended_audit import swept
from pair_flights import measure, verdict, verify
from pair_protocol import choose
from pair_scores import summary
from score_zurich import score
from transfer_area import AREA, KEYS, REPORT
from transfer_prompts import COMMANDS, GROUPS
from water_study import trace

from bevflight.command import readout
from bevflight.paired import acquire, fly, launch, pilot_args
from bevflight.report import dumps
from bevflight.vision.paired_cues import PairedPilot
from bevflight.vision.precision import configure
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks

OUT = REPORT / "onboard"
CAPTURE = OUT / "capture.json"


def draw():
    source = read(COMMANDS)
    counts = Counter(k.rsplit("-", 1)[0] for k in source)
    if counts != {group: 24 for group in GROUPS} or not all(
        item["tile"] in AREA for item in source.values()
    ):
        raise ValueError("unexpected panel")
    return {"new_" + k: q for k, q in source.items()}


def pick():
    """Portable ONNX students only. No review or transfer trajectories enter selection."""
    best, _ = choose()
    table = {}
    for name in ("pupil", "native"):
        p = read(ROOT / "reports/paired/square" / (name + ".json"))
        info = p["model"]
        i = info["chosen"] - 1
        record = p["history"][i]
        if info["teacher_input_at_inference"] or info["export"]["sha256"] != digest(
            KIT / "paired" / ("square-" + name) / "head.onnx"
        ):
            raise ValueError("invalid student")
        table["square-" + name] = float(record["score"])
    extra = max(table, key=table.get)
    return best, extra, table


def arms():
    best, extra, _ = pick()
    return [
        ("compact", "pair"),
        (best, "pair"),
        (best, "hybrid"),
        (extra, "pair"),
        (extra, "hybrid"),
        ("ranked-" + extra, "front"),
        ("ranked-" + extra, "down"),
        ("ranked-" + extra, "pair"),
        ("ranked-" + extra, "hybrid"),
        ("ranked-" + extra, "dense"),
    ]


def contrast():
    best, extra, _ = pick()
    rank = "ranked-" + extra + "-"
    return [
        ("compact-pair", best + "-pair"),
        (best + "-pair", extra + "-pair"),
        (best + "-hybrid", extra + "-hybrid"),
        (extra + "-pair", rank + "pair"),
        (extra + "-hybrid", rank + "hybrid"),
        (rank + "front", rank + "pair"),
        (rank + "down", rank + "pair"),
        (rank + "pair", rank + "hybrid"),
        (rank + "dense", rank + "hybrid"),
    ]


def record_one(root, net, key, spec, folder, path, split="transfer"):
    req = Request.from_json(spec)
    scene = launch(root, key, req)
    store = folder / "input" / key
    ref = folder / "reference" / key
    for dest in (store, ref):
        dest.mkdir(exist_ok=True, parents=True)
    exposures = []

    def capture(state, t):
        name = f"{len(exposures):04d}.npz"

        def receive(z, kind):
            np.savez(ref / name, z=z, kind=kind)

        pkt = acquire(scene, state, req.seed + round(t * 1000), req.perturb, audit=receive)
        np.savez(store / name, **vars(pkt))
        exposures.append(
            dict(
                t=t,
                pose=asdict(state),
                shutter=name,
                rgb=tag(pkt),
                input=digest(store / name),
                audit=digest(ref / name),
            )
        )
        return pkt

    scan = fly(scene, req, net, source=capture)
    if scan.chart_digest is not None:
        raise ValueError("illegal prior in neutral flight")
    data = dict(
        key=key,
        spec=spec,
        grid=asdict(scene.grid),
        split=split,
        recorded_status=scan.status,
        frames=exposures,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dumps(data) + "\n")
    tmp.replace(path)
    return data


def write(path, value, check):
    if check:
        if read(path) != json.loads(dumps(value)):
            raise ValueError("different report " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(dumps(value) + "\n")


def scan(a, tasks, version):
    folder = order_path(a.storage, "transfer")
    index = folder / "index"
    index.mkdir(exist_ok=True, parents=True)
    write(folder / "requests.json", tasks, a.check)
    net = None if a.check else Networks(KIT / "compact")
    rows = {}
    n = 0
    for i, (key, spec) in enumerate(tasks.items(), 1):
        path = index / (key + ".json")
        if a.check or (a.resume and path.is_file()):
            card = read(path)
        else:
            card = record_one(a.maps, net, key, spec, folder, path)
        verify_packet(card, key, spec, folder, a.verify)
        if card["split"] != "transfer":
            raise ValueError("unexpected capture split")
        size = len(card["frames"])
        n += size
        rows[key] = dict(status=card["recorded_status"], frames=size, index=digest(path))
        print("transfer", i, key, size, n, card["recorded_status"], flush=True)
    write(CAPTURE, dict(protocol=version, pairs=n, tasks=rows), a.check)


def trial(a, folder, key, spec, net, head, file):
    req = Request.from_json(spec)
    source = Source(folder, key, spec)
    scene = launch(a.maps, key, req)
    recognizer = PairedPilot(
        *pilot_args(scene, req), model=net, head=head, detector=source.predict, mode=a.mode
    )
    if a.design.startswith("ranked-"):
        configure(recognizer)
    flight = fly(scene, req, net, recognizer, source=source)
    if flight.chart_digest is not None:
        raise ValueError("semantic prior forbidden")
    sampled = measure(folder, key, source, recognizer, req.order)
    data = readout(flight, req)
    actual = np.asarray([tick.state.position for tick in flight.ticks])
    gap, banned, n = swept(
        scene.grid, scene.top, scene.mission.geofences(scene.grid), actual, scene.limits.radius
    )
    log = trace(flight)
    log.update(
        evidence=recognizer.confirmation if recognizer.triggers else [],
        guard=recognizer.trace,
        measurements=sampled,
        motion=[
            [round(t.time, 4), *t.acceleration, t.clearance, t.state.pitch, t.state.roll]
            for t in flight.ticks
        ],
        rgb=[v["rgb"] for v in source.index["frames"][: source.offset]],
        footprint_gap=gap.tolist(),
        fence_time=np.flatnonzero(banned).tolist(),
        boxes=[source.boxes[i]["rgb"] for i in range(source.offset)],
    )
    file.write_bytes(gzip.compress(dumps(log, compact=True).encode(), mtime=0, compresslevel=4))
    data.update(
        key=key,
        design=a.design,
        mode=a.mode,
        absent="_absent-" in key,
        track=digest(file),
        frames=source.offset,
        flight=score(flight, "fixed", req.route()),
        end=actual[-1].tolist(),
        swept_checks=n,
        swept_contact=bool((gap <= 0).any()),
        fence=bool(banned.any()),
        checks=sampled,
    )
    data["verdict"] = verdict(data)
    return json.loads(dumps(data))


def run(a, tasks, version):
    if (a.design, a.mode) not in arms():
        raise ValueError("unregistered flight")
    subject = a.design + "-" + a.mode
    camera = a.design.removeprefix("ranked-")
    folder = order_path(a.storage, "transfer")
    flight_path = folder / "flights" / subject
    report = OUT / (subject + ".json")
    flight_path.mkdir(exist_ok=True, parents=True)
    old = read(report) if a.check else None
    capture = read(CAPTURE)
    if capture["protocol"] != version:
        raise ValueError("wrong camera version")
    head = None
    net = None if a.check else Networks(KIT / "compact")
    if not a.check and camera != "compact":
        head = load(KIT / "paired" / camera / "head.onnx")
    records = {}
    for i, (key, spec) in enumerate(tasks.items(), 1):
        path = flight_path / (key + ".gz")
        file = path.with_suffix(".json")
        if digest(folder / "index" / (key + ".json")) != capture["tasks"][key]["index"]:
            raise ValueError("changed shutter table")
        stamp = dict(
            method=subject,
            protocol=version,
            capture=digest(CAPTURE),
            detector=digest(folder / "boxes-mps" / (key + ".json")),
        )
        if a.check:
            entry = old["rows"][key]
        elif a.resume and file.exists() and path.exists() and read(file)["stamp"] == stamp:
            entry = read(file)["row"]
        else:
            entry = trial(a, folder, key, spec, net, head, path)
            write(file, dict(stamp=stamp, row=entry), False)
        verify(entry, key, spec, a, path if a.verify else None)
        if read(file) != {"stamp": stamp, "row": entry}:
            raise ValueError("inconsistent archived trial")
        records[key] = entry
        print(subject, i, key, entry["verdict"], entry["frames"], entry["status"], flush=True)
    data = dict(
        protocol=version,
        method=subject,
        n=len(records),
        rows=records,
        reasons=Counter(r["verdict"] for r in records.values()),
        contacts=sum(r["swept_contact"] for r in records.values()),
        fences=sum(r["fence"] for r in records.values()),
    )
    write(report, data, a.check)
    print(subject, data["reasons"], data["contacts"], data["fences"])


def main():
    from transfer_lock import LOCK, frozen

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--stage", choices=("scan", "fly", "compare"), required=True)
    p.add_argument("--design")
    p.add_argument("--mode")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    frozen()
    version = digest(LOCK)
    cases = draw()
    if len(KEYS) != 24:
        raise ValueError("wrong scope")
    if a.stage == "scan":
        scan(a, cases, version)
    elif a.stage == "fly":
        run(a, cases, version)
    else:
        methods = [d + "-" + m for d, m in arms()]
        summary(OUT, methods, cases, contrast(), version, a.check)


if __name__ == "__main__":
    main()
