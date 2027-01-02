"""Fly coordinate-free commands using calibrated image-space proposals.

A neutral scan is cached for speed. Its poses and RGB content must match
at every tick. Commands are issued in closed loop. After the first trigger
the original recording is inaccessible and both cameras render live again.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter

import numpy as np
from air_io import Source
from air_pairs import (
    KIT,
    OUT,
    ROOT,
    Request,
    digest,
    order_path,
    plans,
    read,
    root_for,
    settings,
    unpack,
)
from extended_audit import swept
from score_zurich import score
from water_study import trace

from bevflight.command import readout
from bevflight.paired import fly, launch, pilot_args
from bevflight.report import dumps
from bevflight.vision.paired_cues import MODES, THRESHOLD, PairedPilot
from bevflight.vision.pixel_head import Residual
from bevflight.vision.rig_pair import CROPS, body_lift, full_rig, to_body, to_world
from bevflight.vision.urban import Networks
from bevflight.zurich import INDEX


def measure(folder, key, source, pilot, order):
    """Open the dense simulator checks only after the last control update."""
    checks = []
    if not pilot.triggers:
        return checks
    first = pilot.triggers[0]
    cell = first["landmark"]["cell"]
    k = pilot.grid
    rows = pilot.confirmation
    if (
        len(rows) < 3
        or rows[-1]["time"] != first["time"]
        or rows[-1]["time"] - rows[0]["time"] > 5
    ):
        raise ValueError("incorrect tracking window")
    xyz = []
    for row in rows:
        t = int(row["time"])
        frame = source.index["frames"][t]
        state = unpack(frame["pose"])
        cams = full_rig(state)
        if t >= source.offset or row["cell"] != cell:
            raise ValueError("noncausal association")
        with np.load(folder / "reference" / key / frame["shutter"]) as truth:
            for pixel in row["observations"]:
                c = CROPS.index(pixel["camera"])
                u, v = pixel["pixel"]
                j, i = v // 5, u // 5
                d = pixel["optical_z"]
                frd = body_lift(state, cams[c], pixel["pixel"], d)
                world = to_world(state, frd)
                a, b = k.index(*world[:2])
                if (
                    c not in pilot.enabled
                    or u % 5 != 2
                    or v % 5 != 2
                    or b * k.width + a != cell
                    or not np.allclose(frd, pixel["body"], rtol=0, atol=1e-5)
                    or not np.allclose(world, pixel["world"], rtol=0, atol=1e-5)
                ):
                    raise ValueError("incorrect body lift")
                if pixel["box_index"] >= 0:
                    box = source.boxes[t][CROPS[c]][pixel["box_index"]]
                    tag, q, left, top, right, bottom = box
                    if not (
                        left <= u <= right
                        and top <= v <= bottom
                        and q == pixel["conf"]
                        and pixel["word"] == source.settings["prompts"][tag]
                        and pixel["word"] in source.settings["grouping"][order.cue.name.lower()]
                    ):
                        raise ValueError("detector did not return this word and box")
                xyz.append(world)
                z = float(truth["z"][c, j, i])
                kind = int(truth["kind"][c, j, i])
                ref = cams[c].unproject(pixel["pixel"], z) if z else None
                checks.append(
                    dict(
                        time=t,
                        camera=CROPS[c],
                        u=u,
                        v=v,
                        supported=pixel["box_weight"] >= THRESHOLD,
                        exact_class=bool(z > 0 and kind == order.cue),
                        reference_class=int(INDEX[kind]) if z else 6,
                        anchor=i % 8 == 4 and j % 8 == 4,
                        z=z,
                        error_m=float(np.linalg.norm(ref - world)) if z else None,
                        estimate_error_m=float(np.linalg.norm(ref - first["landmark"]["point"]))
                        if z
                        else None,
                    )
                )
    # Validate both duplicate suppression and the 3-D consistency constraint.
    position = np.asarray([r["pose"]["position"][:2] for r in rows])
    distances = np.linalg.norm(position[:, None] - position, axis=2)
    xyz = np.array(xyz)
    if distances[np.triu_indices(len(rows), 1)].min() < 3.0 - 1.0e-8 or (
        np.linalg.norm(xyz[:, None] - xyz, axis=2).max() > 5.0 + 1.0e-6
    ):
        raise ValueError("correlated poses or inconsistent points")
    candidate = first["landmark"]
    if not np.allclose(to_body(state, candidate["point"]), candidate["body"], atol=1.0e-6, rtol=0):
        raise ValueError("uncompensated target")
    return checks


def verdict(row):
    m = row["flight"]
    if (
        not m["safe"]
        or not m["collision_free"]
        or m["min_gap_m"] <= 0
        or m["seam_max_jump"] > 1.0e-4
        or row["swept_contact"]
        or row["fence"]
    ):
        return "safety"
    if row["absent"]:
        if row["recognized"]:
            return "false_turn"
        return (
            "pass"
            if row["status"] == "search_exhausted" and m["final_speed_mps"] <= 0.65
            else "stop"
        )
    if not row["recognized"]:
        return "unconfirmed"
    if row["reference_distance_m"] is None or row["reference_distance_m"] > 10.0:
        return "wrong_cell"
    if not row["followed"]:
        return "motion"
    return "pass"


def run(a, net, head, key, spec, folder, path):
    source = Source(folder, key, spec)
    request = Request.from_json(spec)
    scene = launch(root_for(a, spec), key, request)
    pilot = PairedPilot(
        *pilot_args(scene, request), model=net, detector=source.predict, mode=a.mode, head=head
    )
    sim = fly(scene, request, net, pilot, source=source)
    if sim.chart_digest is not None:
        raise ValueError("unexpected map assistance")
    measurements = measure(folder, key, source, pilot, request.order)
    row = readout(sim, request)
    fences = scene.mission.geofences(scene.grid)
    xyz = np.array([tick.state.position for tick in sim.ticks])
    gap, forbidden, n = swept(scene.grid, scene.top, fences, xyz, scene.limits.radius)
    # Keep all ticks and the discarded candidates in the downloadable trace.
    record = trace(sim)
    record["evidence"] = pilot.confirmation if pilot.triggers else []
    record["guard"] = pilot.trace
    record["measurements"] = measurements
    record["motion"] = [
        [
            round(t.time, 4),
            *np.round(t.acceleration, 6),
            float(t.clearance),
            t.state.pitch,
            t.state.roll,
        ]
        for t in sim.ticks
    ]
    record["rgb"] = [r["rgb"] for r in source.index["frames"][: source.offset]]
    path.write_bytes(gzip.compress(dumps(record, compact=True).encode(), compresslevel=4, mtime=0))
    row.update(
        key=key,
        mode=a.mode,
        design=a.design,
        absent="_absent-" in key,
        track=digest(path),
        frames=source.offset,
        flight=score(sim, "fixed", request.route()),
        end=xyz[-1].tolist(),
        swept_checks=n,
        swept_contact=bool((gap <= 0).any()),
        fence=bool(forbidden.any()),
        checks=measurements,
    )
    row["verdict"] = verdict(row)
    return json.loads(dumps(row))


def verify(row, key, spec, a, path=None):
    strict = a.mode in ("pair", "repeat", "front", "down")
    q = Request.from_json(spec)
    if (
        row["key"] != key
        or row["mode"] != a.mode
        or row["design"] != a.design
        or row["request"] != spec
        or row["order"] != q.order.as_dict()
        or row["absent"] != ("_absent-" in key)
        or row["verdict"] != verdict(row)
        or row["status"] != row["flight"]["status"]
        or row["swept_checks"] <= 0
    ):
        raise ValueError("command replay mismatch")
    triggered = bool(row["legs"])
    measures = row["checks"]
    if triggered != row["recognized"] or triggered != bool(measures):
        raise ValueError("missing cue proof")
    if triggered:
        stamps = {q["time"] for q in measures}
        boxes = {q["time"] for q in measures if q["supported"]}
        if (
            len(stamps) < 3
            or max(stamps) - min(stamps) > 5
            or max(stamps) != row["frames"] - 1
            or (strict and not boxes)
            or (a.mode == "repeat" and len(boxes) < 3)
            or (a.mode == "dense" and boxes)
            or (a.mode in CROPS and any(q["camera"] != a.mode for q in measures))
        ):
            raise ValueError("wrong acceptance rule")
        ok = (
            row["status"] == "arrived"
            and row["reference_distance_m"] is not None
            and row["reference_distance_m"] <= 10
            and len(row["legs"]) == len(q.order.legs)
        )
        for leg, want in zip(row["legs"], q.order.legs, strict=False):
            if leg["metres"] != want.metres or leg["turn"] != (
                "right" if want.turn < 0 else "left"
            ):
                raise ValueError("command was changed")
            ok &= (
                0.8 <= leg["along_m"] / want.metres <= 1.2
                and leg["error_deg"] <= 20
                and leg["aligned_s"] >= 1
            )
        if bool(ok) != row["followed"]:
            raise ValueError("displacement audit mismatch")
    if path is None:
        return
    if digest(path) != row["track"]:
        raise ValueError("flight trace changed")
    rec = json.loads(gzip.decompress(path.read_bytes()))
    if (
        rec["measurements"] != measures
        or len(rec["rgb"]) != row["frames"]
        or len(rec["guard"]) != row["frames"]
        or len(rec["track"]) != len(rec["motion"])
        or np.linalg.norm(np.subtract(rec["track"][-1][1:4], row["end"])) > 0.0001
    ):
        raise ValueError("trace/summary mismatch")


def signature(a, cases):
    code = [
        "src/bevflight/" + p + ".py"
        for p in (
            "paired",
            "instructions",
            "command",
            "vision/rig_pair",
            "vision/paired_cues",
            "vision/ground_pair",
            "vision/consensus3d",
            "vision/pixel_head",
            "simulation",
        )
    ]
    files = [ROOT / p for p in code] + [
        ROOT / "tools" / (p + ".py")
        for p in (
            "pair_flights",
            "pair_boxes",
            "air_io",
            "air_pairs",
            "score_zurich",
            "extended_audit",
        )
    ]
    files.extend((KIT / "compact").glob("*.onnx"))
    if a.design != "compact":
        files.extend([KIT / "paired" / a.design / name for name in ("head.onnx", "model.json")])
    return dict(
        split=a.split,
        mode=a.mode,
        design=a.design,
        source=hashlib.sha256(dumps(cases, compact=True).encode()).hexdigest(),
        files={str(k.relative_to(ROOT)): digest(k) for k in sorted(files)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--split", choices=("pilot", "review"), required=True)
    p.add_argument("--design", choices=("compact", "range", "attention", "image"), required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    folder = order_path(a.storage, a.split)
    sub = a.design + "-" + a.mode
    logs = folder / "flights" / sub
    report = OUT / a.split / (sub + ".json")
    cases = plans(a.split)
    sig = signature(a, cases)
    if a.split == "review":
        from pair_protocol import frozen

        frozen(a, cases, sig)
    net = head = None
    if not a.check:
        logs.mkdir(exist_ok=True, parents=True)
        net = Networks(KIT / "compact")
        if a.design != "compact":
            head = Residual(KIT / "paired" / a.design / "head.onnx")
    rows = {}
    past = read(report) if a.check else None
    for i, key in enumerate(a.only or cases, 1):
        spec = cases[key]
        path = logs / (key + ".gz")
        file = path.with_suffix(".json")
        if a.check:
            row = past["rows"][key]
        elif a.resume and file.exists() and path.exists() and read(file)["method"] == sig:
            row = read(file)["row"]
        else:
            row = run(a, net, head, key, spec, folder, path)
            file.write_text(dumps(dict(method=sig, row=row)) + "\n")
        verify(row, key, spec, a, path if a.verify else None)
        rows[key] = row
        print(sub, i, key, row["verdict"], row["frames"], row["status"], flush=True)
    if a.only:
        return
    summary = dict(
        method=sig,
        n=len(rows),
        reasons=dict(Counter(x["verdict"] for x in rows.values())),
        contacts=sum(x["swept_contact"] for x in rows.values()),
        fences=sum(x["fence"] for x in rows.values()),
        rows=rows,
    )
    if a.check:
        if past != summary:
            raise ValueError("summary corrupted")
    else:
        report.parent.mkdir(exist_ok=True, parents=True)
        report.write_text(dumps(summary) + "\n")
    print(sub, summary["reasons"], summary["contacts"], summary["fences"])


if __name__ == "__main__":
    main()
