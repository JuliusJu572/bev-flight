"""Paired river, lake and pool commands on the actual sensor plane.

'word' requires at least one box for the exact detector noun. 'visual'
fuses the compact water classifier with broad water boxes. 'assisted'
adds a separately tagged type prior. The active-inspection comparison
uses a different gimballed camera and is never counted as YOLO. All variants
change only one noun between the positive and the negative of a pair.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from air_io import Source
from air_pairs import KIT, OUT, ROOT, digest, order_path, read, root_for, settings, unpack
from extended_audit import swept
from hydrography import grids as original
from pair_flights import measure, verdict, verify
from pair_protocol import approved
from pair_protocol import frozen as original_lock
from score_zurich import score
from shore_pairs import run as gimbal
from transfer_alignment import atlas
from transfer_area import REPORT
from transfer_paired import pick, write
from transfer_reference import grids as unseen
from water_shutters import PANELS, order
from water_study import SIDES, evaluate, inspect, trace

from bevflight.basin import BasinInspector
from bevflight.model import Land
from bevflight.paired import launch
from bevflight.report import dumps
from bevflight.surface_flight import run as run_surface
from bevflight.survey_cli import assess
from bevflight.vision.named_water import WORDS
from bevflight.vision.paired_cues import THRESHOLD
from bevflight.vision.rig_pair import CROPS, full_rig
from bevflight.vision.square_head import load
from bevflight.vision.typed_cues import TypeGuide
from bevflight.vision.urban import Networks
from bevflight.water import TYPES, WaterOrder
from bevflight.water_cli import grade, reader

REG = OUT / "water/protocol.json"
ARMS = ("word", "visual", "assisted", "temporal", "aligned")
TEMPORAL = ("temporal", "aligned")
ASSISTED = ("assisted", "aligned")
READERS = ("natural", "balanced", "targeted")
COLUMNS = KIT / "paired/columns-five/columns.onnx"
DATE = "transfer"
PRIOR = "context"
GIMBAL = "inspection"


def selection():
    original_lock()
    _, depth, _ = pick()
    values = {}
    for k in READERS:
        r = read(OUT / ("water/names-" + k + ".json"))
        info = r["model"]
        if digest(KIT / "paired" / ("names-" + k) / "names.onnx") != info["export"]["sha256"]:
            raise ValueError("changed subtype classifier")
        summary = r["history"][info["chosen"] - 1]
        if summary["score"] != max(s["score"] for s in r["history"]):
            raise ValueError("incorrect development selection")
        values[k] = summary["score"]
    return dict(depth=depth, names="names-" + max(values, key=values.get), scores=values)


def recipe():
    sources = [
        Path(__file__).resolve(),
        OUT / "protocol.json",
        OUT / "square-protocol.json",
        *(p for k, p in PANELS.items() if k != DATE),
    ]
    sources.extend(
        OUT / "water" / (s + ".json")
        for s in ("training", "focused", *("names-" + k for k in READERS))
    )
    sources.extend(
        ROOT / "tools" / (s + ".py")
        for s in (
            "water_shutters",
            "water_study",
            "train_surface_names",
            "name_model",
            "reflight_cache",
            "rare_names",
            "surface_targets",
            "focus_shards",
            "transfer_alignment",
            "transfer_paired",
            "shore_pairs",
        )
    )
    sources.extend(
        ROOT / "src/bevflight" / (s + ".py")
        for s in (
            "vision/named_water",
            "vision/rig_columns",
            "vision/rig_fusion",
            "vision/surface_fusion",
            "surface_flight",
            "water",
            "water_cli",
            "survey_cli",
            "vision/typed_cues",
            "vision/precision",
        )
    )
    sources.extend([COLUMNS, COLUMNS.with_name("model.json"), OUT / "columns/five.json"])
    for k in READERS:
        sources.append(KIT / "paired" / ("names-" + k) / "names.onnx")
    sources.append(KIT / "alignment" / PRIOR / "maps/tiles.json")
    return dict(
        arms=list(ARMS),
        prompts="Two existing 72-pair development panels. Geographic transfer evaluated separately.",
        image_input="Same two rigid synchronized cameras. Cache keyed on exposure, pose and actual RGB.",
        chosen=selection(),
        prior={"method": PRIOR, "only_in": list(ASSISTED)},
        temporal={
            "design": "Separate calibrated posterior on five world-aligned column observations",
            "only_in": list(TEMPORAL),
        },
        criterion="Both correct turn within 10 m of requested type and safe stop on a one-noun foil. Keep the original generic class score. No unsafe flights. Each family must exceed 90%.",
        diagnostic="At least three and at least 2/3 of supporting poses have a ray within 5 m of the fused XYZ whose first-hit class and named subtype match.",
        files={str(q.relative_to(ROOT)): digest(q) for q in sorted(sources)},
    )


def sealed(create=False):
    if create:
        with REG.open("x") as f:
            f.write(
                dumps(dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe())) + "\n"
            )
    value = read(REG)["recipe"]
    if value != recipe():
        raise ValueError("water comparison changed")
    return value["chosen"]


def identify(source, dense, key, checks, cue, ref):
    """Audit named first hits only after the command has finished."""
    out = []
    for hit in checks:
        t = int(hit["time"])
        frame = source.index["frames"][t]
        j = CROPS.index(hit["camera"])
        cam = full_rig(unpack(frame["pose"]))[j]
        u, v = hit["u"], hit["v"]
        with np.load(dense / key / frame["shutter"], allow_pickle=False) as raw:
            z = float(raw["z"][j, v // 5, u // 5])
            actual = int(raw["kind"][j, v // 5, u // 5])
        if abs(z - hit["z"]) > 1e-6 or (z > 0 and actual == Land.WATER) != hit["exact_class"]:
            raise ValueError("inconsistent surface check")
        name = 0
        if z > 0 and actual == Land.WATER:
            x, y, _ = cam.unproject((u, v), z)
            if 0 <= x < 1000 and 0 <= y < 1000:
                name = int(ref[int(y // 5), int(x // 5)])
        out.append(
            dict(hit, subtype=name, exact_class=bool(z > 0 and name == TYPES.index(cue) + 1))
        )
    return out


def flight(a, source_dir, root, key, side, raw, spec, net, head, names, prior, track, stamp, ref):
    request = WaterOrder.from_json(raw)
    req = request.request
    label = a.panel + ("_absent-" if side == "foil" else "_") + key
    src = Source(source_dir, key, spec)
    scene = launch(root, label, req)
    sim = run_surface(
        scene,
        req,
        net,
        src.predict,
        head=head,
        noun=request.kind,
        names=names,
        prior=prior,
        source=src,
        columns=COLUMNS if a.arm in TEMPORAL else None,
        native=True,
    )
    pilot = sim.search
    if sim.chart_digest != (prior.digest if prior is not None else None):
        raise ValueError("mislabelled map assistance")
    row = assess(sim, req)
    points = np.array([t.state.position for t in sim.ticks])
    gap, forbidden, columns = swept(
        scene.grid, scene.top, scene.mission.geofences(scene.grid), points, scene.limits.radius
    )
    checks = measure(source_dir, key, src, pilot, req.order)
    typed = identify(src, source_dir / "reference", key, checks, request.kind, ref)
    rec = trace(sim)
    rec.update(
        evidence=pilot.confirmation if pilot.triggers else [],
        measurements=checks,
        subtypes=typed,
        guard=pilot.trace,
        motion=[
            [t.time, *t.acceleration, t.clearance, t.state.pitch, t.state.roll] for t in sim.ticks
        ],
        rgb=[q["rgb"] for q in src.boxes[: src.offset]],
        footprint_gap=gap.tolist(),
        fence_time=np.flatnonzero(forbidden).tolist(),
    )
    track.write_bytes(gzip.compress(dumps(rec, compact=True).encode(), mtime=0, compresslevel=4))
    row.update(
        key=label,
        source=key,
        design=a.arm,
        mode=pilot.mode,
        stamp=stamp,
        original=raw,
        kind=request.kind,
        absent=side == "foil",
        track=digest(track),
        frames=src.offset,
        flight=score(sim, "fixed", req.route()),
        end=points[-1].tolist(),
        swept_checks=columns,
        swept_contact=bool((gap <= 0).any()),
        fence=bool(forbidden.any()),
        checks=checks,
        typed=typed,
        exact_word=any(
            o["word"] == WORDS[request.kind] and o["box_weight"] >= THRESHOLD
            for v in rec["evidence"]
            for o in v["observations"]
        ),
        supported=any(q["supported"] for q in checks),
    )
    row["metrics"] = {
        k: row["flight"][k]
        for k in ("distance_m", "time_s", "safe", "collision_free", "min_gap_m", "replans")
    }
    row["verdict"] = verdict(row)
    row["safe"] = bool(row["safe"] and row["verdict"] != "safety")
    row.update(grade(request, row, ref, absent=side == "foil"))
    row["strict"] = bool(row["passed"] and (side == "foil" or approved(typed)))
    return json.loads(dumps(row))


def audit(a, row, key, side, raw, spec, stamp, ref, track):
    request = WaterOrder.from_json(raw)
    label = a.panel + ("_absent-" if side == "foil" else "_") + key
    mode = "pair" if a.arm == "word" else "hybrid"
    verify(row, label, spec, SimpleNamespace(mode=mode, design=a.arm), track)
    verdicts = grade(request, row, ref, absent=side == "foil")
    if (
        any(row[k] != v for k, v in verdicts.items())
        or row["original"] != raw
        or row["kind"] != request.kind
        or row["source"] != key
        or row["stamp"] != stamp
        or row["chart_sha256"] != stamp["guide"]
        or row["safe"]
        != bool(
            row["flight"]["safe"]
            and not row["swept_contact"]
            and not row["fence"]
            and row["seam_max_jump"] <= 1e-4
        )
        or row["strict"] != bool(row["passed"] and (side == "foil" or approved(row["typed"])))
        or (a.arm == "word" and row["recognized"] != row["exact_word"])
    ):
        raise ValueError("mismatched noun or controller")
    if track:
        rec = json.loads(gzip.decompress(track.read_bytes()))
        proof = rec["evidence"]
        if (
            rec["subtypes"] != row["typed"]
            or bool(proof) != row["recognized"]
            or len(rec["footprint_gap"]) != len(rec["motion"])
        ):
            raise ValueError("missing named evidence")
        if any((t.get("history") == 5) != (a.arm in TEMPORAL) for t in rec["guard"]):
            raise ValueError("unexpected temporal model")
        for exposure in proof:
            if a.arm == "word":
                continue
            if (
                exposure["noun"] != request.kind
                or (exposure["type_prior"] is not None) != (a.arm in ASSISTED)
                or any(abs(sum(v["surface"]) - 1) > 1e-5 for v in exposure["observations"])
            ):
                raise ValueError("unexpected semantic inputs")


def batch(a, version, chosen):
    held = a.panel == DATE
    camera = a.arm != GIMBAL
    src = order_path(a.storage, "water-" + a.panel)
    records = read(PANELS[a.panel])
    out = REPORT / "water" if held else OUT / "water"
    report = out / (a.panel + "-" + a.arm + ".json")
    old = read(report) if a.check else None
    log = src / "flights" / a.arm
    if not a.check:
        log.mkdir(parents=True, exist_ok=True)
    ground = unseen() if held else original()
    guide = (
        atlas("transfer" if held else "review", PRIOR) if a.arm in (*ASSISTED, GIMBAL) else None
    )
    if camera:
        shots = OUT / "water" / (a.panel + "-captures.json")
        seals = read(shots)
        if seals["tasks"] != digest(PANELS[a.panel]):
            raise ValueError("changed scan request")
    if not a.check:
        net = Networks(KIT / "compact")
        if camera:
            graph = KIT / "paired" / chosen["depth"] / "head.onnx"
            head = load(graph)
            names = KIT / "paired" / chosen["names"] / "names.onnx" if a.arm != "word" else None
            if a.reuse:
                from reflight_cache import share, surface_session

                share(head, graph, src / "reused")
                if names is not None:
                    names = surface_session(names, src / "reused")
        else:
            eyes = (reader(KIT, "focused"), BasinInspector(KIT))
    pairs = {}
    for i, (k, input_pair) in enumerate(records.items(), 1):
        if set(input_pair) != set(SIDES):
            raise ValueError("unpaired trials")
        spec = order(input_pair)
        root = a.maps if held else root_for(a, spec)
        common = dict(version=version, panel=a.panel, arm=a.arm, selection=chosen)
        if camera:
            source = seals["records"][k]["index"]
            if digest(src / "index" / (k + ".json")) != source:
                raise ValueError("different captures")
            common.update(shutter=source, detector=digest(src / "boxes-mps" / (k + ".json")))
        for side in SIDES:
            raw = input_pair[side]
            kind = WaterOrder.from_json(raw).kind
            prior = TypeGuide(guide, kind) if guide else None
            stamp = dict(common, guide=prior.digest if prior is not None else None)
            path = log / (k + "-" + side + ".gz")
            entry = path.with_suffix(".json")
            ref = ground[spec["tile"]]
            if a.check:
                row = old["pairs"][k][side]
            elif a.resume and path.is_file() and entry.is_file():
                row = read(entry)
            else:
                if camera:
                    row = flight(
                        a, src, root, k, side, raw, spec, net, head, names, prior, path, stamp, ref
                    )
                else:
                    row = gimbal(root, raw, net, eyes, guide, a.arm, path)
                    row.update(stamp=stamp)
                    row.update(inspect(row, raw, a.arm, side, ground, path))
                write(entry, row, False)
            file = path if a.verify else None
            if camera:
                audit(a, row, k, side, raw, spec, stamp, ref, file)
            else:
                outcome = inspect(row, raw, a.arm, side, ground, file)
                if (
                    any(row[k] != v for k, v in outcome.items())
                    or row["stamp"] != stamp
                    or row["guide"] != stamp["guide"]
                ):
                    raise ValueError("wrong prior")
            if a.verify and row != read(entry):
                raise ValueError("changed archive")
            pairs.setdefault(k, {})[side] = row
        if not a.check:
            print(a.panel, a.arm, i, k, *(pairs[k][s]["outcome"] for s in SIDES), flush=True)
    if a.reuse and camera and not a.check:
        print("Identical CPU depth inputs reused", head.sess.hits, "computed", head.sess.runs)
        if names is not None:
            print("Identical CPU subtype inputs reused", names.hits, "computed", names.runs)
    totals = evaluate(pairs)
    if camera:
        totals.update(
            strict_pairs=sum(all(q[s]["strict"] for s in SIDES) for q in pairs.values()),
            direct_pairs=sum(
                q["asked"]["supported"] and all(q[s]["passed"] for s in SIDES)
                for q in pairs.values()
            ),
            word_pairs=sum(
                q["asked"]["exact_word"] and all(q[s]["passed"] for s in SIDES)
                for q in pairs.values()
            ),
            outcomes=Counter(v[s]["verdict"] for v in pairs.values() for s in SIDES),
        )
    write(
        report,
        dict(version=version, panel=a.panel, arm=a.arm, summary=totals, pairs=pairs),
        a.check,
    )
    print(a.panel, a.arm, totals["overall"], totals["safe"], totals["contacts"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--panel", choices=PANELS)
    p.add_argument("--arm", choices=(*ARMS, GIMBAL))
    p.add_argument("--maps", type=Path)
    p.add_argument("--seal", action="store_true")
    p.add_argument(
        "--reuse",
        action="store_true",
        help="re-use identical CPU forward passes between offline controls",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    chosen = sealed(a.seal)
    if a.seal:
        print(chosen)
        return
    if not a.arm or not a.panel:
        p.error("choose an arm and panel")
    if a.panel == DATE:
        from transfer_lock import LOCK, frozen

        frozen()
        if not a.maps:
            p.error("need --maps for the new geography")
        version = digest(LOCK)
    else:
        if a.arm == GIMBAL:
            p.error("historical gimbal controls use shore_pairs.py")
        version = digest(REG)
    batch(a, version, chosen)


if __name__ == "__main__":
    main()
