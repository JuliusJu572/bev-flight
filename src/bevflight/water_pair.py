"""Run two matched cue-and-turn flights and compare the camera evidence.

Each run sees a start, heading, budget and command. The second run has a
different cue and fresh sensor and pilot memory. Reference labels are
opened only when grading both completed logs. Synthetic Zürich flights only.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from .active_survey import fly_active
from .basin import BasinInspector, RegionGuide
from .report import dumps, payload, write_player, write_tables
from .survey_cli import assess
from .vision.registration import Registration
from .vision.urban import Networks
from .water import WaterOrder
from .water_cli import METHODS, REGIONS, charts, grade, provider, reader
from .waterways import ConnectedGuide
from .zurich_cli import panorama

SIDES = ("asked", "foil")
OPTIONS = (*METHODS, "connected", "neighbourhood", "ensemble")


def pair(data):
    """Both the translated order and every non-linguistic field must match."""
    if set(data) != set(SIDES):
        raise ValueError("expected an asked and a foil request")
    a, b = (WaterOrder.from_json(data[s]) for s in SIDES)
    if a.kind == b.kind or a.request != b.request:
        raise ValueError("only the noun may change")
    return {SIDES[0]: a, SIDES[1]: b}


def material(root, maps, override, tile):
    area = next(
        (
            region
            for region in REGIONS
            if (root / ("charts" if region == "urban" else region) / (tile + ".npz")).exists()
        ),
        None,
    )
    if area is None:
        raise ValueError("no chart for this tile")
    folder = override or (root if (root / tile / "geometry.json").is_file() else maps / area)
    if not (folder / tile / "geometry.json").is_file():
        raise FileNotFoundError(f"extract the {area} archive to {folder} for tile {tile}")
    return area, folder


def equipment(root, area, method, kind):
    if method in METHODS:
        return reader(root, method), provider(root, area, kind, method)
    if method not in OPTIONS:
        raise ValueError("unknown comparison")
    cls = ConnectedGuide if method == "connected" else RegionGuide
    prior = cls(kind, *charts(root, area), Registration(root / "registration/registration.onnx"))
    camera = (
        BasinInspector(root)
        if method == "ensemble" and kind == "pool"
        else reader(root, "focused")
    )
    return camera, prior


def fly_pair(a, requests):
    orders = pair(requests)
    tile = orders["asked"].request.tile
    area, source = material(a.root, a.maps, a.map_root, tile)
    kit = Networks(a.root / "compact")
    logs = {}
    replays = []
    for side, spec in orders.items():
        folder = a.out / side
        camera, guide = equipment(a.root, area, a.method, spec.kind)
        run = fly_active(
            source, kit, spec.request, camera, guide, name="water", viewer=not a.tables_only
        )
        write_tables(folder, run)
        item = assess(run, spec.request)
        item.update(
            asked=spec.prompt,
            kind=spec.kind,
            method=a.method,
            tile=tile,
            region=area,
            original=requests[side],
            prior=guide.digest,
            proof=[],
        )
        if not a.tables_only:
            film = payload(run, side)
            film.update(survey_prior=True, display_title=[spec.describe(k) for k in ("en", "zh")])
            replays.append(film)
            for i, frame in enumerate(run.search.optical_proof, 1):
                info = frame.copy()
                name = f"confirmation-{i}.webp"
                (folder / name).write_bytes(base64.b64decode(info.pop("photo"), validate=True))
                item["proof"].append(dict(info, file=name))
        logs[side] = item
        del run, camera, guide
    if a.evaluate:
        import numpy as np

        with np.load(a.evaluate, allow_pickle=False) as data:
            labels = data[tile]
        for side, item in logs.items():
            item.update(grade(orders[side], item, labels, absent=side == "foil"))
    if replays:
        write_player(a.out / "replay.html", panorama(source, tile, replays), a.lang)
    for side, entry in logs.items():
        (a.out / side / "command.json").write_text(dumps(entry) + "\n", encoding="utf8")
        print(side, entry["asked"], entry["status"], entry.get("outcome", "unscored"), flush=True)
    good = all(x["safe"] and x.get("passed", True) for x in logs.values())
    result = dict(
        case=a.case,
        repeat=a.repeat,
        evaluated=bool(a.evaluate),
        pair_passed=good if a.evaluate else None,
        flights=logs,
    )
    (a.out / "pair.json").write_text(dumps(result) + "\n", encoding="utf8")
    print(a.out / "pair.json" if a.tables_only else a.out / "replay.html", flush=True)
    return 0 if good else 2


def main(argv=None):
    p = argparse.ArgumentParser(prog="bevflight water-pair", description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--maps", type=Path, default=Path("runs"))
    p.add_argument("--map-root", type=Path)
    p.add_argument("--method", choices=OPTIONS, default="ensemble")
    p.add_argument("--case", help="default uses a bundled mesh")
    p.add_argument("--catalogues", type=Path, default=Path("reports/hydro"))
    p.add_argument(
        "--first", dest="repeat", action="store_false", help="use the original launches"
    )
    p.add_argument("--list", action="store_true")
    p.add_argument("--prompts", nargs=2, help="two matching requests on this pose, ungraded")
    p.add_argument(
        "--evaluate", type=Path, help="score named launches after flight, using subtypes.npz"
    )
    p.add_argument("--out", type=Path, default=Path("runs/water-pair"))
    p.add_argument("--tables-only", action="store_true")
    p.add_argument("--lang", choices=["en", "zh"], default="zh")
    a = p.parse_args(argv)
    if not a.case:
        a.case = "pool-04" if a.repeat else "river-03"
    if a.prompts and a.evaluate:
        p.error("custom requests cannot reuse the published absence label")
    records = json.loads(
        (a.catalogues / ("new-launches.json" if a.repeat else "pairs.json")).read_text()
    )
    if a.list:
        for k, cmd in records.items():
            q = pair(cmd)
            tile = q["asked"].request.tile
            print(
                k,
                tile,
                *(x.describe(a.lang) for x in q.values()),
                "*" if (a.root / tile / "geometry.json").exists() else "",
            )
        return 0
    example = records[a.case]
    if a.prompts:
        example = {
            s: dict(example[s], prompt=text) for s, text in zip(SIDES, a.prompts, strict=True)
        }
    return fly_pair(a, example)


if __name__ == "__main__":
    raise SystemExit(main())
