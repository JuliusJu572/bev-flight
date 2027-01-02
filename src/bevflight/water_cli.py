"""Zürich simulation for a river, lake or pool prompt. No destination.

The six-class baseline sees water. The typed arms add a named survey
channel to the prior, and still require three live pose-spaced votes.
The optional reference is read only after the simulator has stopped.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .active_survey import fly_active
from .report import dumps, payload, write_player, write_tables
from .survey_cli import assess
from .vision.chart import Chart
from .vision.cover import Cover
from .vision.inspection import Inspector
from .vision.registration import Registration
from .vision.topology import TopologyGuide
from .vision.urban import Networks
from .water import TYPES, WaterGuide, WaterOrder
from .zurich_cli import panorama

METHODS = ("generic", "typed", "focused")
REGIONS = ("urban", "field", "outer", "valley", "east")


def charts(root, area):
    aerial = Chart(root / ("charts" if area == "urban" else area))
    cover = Cover(root / (area + "-cover" if area in {"valley", "east"} else "survey-map"))
    return aerial, cover


def reader(root, method):
    if method not in METHODS:
        raise ValueError("unknown water treatment")
    name = "inspection-focus" if method == "focused" else "inspection-context"
    return Inspector(root / name / "surface.onnx")


def provider(root, area, kind, method):
    aerial, cover = charts(root, area)
    if method == "generic":
        return TopologyGuide(aerial, cover, Registration(root / "registration/registration.onnx"))
    if method not in METHODS:
        raise ValueError("unsupported water method")
    return WaterGuide(kind, aerial, cover)


def distance(q, mask, point):
    x0, y0, x1, y1 = q.route().crop
    j, i = np.nonzero(mask[y0 // 5 : y1 // 5, x0 // 5 : x1 // 5])
    if not len(i):
        return None
    return float(
        np.hypot(
            np.maximum(np.abs(x0 + i * 5.0 + 2.5 - point[0]) - 2.5, 0),
            np.maximum(np.abs(y0 + j * 5.0 + 2.5 - point[1]) - 2.5, 0),
        ).min()
    )


def grade(order, record, labels, *, absent):
    """Assess the trigger and the flown legs after landing. Preserve broad score."""
    marker = record["legs"][0]["landmark"]["point"] if record["legs"] else None
    if labels.shape != (200, 200) or labels.dtype != np.uint8 or labels.max() > 4:
        raise ValueError("expected the released LV95 5 m subtype inventory")
    q = order.request
    if marker is not None:
        if distance(q, labels, marker) != record["reference_distance_m"]:
            raise ValueError("different broad evaluation footprint")
        gap = distance(q, labels == 1 + TYPES.index(order.kind), marker)
    else:
        gap = None
    if not record["safe"]:
        outcome = "physical"
    elif absent:
        outcome = (
            "false_turn"
            if marker is not None
            else ("pass" if record["stopped_without_trigger"] else "stop")
        )
    elif marker is None:
        outcome = "unconfirmed"
    elif gap is None or gap > 10:
        outcome = "wrong_cell"
    elif not record["followed"]:
        outcome = "motion"
    else:
        outcome = "pass"
    return dict(typed_gap_m=gap, expected_absent=absent, outcome=outcome, passed=outcome == "pass")


def main(argv=None):
    p = argparse.ArgumentParser(prog="bevflight water", description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument(
        "--maps",
        type=Path,
        default=Path("runs"),
        help="directory containing urban/, field/, outer/, valley/, east/",
    )
    p.add_argument("--map-root", type=Path, help="single archive directory override")
    p.add_argument("--catalog", type=Path, default=Path("reports/hydro/pairs.json"))
    p.add_argument("--method", choices=METHODS, default="typed")
    p.add_argument("--request", type=Path, help="one JSON request")
    p.add_argument("--case", help="pair id, e.g. river-01")
    p.add_argument("--foil", action="store_true", help="read alternate noun from a pair")
    p.add_argument("--prompt", help="replace the cue and turn instructions")
    p.add_argument("--list", action="store_true")
    p.add_argument(
        "--evaluate", type=Path, help="post-flight evaluation only, reports/hydro/subtypes.npz"
    )
    p.add_argument(
        "--expect-absent", action="store_true", help="score a custom negative only after landing"
    )
    p.add_argument("--tables-only", action="store_true")
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--out", type=Path, default=Path("runs/water"))
    a = p.parse_args(argv)
    if a.request and (a.case or a.foil or a.list):
        p.error("choose an individual request or a catalogue pair")
    if a.prompt and a.foil:
        p.error("a custom prompt cannot inherit the foil's absence label")
    if a.request:
        raw = json.loads(a.request.read_text())
    else:
        catalog = json.loads(a.catalog.read_text())
        if a.list:
            for key, v in catalog.items():
                order = WaterOrder.from_json(v["asked"])
                print(
                    key,
                    order.request.tile,
                    order.describe(a.lang),
                    " / ",
                    WaterOrder.from_json(v["foil"]).kind,
                )
            return 0
        raw = catalog[a.case or "river-01"]["foil" if a.foil else "asked"]
    if a.prompt:
        raw = dict(raw, prompt=a.prompt)
    item = WaterOrder.from_json(raw)
    q = item.request
    area = next(
        (
            z
            for z in REGIONS
            if (a.root / ("charts" if z == "urban" else z) / (q.tile + ".npz")).is_file()
        ),
        None,
    )
    if area is None:
        raise ValueError("no chart for this area")
    source = a.map_root or a.maps / area
    if not (source / q.tile / "geometry.json").exists():
        raise ValueError(f"unpack the {area} archive to {source} for tile {q.tile}")
    net = Networks(a.root / "compact")
    camera = reader(a.root, a.method)
    prior = provider(a.root, area, item.kind, a.method)
    run = fly_active(source, net, q, camera, prior, name="water", viewer=not a.tables_only)
    info = assess(run, q)
    info.update(prompt=item.prompt, kind=item.kind, method=a.method, area=area)
    if a.evaluate:
        with np.load(a.evaluate, allow_pickle=False) as z:
            info.update(grade(item, info, z[q.tile], absent=a.foil or a.expect_absent))
    write_tables(a.out, run)
    if not a.tables_only:
        trace = payload(run)
        trace["survey_prior"] = True
        trace["display_title"] = [item.describe(lang) for lang in ("en", "zh")]
        info["proof"] = []
        for n, frame in enumerate(run.search.optical_proof, 1):
            detail = frame.copy()
            path = a.out / f"confirmation-{n}.webp"
            path.write_bytes(base64.b64decode(detail.pop("photo"), validate=True))
            info["proof"].append(dict(detail, file=path.name))
        write_player(a.out / "replay.html", panorama(source, q.tile, [trace]), a.lang)
    (a.out / "request.json").write_text(dumps(raw) + "\n")
    (a.out / "command.json").write_text(dumps(info) + "\n")
    print(
        item.describe(a.lang),
        run.status,
        len(info["legs"]),
        "turns",
        info.get("outcome", "unscored"),
        a.out,
    )
    return 0 if info["safe"] and info.get("passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
