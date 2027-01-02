"""Fly until a landmark is confirmed, then execute relative turns in simulation.

Example JSON supplies a launch and search budget but no destination. The
simulation labels are consulted only after the flight, for scoring.
"""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .active_survey import fly_active
from .airframe import within_limits
from .command import Request, readout
from .report import dumps, payload, write_player, write_tables
from .vision.chart import Chart
from .vision.inspection import Inspector
from .zurich_cli import load_profile, options, panorama


def assess(run, request):
    """Separate the reason a task ended from the physical checks."""
    result = readout(run, request)
    v = np.asarray([tick.state.velocity for tick in run.ticks])
    m = run.metrics()
    lim = run.scene.limits
    motion = within_limits(
        dict(
            m,
            horizontal_peak_mps=float(np.linalg.norm(v[:, :2], axis=1).max()),
            climb_peak_mps=float(max(0.0, v[:, 2].max())),
            descent_peak_mps=float(max(0.0, -v[:, 2].min())),
        ),
        lim,
    )
    contact_free = bool(run.status != "collision" and min(t.clearance for t in run.ticks) > 0)
    seam = max(m[k] for k in ("peak_switch_dp_m", "peak_switch_dv_mps", "peak_switch_da_mps2"))
    limits_ok = bool(
        motion
        and m["min_z_m"] >= lim.z_min - 0.1
        and m["peak_z_m"] <= lim.z_max + 0.1
        and run.status not in ("outside", "zone_violation")
    )
    result.update(
        chart_sha256=run.chart_digest,
        collision_free=contact_free,
        motion_and_limits=limits_ok,
        seam_max_jump=seam,
        final_position=run.ticks[-1].state.position,
        stopped_without_trigger=bool(
            run.status == "search_exhausted"
            and not result["legs"]
            and m["final_speed_mps"] <= 0.65
        ),
        additional_votes=run.search.windows,
        safe=bool(contact_free and limits_ok and seam <= 1e-4),
    )
    return result


def read_request(a):
    if a.request:
        obj = json.loads(a.request.read_text(encoding="utf-8"))
    else:
        records = json.loads((a.catalog or a.root / "survey.json").read_text(encoding="utf-8"))
        if a.list:
            for key, entry in records.items():
                q = Request.from_json(entry)
                print(key, q.tile, f"{q.speed:g} m/s", q.order.describe(a.lang))
            return None
        which = a.case or "building-01"
        if which not in records:
            raise ValueError("unknown example, use --list to show the available cases")
        obj = records[which]
    if a.prompt:
        obj["prompt"] = a.prompt
    return Request.from_json(obj)


def main(argv=None):
    p = argparse.ArgumentParser(prog="bevflight survey", description=__doc__)
    options(p)
    p.set_defaults(profile="lite")
    p.add_argument("--catalog", type=Path, help="case dictionary, defaults to 20 local examples")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--request", type=Path, help="one request JSON, no destination coordinate")
    group.add_argument("--case", help="key within the catalog")
    group.add_argument("--list", action="store_true")
    p.add_argument(
        "--prompt", help="replace the turn instruction, leaving launch conditions unchanged"
    )
    p.add_argument(
        "--chart", type=Path, help="aerial RGB prior directory (defaults to charts under --root)"
    )
    p.add_argument("--map-root", type=Path)
    p.add_argument("--cover", type=Path, help="optional cantonal survey directory")
    p.add_argument(
        "--registration", type=Path, help="optional ONNX land-cover alignment, needs --cover"
    )
    p.add_argument(
        "--topology",
        action="store_true",
        help="use component support and raised-roof evidence, requires --cover and --registration",
    )
    p.add_argument("--inspect", type=Path, help="optional replacement ONNX oblique-view head")
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--out", type=Path, default=Path("runs/survey"))
    p.add_argument("--tables-only", action="store_true")
    p.add_argument(
        "--expect-absent", action="store_true", help="only changes scoring after the flight"
    )
    a = p.parse_args(argv)
    if a.registration and not a.cover:
        p.error("--registration requires --cover")
    if a.topology and not a.registration:
        p.error("--topology requires --registration and --cover")
    req = read_request(a)
    if req is None:
        return 0
    maps = a.map_root or a.root
    req.route()
    if not (maps / req.tile / "geometry.json").is_file():
        p.error("missing 3D tile under --map-root")
    prior = Chart(a.chart or a.root / "charts")
    if req.tile not in prior.meta["tiles"]:
        p.error("no RGB prediction for this tile in --chart")
    if a.cover:
        from .vision.cover import Cover, SurveyGuide

        if a.registration:
            from .vision.registration import RegisteredGuide, Registration

            if a.topology:
                from .vision.topology import TopologyGuide

                prior = TopologyGuide(prior, Cover(a.cover), Registration(a.registration))
            else:
                prior = RegisteredGuide(prior, Cover(a.cover), Registration(a.registration))
        else:
            prior = SurveyGuide(prior, Cover(a.cover))
    inspection = Inspector(a.inspect or a.root / "inspection-context" / "surface.onnx")
    if a.topology:
        from .vision.topology import verifier

        inspection = verifier(inspection, req.order.cue)
    model = load_profile(a)
    run = fly_active(maps, model, req, inspection, prior, viewer=not a.tables_only)
    report = assess(run, req)
    report["expected_absent"] = a.expect_absent
    report["external_survey"] = prior.cover.digest if a.cover else None
    report["registration_model"] = prior.model.digest if a.registration else None
    report["topology"] = a.topology
    report["survey_used"] = bool(
        a.cover
        and (
            req.order.cue.name in ("ROAD", "WATER")
            or (a.topology and req.order.cue.name == "BUILDING")
        )
    )
    passed = report["safe"] and (
        report["stopped_without_trigger"] if a.expect_absent else report["followed"]
    )
    report["passed"] = passed
    write_tables(a.out, run)
    (a.out / "request.json").write_text(dumps(asdict(req)) + "\n", encoding="utf-8")
    if not a.tables_only:
        trace = payload(run)
        trace["survey_prior"] = report["survey_used"]
        trace["display_title"] = [req.order.describe(lang) for lang in ("en", "zh")]
        report["confirmation"] = []
        for index, entry in enumerate(run.search.optical_proof, 1):
            details = entry.copy()
            file = f"confirmation-{index}.webp"
            (a.out / file).write_bytes(base64.b64decode(details.pop("photo"), validate=True))
            report["confirmation"].append(dict(details, file=file))
        write_player(a.out / "replay.html", panorama(maps, req.tile, [trace]), a.lang)
    (a.out / "command.json").write_text(dumps(report) + "\n", encoding="utf-8")
    print(
        req.order.describe(a.lang),
        run.status,
        len(report["legs"]),
        "turns",
        "PASS" if passed else "FAIL",
        a.out,
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
