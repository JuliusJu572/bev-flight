"""Paired closed-loop reruns. Package the same observations for web and file://."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from article.layout import ROOT, SITE
from build_gallery import web_previews

from bevflight.mission import footprint_distance
from bevflight.model import Grid, Land
from bevflight.report import dumps, write_player
from bevflight.zurich_cli import atlas_replay, panorama

STORIES = (
    ("junction", "road-07", "survey", ["Wait for the road", "等到真正的道路"]),
    ("roof", "building-06", "survey", ["A roof beyond the narrow view", "正前方之外的屋顶"]),
    ("water", "river-02", "corridor", ["Following the water", "把河弯飞完"]),
    ("road", "road-10", "corridor", ["Which street continues?", "街道在哪里接上？"]),
    ("glare", "bend-1-glare", "connected", ["A bend in glare", "强光中的河弯"]),
    ("approach", "spine-12-main", "approach", ["A smooth arrival", "平稳进入终点"]),
)
VARIANTS = dict(
    connected=("cells", "connected"),
    survey=("baseline", "checked"),
    corridor=("onboard", "aided"),
    approach=("oldend", "newend"),
)


def read(folder, case):
    with gzip.open(folder / (case + ".json.gz"), "rt", encoding="utf8") as f:
        log = json.load(f)
    return json.loads((folder / (case + ".json")).read_text()), log


def desc(report, trace, kind):
    card = (
        report["flight"] if kind == "survey" else report["row"] if kind == "approach" else report
    )
    t = np.array(trace["ticks"])
    if not (
        np.allclose(np.diff(t[:, 0]), 0.1)
        and abs(t[-1, 0] - card["time_s"]) < 1e-4
        and card["status"] == trace["metrics"]["status"]
    ):
        raise ValueError("unmatched flight log")
    fired = report.get("legs") or []
    point = fired[0]["landmark"] if fired else None
    proof = trace.pop("confirmation", [])
    if fired and len(proof) != 3:
        raise ValueError("missing confirmation frames")
    pr = [
        dict(
            time=e["time"],
            position=e["pixel"],
            value=e["prob"],
            photo="data:image/webp;base64," + e["photo"],
        )
        for e in proof
    ]
    samples = np.unique(np.r_[np.arange(0, len(t), 2), len(t) - 1])
    # Preview at 5 Hz. The player keeps the original 10 Hz and every event.
    track = np.rint(t[samples, :6] * [10, 10, 10, 10, 1000, 10]).astype(int).tolist()
    triggers = [
        [
            round(e["time"] * 10),
            e["reason"],
            np.rint(np.array(e["path"])[::3, :2] * 10).astype(int).tolist(),
        ]
        for e in trace["events"]
        if len(e["path"])
    ]
    guide = (
        np.rint(np.asarray(trace["guide"])[:, :2] * 10).astype(int).tolist()
        if trace.get("guide")
        else []
    )
    complete = report["followed"] if kind == "survey" else card["pass_mission"] == 1
    return dict(
        id=trace["id"],
        steps=track,
        events=triggers,
        guide=guide,
        legs=[k["time"] for k in fired],
        cue=point,
        error=report.get("reference_distance_m"),
        proof=pr,
        time=card["time_s"],
        distance=card["distance_m"],
        yaw=card["yaw_travel_deg"],
        changes=card["yaw_reversals_10deg"],
        replans=card["replans"],
        observations=card["observations"],
        comfort=card["comfort_rms"],
        peak=card["peak_jerk_mps3"],
        share=card["within_20m_road"]
        if card["within_20m_road"] is not None
        else card["within_20m_water"],
        passed=bool(complete and card["safe"] and card["collision_free"]),
        status=card["status"],
        speed=card["cruise_target_mps"],
        tile=card["tile"],
    )


def audit_band(trace, row, report):
    # Reconstruct the scoring field after flight on the exact mission crop.
    # Neither this layer nor these labels are in the predictor's input schema.
    g = Grid(**trace["grid"])
    label = Land.WATER if report["within_20m_road"] is None else Land.ROAD
    footprint = np.asarray(trace["truth"]["labels"]).reshape(g.shape) == label
    distance = footprint_distance(footprint, g.cell)
    thresholds = [0, 10, 20, 40]
    zones = np.searchsorted(thresholds, distance, side="left").astype(np.uint8)
    pos = np.asarray([t[1:4] for t in trace["ticks"]])
    ds = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    i, j = np.array([g.index(*point[:2]) for point in pos[1:]]).T
    band = zones[j.clip(0, g.height - 1), i.clip(0, g.width - 1)]
    shares = [round(float(ds[band <= k].sum() / ds.sum()), 6) for k in range(len(thresholds))]
    if abs(shares[2] - row["share"]) > 0.0001:
        raise ValueError("reconstructed scoring band disagrees with the flight")
    row["shares"] = shares
    return dict(
        grid=trace["grid"],
        thresholds=thresholds,
        kind=label.name.lower(),
        zones=base64.b64encode(zones[::-1].tobytes()).decode("ascii"),
    )


def build(a):
    cases = {}
    for ident, key, kind, title in STORIES:
        items = []
        variants = []
        signature = layer = None
        for field, folder in zip(VARIANTS[kind], getattr(a, kind), strict=True):
            report, trace = read(folder, key)
            spec = report[
                dict(survey="request", approach="task", corridor="task_sha", connected="task_sha")[
                    kind
                ]
            ]
            if signature is not None and spec != signature:
                raise ValueError("mismatched tasks")
            signature = spec
            trace["id"] = field
            trace["display_title"] = title
            item = desc(report, trace, kind)
            if kind in ("connected", "corridor"):
                overlay = audit_band(trace, item, report)
                if layer and layer != overlay:
                    raise ValueError("reference changed between paired flights")
                layer = overlay
            items.append(item)
            if not a.metadata_only:
                variants.append(web_previews(trace, quality=84))
        tile = items[0]["tile"]
        if tile != items[1]["tile"] or items[0]["steps"][0] != items[1]["steps"][0]:
            raise ValueError("launch changed")
        if a.standalone and not a.metadata_only:
            # Use the local mesh, orthophoto and two post-flight logs.
            webname = "Zurich-" + ident.title() + ".html"
            write_player(a.standalone / webname, panorama(a.atlas, tile, variants), "zh")
        name = "pair-" + ident + ".html"
        target = a.site / "demos" / name
        if not a.metadata_only:
            write_player(target, atlas_replay(tile, variants), "zh", share_city="atlas")
        elif not target.with_suffix(".bev").exists() or not target.exists():
            raise ValueError("build the 3D replays first")
        cases[ident] = dict(
            id=ident,
            case=key,
            title=title,
            kind=kind,
            planes=items,
            audit=layer,
            tile=tile,
            link="demos/" + name,
        )
        print(ident, key, items[0]["time"], items[1]["time"], flush=True)
    src = a.site / "change-data.js"
    src.write_text("window.CHANGES=" + dumps(cases, compact=True) + ";\n", encoding="utf8")
    if a.standalone:
        for case in cases.values():
            case["link"] = "Zurich-" + case["id"].title() + ".html"
            image = a.atlas / case["tile"] / "ortho.avif"
            if not image.is_file():
                image = image.with_suffix(".jpg")
            mime = "image/avif" if image.suffix == ".avif" else "image/jpeg"
            case["aerial"] = f"data:{mime};base64," + base64.b64encode(image.read_bytes()).decode()
        html = (a.site / "changes.html").read_text()
        html = html.replace(
            '<link rel="stylesheet" href="lab.css">',
            "<style>" + (a.site / "lab.css").read_text() + "</style>",
        )
        html = html.replace(
            '<script src="change-data.js"></script>',
            "<script>window.CHANGES="
            + dumps(cases, compact=True)
            + ";window.LIVE="
            + json.dumps(SITE)
            + "</script>",
        )
        html = html.replace(
            '<script src="changes.js"></script>',
            "<script>" + (a.site / "changes.js").read_text() + "</script>",
        )
        if 'src="change-data' in html:
            raise ValueError("failed to assemble standalone")
        (a.standalone / "Zurich-Flight-Comparisons.html").write_text(html, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in VARIANTS:
        p.add_argument("--" + key, nargs=2, type=Path, required=True)
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="reuse the 3D recordings when only the comparison page changes",
    )
    p.add_argument("--site", type=Path, default=ROOT / "docs")
    p.add_argument("--standalone", type=Path)
    p.add_argument("--atlas", type=Path, default=ROOT / "docs/atlas")
    a = p.parse_args()
    build(a)


if __name__ == "__main__":
    main()
