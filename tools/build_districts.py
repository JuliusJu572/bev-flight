"""Compact interactive index and complete WebGL replays for the additional routes.

The site builder reads completed flights. All scoring uses full-resolution
telemetry. Preview coordinates are quantised only after the mission is scored.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from article.layout import ROOT
from build_gallery import web_previews
from command_study import audit
from district_study import passed, summarize
from library_storage import location

from bevflight.report import dumps, write_player
from bevflight.zurich_cli import atlas_replay, display_tiles

NAMES = {
    "low": ("Low and level", "低空定高穿行"),
    "canopy": ("Among the treetops", "林间低空穿行"),
    "double": ("Two restricted zones", "两处禁飞区"),
    "roofs": ("No overflight of roofs", "禁止飞越屋顶"),
    "relief": ("Climbs and descents", "大落差爬升与下降"),
    "checkpoints": ("Ordered checkpoints", "按序巡检"),
    "road": ("Follow the road", "沿路飞行"),
    "river": ("Trace the river", "沿河飞行"),
    "across": ("Crossing districts", "跨街区长航段"),
    "across_blocked": ("Crossing with fences", "跨区绕禁飞区"),
    "building": ("Building in view", "看到建筑"),
    "tree": ("Trees in view", "看到树木"),
    "road_cue": ("Road in view", "看到道路"),
    "water": ("Water in view", "看到水面"),
    "sequence": ("Three turns", "连续三次转向"),
    "absent": ("Absent landmark", "地标缺席对照"),
}


def read(path):
    return json.loads(path.read_text("utf8"))


def path_xy(path, step=5):
    a = np.asarray(path)
    if not a.size:
        return []
    idx = np.unique(np.r_[np.arange(0, len(a), step), len(a) - 1])
    return np.rint(a[idx, :2] * 10).astype(int).tolist()


def outcome(record, group):
    if "flight" not in record:
        return passed(record)
    r = record["flight"]
    check = record["followed"]
    if group == "absent":
        check = (
            record["status"] == "search_exhausted"
            and not record["legs"]
            and r["final_speed_mps"] <= 0.65
        )
    return bool(
        check
        and r["safe"]
        and r["collision_free"]
        and r["min_gap_m"] > 0
        and r["seam_max_jump"] <= 0.0001
    )


def compact(key, prefix, trace, record, spec):
    query = prefix != "d"
    family = key.split("-")[0]
    if query and family == "road":
        family = "road_cue"
    r = record["flight"] if query else record
    config = spec if query else spec["task"]
    ticks = np.asarray(trace["ticks"])
    t = ticks[:, 0]
    if (
        trace["scene"] != key
        or r["tile"] != config["tile"]
        or trace["metrics"]["status"] != r["status"]
        or not np.allclose(np.diff(t), 0.1)
        or abs(t[-1] - r["time_s"]) > 0.0001
        or not np.allclose(ticks[0, 1:4], config["start"], atol=0.01)
        or not np.allclose(ticks[-1, 1:4], record["end"], atol=0.01)
    ):
        raise ValueError("trace does not match scorecard for " + key)
    events = [
        [round(e["time"] * 10), e["reason"], path_xy(e["path"]), e["expanded"]]
        for e in trace["events"]
        if e["time"] < t[-1]
    ]
    # The index is sampled at 2 Hz. Retain every plan switch and the final state.
    samples = np.unique(np.r_[np.arange(0, len(t), 5), [e[0] for e in events], len(t) - 1]).astype(
        int
    )
    a = ticks[samples, :6] * [10, 10, 10, 10, 1000, 10]
    results = dict(
        prefix=prefix,
        group=family,
        case=key,
        tile=r["tile"],
        speed=r["cruise_target_mps"],
        title=trace["display_title"],
        passed=outcome(record, family),
        status=r["status"],
        safe=bool(
            r["safe"]
            and r["collision_free"]
            and r["min_gap_m"] > 0
            and r["seam_max_jump"] <= 0.0001
        ),
        steps=np.rint(a).astype(int).tolist(),
        time=r["time_s"],
        revisions=events,
        plans=r["replans"],
        distance=round(r["distance_m"], 2),
        observations=r["observations"],
        peak=r["horizontal_peak_mps"],
        yaw=r["yaw_travel_deg"],
        rms=r["comfort_rms"],
        jerk=r["peak_jerk_mps3"],
        gap=r["min_gap_m"],
        seam=r["seam_max_jump"],
        joins=r["retained_joins"],
        offset=r["goal_error_m"],
        band_s=r["time_in_band_s"],
        forecast=trace.get("guide_source"),
        tiles=display_tiles(r["tile"]),
        perturb=spec["perturb"],
        start=config["start"],
        end=record["end"],
    )
    if query:
        legs = record["legs"]
        cue = legs[0]["landmark"] if legs else None
        hits = [[round(e["time"] * 10), e["hits"]] for e in trace["search"] if not e.get("leg")]
        results.update(
            cue=cue,
            reference=record["reference_distance_m"],
            order=record["order"],
            limit=config["scan_m"],
            legs=[
                {
                    k: e[k]
                    for k in (
                        "time",
                        "turn",
                        "goal",
                        "metres",
                        "origin",
                        "along_m",
                        "error_deg",
                        "aligned_s",
                        "valid",
                    )
                }
                for e in legs
            ],
            hits=hits,
            mode=record["runtime"]["mode"],
            boxes=record["cells_reweighted"],
            scan_speed=trace["search"][0].get("scan_mps", r["cruise_target_mps"]),
            sensor_pan=[
                [round(e["time"] * 10), round(e.get("gimbal_rad", 0.0) * 1000)]
                for e in trace["search"]
                if not e.get("leg")
            ],
        )
    else:
        results.update(
            goal=config["goal"],
            via=config["via"],
            boxes=config["no_fly_boxes"],
            z=config["band"],
            direct=spec["chord_m"],
            obstacles=spec["chord_obstacles"],
            fences=spec["chord_fences"],
            direct_share=spec["chord_corridor"],
            share=r["within_20m_road"] if family == "road" else r["within_20m_water"],
            guide=path_xy(trace.get("guide") or [], 2),
        )
    return results


def make_one(site, cache, prefix, key, spec, row, quality, quick, bank=None):
    dest = site / "demos" / ("trial-" + prefix + "-" + key + ".html")
    src = cache / (key + ".json.gz")
    with gzip.open(src, "rt", encoding="utf8") as f:
        trace = json.load(f)
    if prefix == "d":
        trace["display_title"] = [s + " · " + key[-2:] for s in NAMES[spec["group"]]]
    item = compact(key, prefix, trace, row, spec)
    proof = trace.pop("confirmation", [])
    if proof:
        folder = site / "confirm"
        item["proof"] = []
        if len(proof) != 3 or not item.get("cue"):
            raise ValueError("incomplete cue proof")
        if not quick:
            folder.mkdir(parents=True, exist_ok=True)
        for j, frame in enumerate(proof):
            photo = base64.b64decode(frame.pop("photo"), validate=True)
            if photo[:4] != b"RIFF" or photo[8:12] != b"WEBP":
                raise ValueError("not a WebP frame")
            name = f"{prefix}-{key}-{j}.webp"
            if not quick:
                (folder / name).write_bytes(photo)
            item["proof"].append(dict(frame, asset="confirm/" + name))
    if quick:
        return item
    data = web_previews(trace, quality=quality, bank=bank)
    runs = atlas_replay(item["tile"], [data])
    write_player(dest, runs, "zh", share_city="atlas", library=True)
    binary = dest.with_suffix(".bev")
    store = location(site, prefix + "-" + key)
    if store.resolve() != binary.resolve():
        store.parent.mkdir(parents=True, exist_ok=True)
        binary.replace(store)
        binary = store
    item["bytes"] = binary.stat().st_size
    item["digest"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    return item


def publish(a):
    index = {}
    packs = {}
    counts = 0
    cached = {}
    index_path = a.out / "district-data.js"
    if a.reuse and index_path.exists() and not a.quick:
        prev = json.loads(
            index_path.read_text().removeprefix("window.DISTRICTS=").strip().removesuffix(";")
        )
        if prev.get("quality") == a.quality and prev.get("format") == (3 if a.previews else 2):
            cached = prev["items"]
    for prefix, manifest, cache in [
        ("d", "district-tasks", a.routes),
        ("c", "command-tasks", a.commands),
        ("t", "commands-transfer", a.transfer),
        ("f", "commands-field", a.field),
        ("n", "commands-north", a.outer / "north" if a.outer else None),
        ("s", "commands-south", a.outer / "south" if a.outer else None),
        ("w", "commands-west", a.outer / "west" if a.outer else None),
    ]:
        if cache is None:
            continue
        specs = read(ROOT / "reports" / (manifest + ".json"))
        if prefix == "d":
            specs = specs["tasks"]
        if a.only:
            specs = {
                key: q for key, q in specs.items() if key in a.only or prefix + "-" + key in a.only
            }
        sources = {
            k: a.guides
            if prefix == "d" and x["group"] in ("road", "river") and a.guides
            else cache
            for k, x in specs.items()
        }
        records = {k: read(sources[k] / (k + ".json")) for k in specs}
        if not a.only:
            packs[prefix] = (summarize if prefix == "d" else audit)(specs, records)
        for key, spec in specs.items():
            ident = prefix + "-" + key
            file = location(a.out, ident)
            source = sources[key] / (key + ".json.gz")
            signature = hashlib.sha256(source.read_bytes())
            signature.update(dumps([spec, records[key]], compact=True).encode())
            item = cached.get(ident)
            if not (
                index
                and item
                and item.get("source") == signature.hexdigest()
                and file.exists()
                and item["digest"] == hashlib.sha256(file.read_bytes()).hexdigest()
                and all((a.out / v["asset"]).is_file() for v in item.get("proof", ()))
            ):
                item = make_one(
                    a.out,
                    sources[key],
                    prefix,
                    key,
                    spec,
                    records[key],
                    a.quality,
                    a.quick,
                    a.previews,
                )
                item["source"] = signature.hexdigest()
            index[ident] = item
            counts += item.get("bytes", 0)
            print(len(index), prefix, key, item["passed"], round(counts / 1e6, 1), flush=True)
    if not index:
        raise ValueError("supply at least one completed set")
    a.out.mkdir(parents=True, exist_ok=True)
    data = dict(
        names=NAMES, items=index, summary=packs, quality=a.quality, format=3 if a.previews else 2
    )
    (a.out / "district-data.js").write_text(
        "window.DISTRICTS=" + dumps(data, compact=True) + ";\n", encoding="utf8"
    )
    print("cases", len(index), "binary bytes", counts, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--routes", type=Path)
    p.add_argument("--guides", type=Path)
    p.add_argument("--commands", type=Path)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--field", type=Path)
    p.add_argument(
        "--outer", type=Path, help="survey cache root with north, south and west folders"
    )
    p.add_argument(
        "--reuse",
        action="store_true",
        help="reuse byte-matched records from an earlier build with the same codec",
    )
    p.add_argument("--out", type=Path, default=ROOT / "docs")
    p.add_argument("--only", nargs="+")
    p.add_argument("--quality", type=int, default=85)
    p.add_argument(
        "--previews", type=Path, help="pixel-checked display frames from preview_study.py"
    )
    p.add_argument(
        "--quick", action="store_true", help="rebuild index only for local layout checks"
    )
    a = p.parse_args()
    if (a.quick or a.only) and a.out.resolve() == (ROOT / "docs").resolve():
        p.error("use a separate --out for draft builds")
    publish(a)


if __name__ == "__main__":
    main()
