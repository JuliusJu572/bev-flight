"""Compile a paired 10 Hz route inspector from the locked 16-tile trial.

The page separates observed mosaics, preflight forecasts, legal exclusions
and grading masks. All public geometry is local to a Swiss kilometre tile.
The preview switch can only write outside the publication directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from build_patrol import packed, preview
from district_study import passed
from extended_tasks import FAMILIES, FOLLOW, area, roots
from extended_trial import ARMS, LOCK, ROOT, SURVEY, audit, digest, read, verify_lock
from route_survey import PANELS, PRIORS

from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import parts, read_roofs
from bevflight.zurich import INDEX

SITE = "https://juliusju572.github.io/bev-flight/"
WEB = ROOT / "docs"
NAME = "Zurich-Route-Challenge.html"
PRECISION = np.array([10.0, 10.0, 10.0, 1000.0, 100.0, 100.0, 100.0, 100.0])


def save(path, text, check):
    if check:
        if path.read_text() != text:
            raise ValueError("changed display artifact " + str(path))
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text)


def compact(obj):
    return dumps(obj, compact=True).replace("</", "<\\/")


def section(key, data):
    return "window.FlightChunk(" + compact(key) + "," + compact(data) + ");\n"


def image_tile(a, key):
    source = getattr(a, area(key))
    raw = a.storage / "guarded/20" / key
    prior = PRIORS / area(key) / "relief"
    meta = read(prior / "tiles.json")["tiles"][key]
    if meta["rgb_sha256"] != digest(raw / "mosaic.jpg") or meta["sha256"] != digest(
        prior / (key + ".npz")
    ):
        raise ValueError("wrong patrol")
    with np.load(prior / (key + ".npz"), allow_pickle=False) as f:
        weights = f["prob"]
    total = weights.astype(int).sum(axis=-1)
    if abs(total - 255).max() > 3:
        raise ValueError("invalid posterior mass")
    scene = load_mesh_tile(source, key, render=False)
    roof = read_roofs(source, key, (0, 0, 1000, 1000)) | (scene.semantic == Land.BUILDING)
    with np.load(raw / "returns.npz", allow_pickle=False) as f:
        blank = f["hits"] == 0
    flags = (
        (scene.semantic == Land.WATER).astype(int)
        + 2 * (scene.semantic == Land.ROAD)
        + 4 * roof
        + 8 * blank
        + 16 * (total - 252)
        + 128 * (scene.semantic == Land.TREE)
    )
    fields = np.stack([flags, weights[..., INDEX[Land.WATER]], weights[..., INDEX[Land.ROAD]]])
    return dict(rgb=preview(raw / "mosaic.jpg"), cells=packed(fields.astype(np.uint8)))


def state_columns(state):
    accel = state[:, 10:13]
    jerk = np.vstack((np.zeros(3), np.diff(accel, axis=0) * 10))
    return np.column_stack(
        [
            state[:, 1:4],
            state[:, 7],
            np.linalg.norm(state[:, 4:6], axis=1),
            state[:, 6],
            np.linalg.norm(accel, axis=1),
            np.linalg.norm(jerk, axis=1),
        ]
    )


def encode(state):
    y = state_columns(state)
    if not np.isfinite(y).all() or not np.allclose(state[:, 0], np.arange(len(state)) * 0.1):
        raise ValueError("not a 10 Hz track")
    bins = np.rint(y * PRECISION).astype(np.int32)
    deltas = np.diff(bins, axis=0, prepend=np.zeros((1, bins.shape[1]), int)).T.astype("<i2")
    if not np.array_equal(np.cumsum(deltas.astype(int), axis=1).T, bins):
        raise ValueError("track quantisation overflow")
    return packed(deltas)


def flight(folder, report):
    with np.load(folder, allow_pickle=False) as data:
        track = data["state"]
        revisions = data["plans"][:, 0]
        reasons = data["reasons"]
        events = [
            [round(float(t) * 10), str(label)] for t, label in zip(revisions, reasons, strict=True)
        ]
    if (
        len(track) != round(report["time_s"] * 10) + 1
        or max(0, len(events) - 1) != report["replans"]
        or not np.allclose(track[-1, 1:4], report["end"])
    ):
        raise ValueError("unmatched time or end")
    return dict(deltas=encode(track), n=len(track), events=events)


def brief(row, extra):
    share = row["within_20m_water"] if row["group"] == "corridor" else row["within_20m_road"]
    return dict(
        passed=passed(row),
        status=row["status"],
        safe=bool(row["safe"]),
        contact=not row["collision_free"],
        share=share,
        share10=row["within_10m_corridor"],
        precise=extra.get("lateral_interval"),
        duration=row["time_s"],
        length=row["distance_m"],
        replans=row["replans"],
        changes=row["yaw_reversals_10deg"],
        speed_changes=row["speed_reversals"],
        yaw=row["yaw_travel_deg"],
        comfort=extra.get("common_scales", {}).get("comfort_rms"),
        cruise=row["cruise_share"],
        peak=row["horizontal_peak_mps"],
        peakjerk=row["peak_jerk_mps3"],
        peakvel=row["peak_switch_dv_mps"],
        headingstep=row["switch_yaw_step_deg"],
        memory=row["map_bytes"],
        seam=row["seam_max_jump"],
    )


def compile_flights(a):
    items = {}
    required = set()
    chunks = {}
    tasks = verify_lock()
    cache = a.storage / "tracks"
    partial = a.preview
    records = {} if partial else {arm: read(SURVEY / (arm + ".json"))["cases"] for arm in ARMS}
    ledger = None if partial else read(SURVEY / "audit.json")
    if ledger and ledger["protocol"] != digest(LOCK):
        raise ValueError("telemetry audit is incomplete")
    for key, spec in tasks.items():
        group = spec["group"]
        if a.only and key not in a.only:
            continue
        runs = {}
        traces = {}
        for arm in ARMS:
            if group not in FOLLOW and arm in ("local", "aerial"):
                continue
            file = cache / arm / (key + ".json")
            if partial and not file.is_file():
                continue
            r = read(file) if partial else records[arm][key]
            audit(r, arm, key, spec, cache / arm)
            runs[arm] = brief(r, {} if partial else ledger["arms"][arm][key])
            traces[arm] = flight(file.with_suffix(".npz"), r)
        if len(runs) < 2:
            if partial:
                continue
            raise ValueError("missing comparison " + key)
        task = spec["task"]
        tile = task["tile"]
        layer = [[t, x, y] for t, x, y in parts(tile)] if tile.endswith("+2") else [[tile, 0, 0]]
        required.update(t[0] for t in layer)
        items[key] = dict(
            group=group,
            area=area(tile),
            parts=layer,
            glare=spec["perturb"],
            cruise=task["cruise_mps"],
            cap=r["cap"],
            start=task["start"],
            end=task["goal"],
            via=task["via"],
            boxes=task["no_fly_boxes"],
            span=task["band"],
            direct=spec["chord_m"],
            inside=spec["chord_corridor"],
            blocked=spec["chord_fences"],
            obstacles=spec["chord_obstacles"],
            runs=runs,
        )
        chunks.setdefault(group, {})[key] = traces
    if not items:
        raise ValueError("no paired recordings")
    if not partial and (
        set(chunks) != set(FAMILIES)
        or sum(len(x["runs"]) for x in items.values()) != 768
        or len(items) != 288
        or required != {k for keys in PANELS.values() for k in keys}
    ):
        raise ValueError("publication incomplete")
    return items, chunks, required


def build(a):
    items, chunks, keys = compile_flights(a)
    series = []
    for k in sorted(keys):
        path = a.web / "challenge" / (k + ".js")
        if a.reuse and path.is_file():
            line = path.read_text()
            if not line.startswith('window.FlightChunk("' + k + '",'):
                raise ValueError("wrong image id")
        else:
            line = section(k, image_tile(a, k))
        save(path, line, a.check)
        series.append(line)
    for k, flights in chunks.items():
        data = section(k, flights)
        save(a.web / "challenge" / (k + ".js"), data, a.check)
        series.append(data)
    obj = dict(items=items, groups=list(chunks), partial=a.preview, protocol=digest(LOCK))
    intro = "window.CHALLENGE=" + compact(obj) + ";\n"
    save(a.web / "challenge-data.js", intro, a.check)
    if a.players:
        text = (WEB / "challenge.html").read_text()
        for style in ("lab.css", "challenge.css"):
            text = text.replace(
                f'<link rel="stylesheet" href="{style}">',
                "<style>" + (WEB / style).read_text() + "</style>",
            )
        text = text.replace(
            '<script src="challenge-data.js"></script>',
            "<script>"
            + intro
            + "window.LIVE="
            + compact(SITE)
            + ";window.ARCHIVE={};"
            + "window.FlightChunk=(id,item)=>window.ARCHIVE[id]=item;\n"
            + "".join(series)
            + "</script>",
        )
        text = text.replace(
            '<script src="challenge.js"></script>',
            "<script>" + (WEB / "challenge.js").read_text() + "</script>",
        )
        save(a.players / NAME, text, a.check)
    print(
        len(items),
        "tasks",
        len(keys),
        "tiles",
        sum(len(x["runs"]) for x in items.values()),
        "flights",
        sum(len(s) for s in series) + len(intro),
        "bytes",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    roots(p)
    p.add_argument("--storage", type=Path, default=ROOT / "runs/extended")
    p.add_argument("--web", type=Path, default=WEB)
    p.add_argument("--players", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.preview and args.web.resolve() == WEB.resolve() or args.only and not args.preview:
        p.error("partial preview must write outside docs/")
    build(args)
