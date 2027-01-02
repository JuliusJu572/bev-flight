"""Build a compact paired replay, with 10 Hz telemetry and both launch images.

The two configurations are different perception stacks. The route and launch
seed match, while the camera count can change the random stream. Quantization
only applies to the viewer. Safety and task acceptance come from district_study.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from build_districts import NAMES
from district_study import digest, passed
from expansion_study import ARMS, DEST, LOCK, ROOT, TRIALS, file_hash, inspect, load
from PIL import Image

from bevflight.replay_codec import _indices
from bevflight.report import city_js, dumps

SOURCE = ROOT / "src/bevflight"
WEB = ROOT / "docs"
SCALE = np.array(
    [100, 100, 100, 1000, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 1000, 1000]
)
OUTPUT = "window.FLIGHTS="


# x,y,z (m), yaw (rad), above-ground height (m), longitudinal/left/up
# velocity, acceleration and jerk, pitch and roll in radians.
def encoded(data):
    return base64.b64encode(data).decode("ascii")


def telemetry(a):
    fixed = np.rint(a * SCALE).astype(np.int64)
    delta = np.diff(fixed, axis=0, prepend=np.zeros((1, len(SCALE)), dtype=np.int64))
    if np.max(np.abs(delta)) > 2147483647 or len(fixed) < 2:
        raise ValueError("telemetry out of range")
    # Store bytes of equal significance together, including negative differences.
    raw = delta.T.copy().astype("<i4").view(np.uint8).reshape(len(SCALE), -1, 4)
    return encoded(gzip.compress(raw.transpose(0, 2, 1).tobytes(), compresslevel=6, mtime=0))


def samples(code):
    bits = gzip.decompress(base64.b64decode(code))
    raw = np.frombuffer(bits, dtype=np.uint8).reshape(len(SCALE), 4, -1)
    ints = raw.transpose(0, 2, 1).copy().view("<i4")[:, :, 0].T
    return ints.cumsum(axis=0) / SCALE


def opening(d):
    frame = d["maps"][0]
    if frame["time"] != 0:
        raise ValueError("missing launch observation")
    grid = d["grid"]
    visible = _indices(frame["visible"])
    ny, nx = grid["height"], grid["width"]
    cells = {i: (top, k) for i, _, top, k, _ in frame["update"]}
    columns = {int(i): cells[i] for i in visible}
    if max(columns) >= nx * ny:
        raise ValueError("invalid cell")
    image = Image.open(BytesIO(base64.b64decode(d["feeds"][0]))).convert("RGB")
    if image.size != (288, 128):
        raise ValueError("unexpected launch pair")
    stream = BytesIO()
    image.save(stream, "WEBP", lossless=True, method=3)
    if not np.array_equal(np.asarray(image), np.asarray(Image.open(BytesIO(stream.getvalue())))):
        raise ValueError("launch image changed")
    return columns, np.asarray(image)[:, :96], encoded(stream.getvalue())


def stream(d, record, spec):
    rows = np.array(d["ticks"], dtype=float)
    flight = np.array(d["dynamics"], dtype=float)
    task = spec["task"]
    if (
        d["scene"] != record["case"]
        or d["metrics"]["status"] != record["status"]
        or d["metrics"]["seed"] != spec["seed"]
        or d["footprint"] != dict(front=200, rear=100, side=100)
        or not np.allclose(rows[:, 0], np.arange(len(rows)) * 0.1, atol=1e-5)
        or not np.allclose(rows[0, 1:4], task["start"], atol=0.001)
        or not np.allclose(rows[-1, 1:4], record["end"], atol=0.001)
        or not np.isclose(rows[-1, 0], record["time_s"], atol=1e-4)
        or len(d["maps"]) != record["observations"]
        or record["task_sha"] != digest(spec)
    ):
        raise ValueError("unpaired data " + record["case"])
    values = np.column_stack((rows[:, 1:5], rows[:, 11], flight[:, :9], rows[:, 17:19]))
    if not np.all(np.isfinite(values)):
        raise ValueError("invalid physics")
    compressed = telemetry(values)
    if np.max(np.abs((samples(compressed) - values) * SCALE)) > 0.50001:
        raise ValueError("telemetry precision")
    events = []
    for e in d["events"]:
        pts = np.array(e["path"], dtype=float)
        # Keep the first and last reference sample and at least every fourth one.
        if not pts.size:
            continue
        idx = np.unique(np.r_[np.arange(0, len(pts), 4), len(pts) - 1])
        events.append(
            [
                round(10 * e["time"]),
                e["reason"],
                e["expanded"],
                np.rint(pts[idx, :3] * 10).astype(int).tolist(),
            ]
        )
    label = "within_20m_road" if spec["group"] == "road" else "within_20m_water"
    share = record[label] if spec["group"] in ("road", "river") else None
    cells, rgb, sheet = opening(d)
    result = dict(
        time=record["time_s"],
        distance=record["distance_m"],
        band=record["time_in_band_s"],
        yaw=record["yaw_travel_deg"],
        comfort=record["comfort_rms"],
        cruise=record["cruise_share"],
        status=record["status"],
        passed=passed(record),
        safe=bool(
            record["safe"]
            and record["collision_free"]
            and record["min_gap_m"] > 0
            and record["seam_max_jump"] <= 1e-4
        ),
        expanded=record["expanded"],
        calls=record["replans"],
        observations=record["observations"],
        share=share,
        events=events,
        track=compressed,
        image=sheet,
    )
    return result, values[:, :3], cells, rgb


def separate(x, y):
    n = max(len(x), len(y))
    t = np.arange(n)
    gap = np.linalg.norm(x[t.clip(max=len(x) - 1)] - y[t.clip(max=len(y) - 1)], axis=1)
    return dict(
        peak_m=round(float(gap.max()), 3),
        same=bool(np.array_equal(x, y)),
        within=bool(gap.max() <= 1.0),
        peak_at_s=int(np.argmax(gap)) / 10,
        mean_m=round(float(gap.mean()), 3),
        within_metre=round(float(np.mean(gap <= 1.0)), 6),
    )


def row(cache, key, spec, official):
    logs = []
    settings = []
    for arm in ARMS:
        f = cache / arm / (key + ".json")
        score = load(f)
        if official and score != official[arm]["cases"][key]:
            raise ValueError("result changed " + key)
        if score["settings_sha"] != digest([file_hash(LOCK), arm]):
            raise ValueError("unlocked config")
        with gzip.open(f.with_suffix(".json.gz"), "rt") as fp:
            d = json.load(fp)
        settings.append((d["grid"], d["chart_digest"], d["rules"]))
        logs.append(stream(d, score, spec))
    if settings[0] != settings[1]:
        raise ValueError("different rules")
    runs, path, cells, views = zip(*logs, strict=True)
    x, y = cells
    if x.keys() != y.keys() or not x:
        raise ValueError("unequal visibility at launch")
    delta = np.abs(views[0].astype(int) - views[1])
    stats = separate(*path)
    stats.update(
        cells=len(x),
        different=sum(x[k][1] != y[k][1] for k in x),
        top_delta_m=round(float(np.mean([abs(x[k][0] - y[k][0]) for k in x])), 4),
        input_delta=round(float(delta.mean()), 5),
        max_dn=int(delta.max()),
    )
    task = spec["task"]
    return dict(
        group=spec["group"],
        tile=task["tile"],
        speed=task["cruise_mps"],
        perturb=spec["perturb"],
        start=task["start"],
        goal=task["goal"],
        via=task["via"],
        boxes=task["no_fly_boxes"],
        roof=task["forbid_roofs"],
        height=task["band"],
        chord=spec["chord_m"],
        direct_share=spec["chord_corridor"],
        chart=bool(settings[0][1]),
        stats=stats,
        runs=runs,
    )


def summary(items):
    matched = [r["stats"] for r in items.values()]

    def group(records):
        if not records:
            return {}
        cells = sum(s["cells"] for s in records)
        return dict(
            flights=len(records),
            columns=cells,
            launch_class_disagreements=sum(s["different"] for s in records),
            mean_launch_top_difference_m=round(
                sum(s["cells"] * s["top_delta_m"] for s in records) / cells, 5
            ),
            within_one_metre_throughout=sum(s["within"] for s in records),
            identical_positions=sum(s["same"] for s in records),
            median_peak_separation_m=round(float(np.median([s["peak_m"] for s in records])), 4),
            matched_initial_rgb=sum(s["max_dn"] == 0 for s in records),
        )

    return dict(
        all=group(matched),
        clean=group([r["stats"] for r in items.values() if not r["perturb"]]),
        perturbed=group([r["stats"] for r in items.values() if r["perturb"]]),
        both_pass=sum(all(f["passed"] for f in r["runs"]) for r in items.values()),
        cases={k: v["stats"] for k, v in items.items()},
    )


def offline(tiles, folder, body, script):
    """A file: URL can load local script siblings without a server or fetch."""
    base = WEB / "atlas"
    dest = folder / "blocks"
    dest.mkdir(parents=True, exist_ok=True)

    def data(name):
        return encoded((base / name).read_bytes())

    region = load(base / "horizon.json")
    horizon = {k: region[k] for k in ("west", "south", "size", "step")}
    horizon.update(photo=data("horizon.jpg"), z=data("elevation.gz"))
    offline = body.replace(
        '<link rel="stylesheet" href="lab.css">',
        "<style>" + (WEB / "lab.css").read_text() + "</style>",
    )
    offline = offline.replace(
        '<script src="trials-data.js"></script>',
        "<script>" + script + "window.NEARBY=" + dumps(horizon, compact=True) + ";</script>",
    )
    (folder / "Zurich-Paired-96.html").write_text(offline, encoding="utf8")
    for tile in sorted(tiles):
        path = Path(tile)
        doc = load(base / path / "geometry.json")
        doc.update(
            geometry=data(path / "geometry.gz"),
            shadow=data(path / "shadow.png"),
            foliage=data(path / "trees.bin"),
            photo_mime="image/avif",
            photo=data(path / "ortho.avif"),
        )
        (dest / (tile + ".js")).write_text(
            "blockLoaded(" + dumps(doc, compact=True) + ");\n", encoding="utf8"
        )


def audit(index, official, report):
    tasks = load(TRIALS)["tasks"]
    rows = index["items"]
    if set(rows) != set(tasks) or report != summary(rows) or index["protocol"] != file_hash(LOCK):
        raise ValueError("check paired inventory")
    if index["scale"] != SCALE.tolist():
        raise ValueError("units changed")
    for key, item in rows.items():
        spec = tasks[key]
        if (
            item["tile"] != spec["task"]["tile"]
            or item["speed"] != spec["task"]["cruise_mps"]
            or item["perturb"] != spec["perturb"]
        ):
            raise ValueError("mismatched paired conditions")
        tracks = []
        images = []
        for arm, stream in zip(ARMS, item["runs"], strict=True):
            record = official[arm]["cases"][key]
            data = samples(stream["track"])
            tracks.append(data[:, :3])
            if (
                stream["passed"] != passed(record)
                or stream["time"] != record["time_s"]
                or stream["distance"] != record["distance_m"]
                or stream["calls"] != record["replans"]
            ):
                raise ValueError("mismatched score")
            if (
                len(data) != round(record["time_s"] * 10) + 1
                or not np.allclose(data[0, :3], spec["task"]["start"], atol=0.006)
                or not np.allclose(data[-1, :3], record["end"], atol=0.006)
                or not np.isfinite(data).all()
            ):
                raise ValueError("inconsistent path")
            if any(e[0] < 0 or e[0] >= len(data) or not e[3] for e in stream["events"]):
                raise ValueError("invalid plan switch")
            image = Image.open(BytesIO(base64.b64decode(stream["image"])))
            if image.size != (288, 128):
                raise ValueError("invalid paired strip")
            images.append(np.asarray(image).astype(int)[:, :96])
        gap = separate(*tracks)
        if abs(gap["peak_m"] - item["stats"]["peak_m"]) > 0.019:
            raise ValueError("bad separation")
        if np.abs(images[0] - images[1]).max() != item["stats"]["max_dn"]:
            raise ValueError("RGB inconsistency")


def scene():
    # Reuse the exact replay airframe and its yaw, pitch and roll convention.
    # Avoid importing unrelated single-flight UI and global player state.
    script = (SOURCE / "scene3d.js").read_text(encoding="utf8")
    blocks = []
    for opening, ending in (
        ("const V3=", "const skyVert="),
        ("class Mesh {", "function columnMesh("),
        ("function airplane(", "function overlays("),
    ):
        if script.count(opening) != 1 or script.count(ending) != 1:
            raise ValueError("aircraft geometry moved")
        blocks.append(script[script.index(opening) : script.index(ending)])
    return city_js() + "\n" + "\n".join(blocks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/expansion")
    p.add_argument("--out", type=Path, default=WEB)
    p.add_argument("--offline", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--reuse", action="store_true")
    a = p.parse_args()
    if a.only and (a.out.resolve() == WEB.resolve() or a.check):
        p.error("use a separate preview directory")
    official = {}
    if not a.only:
        for name in ARMS:
            raw = load(DEST / (name + ".json"))
            inspect(name, raw)
            official[name] = raw
    registry = a.out / "trials-data.js"
    report = DEST / "comparison.json"
    doc = a.out / "trials.html"
    template = (SOURCE / "trials.html").read_text()
    body = template.replace("__RENDERER__", scene()).replace(
        "__PAIRED__", (SOURCE / "trials.js").read_text()
    )
    if a.check or a.reuse:
        script = registry.read_text()
        index = json.loads(script.removeprefix(OUTPUT).strip().removesuffix(";"))
        if not a.only:
            audit(index, official, load(report))
        if a.check and doc.read_text() != body:
            raise ValueError("stale three-dimensional viewer")
        items = index["items"]
    else:
        items = {}
        for key, spec in load(TRIALS)["tasks"].items():
            if a.only and key not in a.only:
                continue
            items[key] = row(a.cache, key, spec, official)
            print(key, items[key]["stats"]["peak_m"], flush=True)
        if not items:
            raise ValueError("no completed pairs")
        index = dict(
            items=items,
            names=NAMES,
            scale=SCALE.tolist(),
            protocol=file_hash(LOCK),
            summary=summary(items)["all"],
        )
        script = OUTPUT + dumps(index, compact=True) + ";\n"
        if not a.only:
            audit(index, official, summary(items))
            report.write_text(dumps(summary(items)) + "\n", encoding="utf8")
        a.out.mkdir(exist_ok=True, parents=True)
        registry.write_text(script, encoding="utf8")
    if not a.check:
        doc.write_text(body, encoding="utf8")
        if a.offline:
            offline({i["tile"] for i in items.values()}, a.offline, body, script)
    print(len(items), len(script), hashlib.sha256(script.encode()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
