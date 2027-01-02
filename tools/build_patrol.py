"""Make an interactive replay of independent patrols and downstream tests."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from article.layout import SITE
from guard_study import Guard
from PIL import Image
from sweep_compare import PATHS
from sweep_evidence import load_prob
from sweep_flights import BASE, ROOT, read, tiles, verify
from sweep_forecast import DEFAULT, MODES
from sweep_study import ARMS, load

from bevflight.model import Land
from bevflight.report import dumps
from bevflight.zurich import INDEX

WEB = ROOT / "docs"
PANELS = ("train", "district", "expansion")
VARIANTS = {"original": PATHS["corners"], **{k: v for k, v in PATHS.items() if k != "corners"}}


def packed(data):
    a = np.ascontiguousarray(data)
    blob = gzip.compress(a.tobytes(), compresslevel=6, mtime=0)
    if gzip.decompress(blob) != a.tobytes():
        raise ValueError("inexact data")
    return base64.b64encode(blob).decode()


def preview(path):
    with Image.open(path) as img:
        canvas = img.convert("RGB").resize((800, 800), Image.Resampling.LANCZOS)
    dst = BytesIO()
    canvas.save(dst, format="AVIF", quality=63, speed=6, max_threads=1)
    return "data:image/avif;base64," + base64.b64encode(dst.getvalue()).decode()


def forecast(raw):
    if raw.shape != (200, 200, 6) or raw.dtype != np.uint8:
        raise ValueError("six posterior bytes needed")
    mass = raw.sum(2).astype(int)
    if abs(mass - 255).max() > 3:
        raise ValueError("invalid probability mass")
    # The viewer shows the leading class and two exact, normalised scores.
    labels = raw.argmax(2)
    values = np.stack(
        [labels + 8 * (mass - 252), raw[..., INDEX[Land.WATER]], raw[..., INDEX[Land.ROAD]]]
    ).astype(np.uint8)
    if not (
        np.array_equal(labels, values[0] & 7)
        and np.array_equal(mass, (values[0].astype(int) >> 3) + 252)
    ):
        raise ValueError("preview changed the categorical scores")
    return packed(values)


def history(a, key, path, row, rolling):
    p = path / "first.npz" if rolling else a.histories / (key + ".npz")
    with np.load(p, allow_pickle=False) as d:
        if not rolling and str(d["source"]) != row["range_sha256"]:
            raise ValueError("mismatched observation ledger")
        first = d["first"]
    if not 0 < first.max() <= row["images"] < 256:
        raise ValueError("need 16-bit timestamps")
    return first


def patrol(a, key, name):
    folder = a.storage / VARIANTS[name]
    guard = Guard(int(VARIANTS[name].name)) if name.startswith("guard") else None
    row = verify(folder, key, rolling=name == "rolling", guard=guard)
    path = folder / key
    log = read(path / "log.json")
    first = history(a, key, path, row, name != "original")
    with np.load(path / "returns.npz", allow_pickle=False) as d:
        hits, z = d["hits"], d["top"]
    seen = hits > 0
    if hits.max() >= 256 or not np.array_equal(seen, first > 0):
        raise ValueError("unknown column mismatch")
    origin = int(np.floor(z[seen].min()))
    height = np.rint((z[seen] - origin) * 4)
    q = np.zeros(hits.shape, "<u2")
    q[seen] = height
    if abs(q[seen].astype(float) * 0.25 + origin - z[seen]).max() > 0.12501:
        raise ValueError("height display exceeded its rounding budget")
    lane = np.stack([first, hits, q & 255, q >> 8]).astype(np.uint8)
    r = row["row"]
    ticks = np.array(log["path"])
    # Display at 2 Hz, including the final stop. Capture times are unrounded.
    indices = np.unique(np.r_[np.arange(0, len(ticks), 5), len(ticks) - 1])
    track = np.rint(ticks[indices][:, [0, 1, 2, 4]] * [10, 10, 10, 1000]).astype("<i2")
    if (
        track[-1, 0] != round(r["time_s"] * 10)
        or abs(track.astype(float)[:, 1:3] * 0.1 - ticks[indices, 1:3]).max() > 0.051
    ):
        raise ValueError("trajectory quantisation")
    speed = np.linalg.norm(np.diff(ticks[:, 1:3], axis=0), axis=1) * 10
    encoded = np.rint(speed * 100).astype("<u2")
    if np.max(abs(speed - encoded / 100.0)) > 0.005001:
        raise ValueError("horizontal speed rounding")
    gate = {}
    if guard:
        # At integer observation times keep the exact sequence number, the
        # certified stop position, duration and prefix length. Permit data
        # do not represent a second actual flight.
        p = np.asarray(log["permits"], float)
        xy = np.rint(p[:, 5:7] * 10)
        braking = np.column_stack(
            [p[:, 0], xy, np.rint(p[:, 2] * 10), np.rint(p[:, 1] * 10), p[:, 3]]
        ).astype("<u2")
        if not np.array_equal(xy, braking[:, 1:3]) or np.any(braking[:, 0] != p[:, 0]):
            raise ValueError("position overflow")
        gate = dict(
            counts=row["guard"],
            permits=packed(braking),
            events=row["events"],
            fallbacks=row["fallbacks"],
        )
    return dict(
        **gate,
        speedTrace=packed(encoded),
        photo=preview(path / "mosaic.jpg"),
        lane=packed(lane),
        track=packed(track),
        origin=origin,
        cells=row["observed"],
        more=row["repeated"],
        points=row["readings"],
        cameras=[p["t"] for p in log["cameras"]],
        status=r["status"],
        duration=r["time_s"],
        replans=r["replans"],
        speed=r["cruise_target_mps"],
        km=round(r["distance_m"] / 1000, 3),
        safe=r["safe"],
        sha=row["rgb_sha256"],
        reversals=r["yaw_reversals_10deg"],
        comfort=round(r["comfort_rms"], 4),
        renewals=row.get("renewals", 0),
    )


def follow_run(a, panel, mode, name, version):
    root = a.cache / version / panel / mode
    row = read(root / (name + ".json"))
    result = read(BASE / version / "flights" / panel / (mode + ".json"))
    if row != result["cases"][name]:
        raise ValueError("flight metrics mismatch")
    with gzip.open(root / (name + ".json.gz"), "rt") as f:
        trace = json.load(f)
    ticks = np.array([t[:5] for t in trace["ticks"]])
    indices = np.unique(np.r_[np.arange(0, len(ticks), 2), len(ticks) - 1])
    track = np.rint(ticks[indices][:, [0, 1, 2, 4]] * [10, 10, 10, 1000]).astype("<i2")
    if (
        row["status"] != trace["metrics"]["status"]
        or row["chart"] != trace["chart_digest"]
        or abs(ticks[-1, 0] - row["time_s"]) > 1e-5
        or not row["safe"]
    ):
        raise ValueError("invalid sortie")
    share = row["within_20m_water" if row["group"] == "corridor" else "within_20m_road"]
    return dict(
        path=packed(track),
        replans=row["replans"],
        metres=row["distance_m"],
        share=share,
        elapsed=row["time_s"],
        ok=row["pass_mission"],
        status=row["status"],
    )


def build_one(a, panel, key):
    data = dict(key=key, panel=panel, surveys={}, cases={})
    stops = read(BASE / (panel + "-stops.json"))[key]
    data["stops"] = stops["corners"]
    data["blocked"] = stops["blocked"]
    for k in a.editions:
        data["surveys"][k] = patrol(a, key, k)
    if panel != "train" and not a.survey_only:
        for k, flight in data["surveys"].items():
            flight["forecasts"] = {
                m: forecast(load_prob(a.forecasts / VARIANTS[k] / panel / m, key)) for m in MODES
            }
        for name, item in load(panel).items():
            if item["task"]["tile"] != key:
                continue
            baseline = {m: follow_run(a, panel, m, name, Path()) for m in ARMS if m not in MODES}
            trials = {
                k: {m: follow_run(a, panel, m, name, VARIANTS[k]) for m in MODES}
                for k in a.editions
            }
            data["cases"][name] = dict(
                kind=item["group"],
                baseline=baseline,
                bySurvey=trials,
                speed=item["task"]["cruise_mps"],
                noise=item["perturb"],
                goal=item["task"]["goal"][:2],
            )
        if not data["cases"]:
            raise ValueError("no task on this tile")
    return data


def stamp(data):
    return hashlib.sha256(data.encode()).hexdigest()


def save(path, text, check=False):
    if check:
        if path.read_text() != text:
            raise ValueError("stale " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)


def build(a):
    all_rows = {}
    scripts = []
    index = dict(tiles={}, summary={}, cases={}, editions=a.editions, comparison={})
    if not a.survey_only:
        for k in a.editions:
            index["summary"][k] = {}
            for panel in PANELS[1:]:
                study = read(BASE / VARIANTS[k] / (panel + "-study.json"))
                index["summary"][k][panel] = dict(
                    flight=study["paired"],
                    miou={mode: s["miou"] for mode, s in study["measured"].items()},
                    coverage=study["coverage"],
                )
        if not a.preview:
            results = read(BASE / "comparison.json")["results"]
            for k in a.editions:
                held = results[
                    VARIANTS[k].as_posix()
                    if k == "rolling"
                    else "corners"
                    if k == "original"
                    else k
                ]
                index["comparison"][k] = dict(
                    held["held"],
                    common=held["recognition"]["relief"]["common"]["miou"],
                    commonN=held["recognition"]["relief"]["common"]["n"],
                    success=held["tasks"]["relief"]["passed"],
                )
    for panel in PANELS:
        for key in tiles(panel):
            if a.only and key not in a.only:
                continue
            path = a.web / "patrol" / (key + ".js")
            if a.reuse:
                text = path.read_text()
                doc = json.loads(
                    text.removeprefix("window.PATROLS['" + key + "']=").strip().removesuffix(";")
                )
            else:
                doc = build_one(a, panel, key)
                text = "window.PATROLS['" + key + "']=" + dumps(doc, compact=True) + ";\n"
                save(path, text, a.check)
            if doc["key"] != key or doc["panel"] != panel or key in all_rows:
                raise ValueError("mixed geographies")
            for name in doc["cases"]:
                index["cases"][panel + "-" + name] = [key, name]
            if list(doc["surveys"]) != a.editions:
                raise ValueError("incomplete telemetry")
            row = doc["surveys"]["original"]
            index["tiles"][key] = dict(
                scope=panel,
                designs=len(doc["surveys"]),
                seen=row["cells"],
                time=row["duration"],
                tasks=list(doc["cases"]),
                h=stamp(text)[:12],
            )
            all_rows[key] = stamp(text)
            scripts.append(text)
            print(key, len(text), len(doc["cases"]), flush=True)
    if not a.preview:
        if len(all_rows) != 45 or len(index["cases"]) != 48:
            raise ValueError("incomplete patrol catalogue")
        save(
            BASE / "exhibits.json",
            dumps(
                dict(
                    tile_sha256=all_rows,
                    task_count=len(index["cases"]),
                    patrols=len(all_rows) * len(a.editions),
                    controlled=len(index["cases"]) * (2 + 3 * len(a.editions)),
                )
            )
            + "\n",
            a.check,
        )
    intro = "window.PATROLS={};window.EXPEDITION=" + dumps(index, compact=True) + ";\n"
    save(a.web / "patrol-data.js", intro, a.check)
    if a.standalone:
        html = (WEB / "patrol.html").read_text()
        for file in ("lab.css", "patrol.css"):
            html = html.replace(
                f'<link rel="stylesheet" href="{file}">',
                "<style>" + (WEB / file).read_text() + "</style>",
            )
        html = html.replace(
            '<script src="patrol-data.js"></script>',
            "<script>"
            + intro
            + "".join(scripts)
            + "window.LIVE="
            + json.dumps(SITE)
            + ";</script>",
        )
        html = html.replace(
            '<script src="patrol.js"></script>',
            "<script>" + (WEB / "patrol.js").read_text() + "</script>",
        )
        save(a.standalone / "Zurich-Mapping-Flights.html", html, a.check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, default=ROOT / "runs/sweeps")
    p.add_argument("--histories", type=Path, default=ROOT / "runs/first-sighting")
    p.add_argument("--forecasts", type=Path, default=DEFAULT)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/sweep-flights")
    p.add_argument("--web", type=Path, default=WEB)
    p.add_argument("--standalone", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--editions", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--survey-only", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if (
        (a.only or a.editions != list(VARIANTS) or a.survey_only)
        and not a.preview
        or a.preview
        and a.web.resolve() == WEB.resolve()
    ):
        p.error("partial patrols need --preview and a separate preview directory")
    build(a)
