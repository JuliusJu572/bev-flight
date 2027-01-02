"""Publish a paired audit of the four geographic policies for visual prompts.

Each trace comes from a real closed-loop trial. A compact web set contains
every failure and a deterministic set of controls. The optional offline
folder contains every request. Overlays are reconstructed AFTER scoring.
Nothing in this module is imported by the simulator or the policy.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from active_study import MODELS, ROOT, source
from cue_outcomes import reason
from cue_statistics import SCOPES, source_report
from east_panel import EAST
from field_trial import load
from PIL import Image
from registered_study import WEIGHTS
from survey_study import SURVEY
from topology_study import ALL, FINAL, PANELS
from valley_study import AERIAL, COVER, REPEAT

from bevflight.command import Request
from bevflight.report import dumps
from bevflight.vision.chart import Chart
from bevflight.vision.cover import Cover, SurveyGuide
from bevflight.vision.registration import RegisteredGuide, Registration
from bevflight.vision.topology import TopologyGuide

WEB = ROOT / "docs"
STUDY = ROOT / "reports/cue-exhibits.json"
CONFIGS = ALL
PREFIX = {"north": "n", "south": "s", "west": "w"}
ASSETS = ROOT / "src/bevflight"
ORDER = ("building", "tree", "road", "water", "sequence", "absent")
VERSION = 2


def b64(payload):
    return base64.b64encode(payload).decode("ascii")


def short(x):
    return None if x is None else round(float(x), 4)


def trace_path(root, arm, panel, key):
    if panel in FINAL or arm == "topology":
        folder = root / "connected" / arm / panel
    elif arm == "registered":
        folder = root / "registered-flights" / panel
    elif panel in REPEAT:
        folder = root / "valley-flights" / arm / panel
    else:
        folder = root / ("canton-flights" if arm == "survey" else "active") / panel
    return folder / (key + ".json.gz")


def short_track(z):
    t = np.asarray(z["ticks"], dtype=float)
    i = np.unique(np.r_[np.arange(0, len(t), 5), len(t) - 1])
    if not np.allclose(t[:, 0], np.arange(len(t)) * 0.1):
        raise ValueError("unexpected sample frequency")
    return np.rint(t[i, :5] * [10, 10, 10, 10, 1000]).astype(int).tolist()


def assign(records, kind, prefix):
    counts = {}
    for k in CONFIGS[: len(records)]:
        counts[k] = dict(passed=0, positive=0, stopped=0, negative=0, unsafe=0)
    for key, table in kind.items():
        if not key.startswith(prefix):
            continue
        for arm, r in zip(counts, table["scores"], strict=True):
            s = counts[arm]
            stop = table["group"] == "absent"
            s["negative" if stop else "positive"] += 1
            s["stopped" if stop else "passed"] += int(r["result"] == "pass")
            s["unsafe"] += int(not r["safe"])
    return counts


def describe(key, record):
    r = record
    flight = r["flight"]
    return dict(
        result=reason(key, r),
        status=r["status"],
        safe=bool(flight["safe"]),
        gap=short(r["reference_distance_m"]),
        elapsed=short(flight["time_s"]),
        trigger=short(r["legs"][0]["time"]) if r["legs"] else None,
        distance=short(flight["distance_m"]),
        replans=flight["replans"],
        scans=flight["observations"],
        final=[short(q) for q in r["end"]],
    )


def check_trace(z, r, key):
    if (
        z["scene"] != key
        or z["metrics"]["status"] != r["status"]
        or z["metrics"]["seed"] != r["request"]["seed"]
        or not np.allclose(z["start"], r["request"]["start"])
        or not np.allclose(z["ticks"][-1][1:4], r["end"], atol=0.001)
        or len(z["maps"]) != r["flight"]["observations"]
        or len(z["maps"]) != len(z["feeds"])
        or abs(z["ticks"][-1][0] - r["flight"]["time_s"]) > 0.0001
    ):
        raise ValueError("record does not match flight log " + key)


def collect(view, r, assets):
    def photo(payload, ext):
        data = base64.b64decode(payload, validate=True)
        label = hashlib.sha256(data).hexdigest()[:20]
        mime = "image/" + ext
        with Image.open(BytesIO(data)) as im:
            if (
                im.size != ((512, 336) if ext == "webp" else (288, 128))
                or im.format != ext.upper()
            ):
                raise ValueError("unexpected camera input")
            im.verify()
        body = "data:" + mime + ";base64," + payload
        if assets.setdefault(label, body) != body:
            raise ValueError("asset mismatch")
        return label

    frames = []
    for ev in view.get("confirmation", []):
        xy = ev["pixel"]
        if xy is not None and not (0 <= xy[0] < 512 and 0 <= xy[1] < 336):
            raise ValueError("wrong image bounds")
        frames.append(
            dict(
                time=ev["time"],
                p=short(ev["prob"]),
                uv=None if xy is None else [short(z) for z in xy],
                angle=short(ev["angle"]),
                height=short(ev["height"]),
                image=photo(ev["photo"], "webp"),
            )
        )
    if len(frames) != (3 if r["legs"] else 0):
        raise ValueError("wrong confirmation count")
    triggers = []
    for step in r["legs"]:
        triggers.append(
            dict(
                time=step["time"],
                turn=step["turn"],
                length=step["metres"],
                actual=short(step["along_m"]),
                angle=short(step["error_deg"]),
                aligned=short(step["aligned_s"]),
                valid=step["valid"],
            )
        )
    candidate = None
    glance = None
    if triggers:
        pt = r["legs"][0]["landmark"]
        candidate = dict(
            point=[short(v) for v in pt["point"]],
            source=pt["source"],
            **{k: short(pt.get(k)) for k in ("base", "observed", "chart", "support", "score")},
        )
    else:
        # An unconfirmed cue must not be illustrated with a fabricated lock.
        # Retain the actual front/down strip at the highest vote count.
        first = {s["time"]: int(s["hits"]) for s in view["search"]}
        j = max(
            range(len(view["feeds"])), key=lambda i: (first.get(view["maps"][i]["time"], 0), i)
        )
        stamp = view["maps"][j]["time"]
        glance = dict(time=stamp, hits=first.get(stamp, 0), image=photo(view["feeds"][j], "png"))
    return dict(
        track=short_track(view),
        legs=triggers,
        pin=candidate,
        proof=frames,
        glance=glance,
        plans=[[e["time"], e["reason"]] for e in view["events"]],
    )


@lru_cache(maxsize=3)
def guides(section):
    if section == "east":
        q, cover = Chart(MODELS / "east"), Cover(MODELS / "east-cover")
    elif section == "valley":
        q, cover = Chart(AERIAL), Cover(COVER)
    else:
        q, cover = Chart(MODELS / section), Cover(SURVEY)
    reg = Registration(WEIGHTS)
    return q, SurveyGuide(q, cover), RegisteredGuide(q, cover, reg), TopologyGuide(q, cover, reg)


def layers(panel, req, views, streams):
    gs = guides("east" if panel in FINAL else "valley" if panel in REPEAT else source(panel))
    west, south, east, north = req.route().crop
    g = views[0]["grid"]
    ny, nx = g["height"], g["width"]
    if not (
        (g["x0"], g["y0"]) == (west + 2.5, south + 2.5)
        and (nx * 5, ny * 5) == (east - west, north - south)
        and all(
            z["grid"] == g and z["truth"]["labels"] == views[0]["truth"]["labels"] for z in views
        )
    ):
        raise ValueError("map alignment")
    cue = req.order.cue
    mask = np.asarray(views[0]["truth"]["labels"]).reshape(ny, nx) == cue
    planes = [mask.astype("uint8")]
    yi, xi = np.nonzero(mask)
    for t, stream, q in zip(views, streams, gs[: len(views)], strict=True):
        score = q.probability(req.tile, (west, south, east, north), cue)
        if t["chart_digest"] != q.digest:
            raise ValueError("changed chart")
        pin = stream["pin"]
        if pin is not None:
            x, y, _ = pin["point"]
            if (
                pin["chart"] is not None
                and abs(pin["chart"] - score[int((y - south) // 5), int((x - west) // 5)]) > 1.0e-4
            ):
                raise ValueError("unmatched map lookup")
            if len(xi):
                dx = np.maximum(0, np.abs(west + 2.5 + 5 * xi - x) - 2.5)
                dy = np.maximum(0, np.abs(south + 2.5 + 5 * yi - y) - 2.5)
                pin["check_m"] = short(np.hypot(dx, dy).min())
        planes.append(np.rint(255 * score).astype("uint8"))
    data = np.stack(planes)
    return dict(
        bounds=[west, south, east, north],
        mask=b64(gzip.compress(data.tobytes(), mtime=0)),
        width=nx,
        height=ny,
    )


def build_one(args, panel, key, rows):
    req = Request.from_json(rows[0]["request"])
    logs = []
    photos = {}
    streams = []
    for arm, r in zip(CONFIGS[: len(rows)], rows, strict=True):
        f = trace_path(args.cache, arm, panel, key)
        if r.get("archive") and hashlib.sha256(f.read_bytes()).hexdigest() != r["archive"]:
            raise ValueError("flight file changed")
        with gzip.open(f, "rt", encoding="utf8") as src:
            z = json.load(src)
        check_trace(z, r, key)
        logs.append(z)
        streams.append(collect(z, r, photos))
    maps = layers(panel, req, logs, streams)
    for row, s in zip(rows, streams, strict=True):
        if s["pin"] and short(row["reference_distance_m"]) != s["pin"].get("check_m"):
            raise ValueError("wrong reference distance")
    return dict(
        views=streams, grid=maps, start=req.start, stop=logs[0]["search"][0]["goal"], photos=photos
    )


def write_script(folder, key, obj):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + ".js")
    src = "window.cueItem(" + dumps(key) + "," + dumps(obj, compact=True) + ");\n"
    path.write_text(src, encoding="utf8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish_tile(args, tile):
    city = WEB / "atlas" / tile / "ortho.avif"
    if city.exists():
        return "data:image/avif;base64," + b64(city.read_bytes())
    src = (args.east if tile in EAST else args.valley) / tile / "ortho.jpg"
    with Image.open(src) as im:
        buf = BytesIO()
        im.convert("RGB").resize((1280, 1280), Image.Resampling.LANCZOS).save(
            buf, "AVIF", quality=67, speed=7, max_threads=1
        )
    return "data:image/avif;base64," + b64(buf.getvalue())


def html(index, local):
    s = (ASSETS / "cues.html").read_text(encoding="utf8")
    style = (ASSETS / "cues.css").read_text()
    js = (ASSETS / "cues.js").read_text()
    return (
        s.replace("__STYLE__", style)
        .replace("__INDEX__", dumps(dict(index, local=local), compact=True).replace("</", "<\\/"))
        .replace("__LOGIC__", js)
    )


def validate(row, shortlist):
    d = row["scores"]
    if any(i["result"] != "pass" for i in d) and row["id"] not in shortlist:
        raise ValueError("omitted failure")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("runs"))
    p.add_argument("--valley", type=Path, default=Path("runs/valley"))
    p.add_argument("--east", type=Path, default=Path("runs/east"))
    p.add_argument("--out", type=Path, default=WEB)
    p.add_argument("--offline", type=Path)
    p.add_argument("--only", nargs="+", choices=PANELS)
    p.add_argument("--pair", action="store_true")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    partial = bool(a.pair or a.only)
    if partial and a.out.resolve() == WEB.resolve():
        p.error("use a separate preview directory for a partial study")
    arms = CONFIGS[:2] if a.pair else CONFIGS
    site = a.out / "cues"
    full = a.offline / "cues" if a.offline else None
    dest = a.out / "cues.html"
    rows = {}
    hashes = {}
    packaged = {}
    sums = {}
    selected = []
    examples = set()
    tiles = set()
    for group, panels in SCOPES.items():
        batch = {}
        for panel in panels:
            if a.only and panel not in a.only:
                continue
            inputs = [load(source_report(panel, arm))["cases"] for arm in arms]
            for k in inputs[0]:
                samples = [s[k] for s in inputs]
                if not all(s["request"] == samples[0]["request"] for s in samples):
                    raise ValueError("different launch")
                req = Request.from_json(samples[0]["request"])
                family = k.split("-")[0]
                key = panel + "-" + k
                row = dict(
                    id=key,
                    scope=group,
                    panel=panel,
                    case=k,
                    group=family,
                    tile=req.tile,
                    cue=req.order.cue.name.lower(),
                    speed=req.speed,
                    noisy=req.perturb,
                    text=[req.order.describe(lang) for lang in ["zh", "en"]],
                    scan=req.scan_m,
                    truth_absent=family == "absent",
                    scores=[describe(k, r) for r in samples],
                )
                example = (group, family)
                ok = all(q["result"] == "pass" for q in row["scores"])
                show = not ok or example not in examples
                if ok:
                    examples.add(example)
                if show:
                    selected.append(key)
                rows[key] = row
                batch[key] = row
                if not show and not full:
                    continue
                tiles.add(req.tile)
                if a.check or a.reuse:
                    if full:
                        packaged[key] = hashlib.sha256(
                            (full / (key + ".js")).read_bytes()
                        ).hexdigest()
                    if show:
                        hashes[key] = hashlib.sha256(
                            (site / (key + ".js")).read_bytes()
                        ).hexdigest()
                    continue
                body = build_one(a, panel, k, samples)
                if show:
                    hashes[key] = write_script(site, key, body)
                if full:
                    packaged[key] = write_script(full, key, body)
                print(key, len(body["photos"]), flush=True)
        if batch:
            sums[group] = assign(arms, batch, "")
    if not rows or (not partial and len(rows) != 576):
        raise ValueError("unexpected inventory")
    for r in rows.values():
        validate(r, selected)
    for tile in sorted(tiles):
        if a.check or a.reuse:
            if full:
                packaged[tile] = hashlib.sha256((full / (tile + ".js")).read_bytes()).hexdigest()
            continue
        online = any(rows[k]["tile"] == tile for k in selected)
        if full or (online and not (WEB / "atlas" / tile / "ortho.avif").exists()):
            url = publish_tile(a, tile)
            if full:
                packaged[tile] = write_script(full, tile, url)
            if online and not (WEB / "atlas" / tile / "ortho.avif").exists():
                write_script(site, tile, url)
    index = dict(
        version=VERSION,
        arm=arms,
        summary=sums,
        rows=rows,
        selected=selected,
        localTiles=sorted(
            {r["tile"] for r in rows.values()}
            - {t.name for t in (WEB / "atlas").iterdir() if t.is_dir()}
        ),
    )
    if (a.check or a.reuse) and not partial and load(STUDY)["sha256"] != hashes:
        raise ValueError("web exhibits changed")
    if full:
        if any(packaged[k] != h for k, h in hashes.items()):
            raise ValueError("online and offline evidence differ")
        inventory = a.offline / "files.json"
        if a.check or a.reuse:
            if packaged != load(inventory):
                raise ValueError("local files changed")
        else:
            inventory.write_text(dumps(packaged) + "\n", encoding="utf8")
    if a.check:
        if full and (a.offline / "Zurich-Landmark-Audit.html").read_text(encoding="utf8") != html(
            index, True
        ):
            raise ValueError("local page stale")
        if dest.read_text() != html(index, False):
            raise ValueError("web report stale")
    else:
        a.out.mkdir(exist_ok=True, parents=True)
        dest.write_text(html(index, False), encoding="utf8")
        if full:
            a.offline.mkdir(exist_ok=True, parents=True)
            (a.offline / "Zurich-Landmark-Audit.html").write_text(
                html(index, True), encoding="utf8"
            )
        if not partial:
            STUDY.write_text(
                dumps(dict(count=len(rows), summary=sums, selected=selected, sha256=hashes)) + "\n"
            )
    print("panels", len(rows), "exhibited", len(selected), "arms", len(arms))


if __name__ == "__main__":
    main()
