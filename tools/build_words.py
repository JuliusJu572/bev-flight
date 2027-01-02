"""Compare two simulated flights differing only by the requested water noun.

The page loads one area at a time. An offline file embeds all areas and
original WebP confirmations. Its recorded trajectory and camera data are
taken from the runs whose summaries appear in reports/hydro.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from article.layout import SITE
from hydrography import OUT, ROOT, digest, grids, locations, read
from PIL import Image
from water_pairs import DESIGN
from water_study import MODELS, SIDES, evaluate, inspect
from water_transfer import NEW, review

from bevflight.report import dumps
from bevflight.water import WaterOrder
from bevflight.water_cli import charts

REPEAT = ("neighbourhood", "ensemble")
ARMS = ("generic", "typed", "focused", "connected", *REPEAT)
WEB = ROOT / "docs"
MANIFEST = OUT / "exhibits.json"


def b64(data):
    return base64.b64encode(data).decode("ascii")


def packed(a):
    return b64(gzip.compress(np.ascontiguousarray(a).tobytes(), compresslevel=7, mtime=0))


def compact(data):
    return dumps(data, compact=True).replace("</", "<\\/")


def sha(raw):
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def write(path, text, check):
    if check:
        if not path.is_file() or path.read_text() != text:
            raise ValueError("stale " + str(path))
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)


def add_view(photos, source):
    binary = base64.b64decode(source, validate=True)
    key = hashlib.sha256(binary).hexdigest()[:20]
    if key in photos:
        if photos[key][0] != source:
            raise ValueError("duplicate image id")
        return key
    with Image.open(BytesIO(binary)) as im:
        if im.size != (512, 336) or im.format != "WEBP":
            raise ValueError("wrong inspection camera")
        buf = BytesIO()
        im.convert("RGB").resize((384, 252), Image.Resampling.LANCZOS).save(
            buf, format="AVIF", quality=56, speed=7, max_threads=1
        )
    photos[key] = (source, b64(buf.getvalue()))
    return key


def entry(r, path, photos):
    raw = json.loads(gzip.decompress(path.read_bytes()))
    frames = []
    for f in raw["proof"]:
        frames.append(
            dict(
                id=add_view(photos, f["photo"]),
                t=f["time"],
                p=round(f["prob"], 6),
                xy=np.round(f["pixel"], 3).tolist(),
                pan=round(float(f["angle"]), 5),
            )
        )
    t = np.asarray(raw["track"])
    if not np.allclose(np.arange(len(t)) * 0.1, t[:, 0], atol=1e-5):
        raise ValueError("invalid replay frequency")
    # Record every 0.1 s tick. Delta coding preserves the exact final time.
    values = np.rint(t[:, [1, 2, 3, 4]] * [10, 10, 10, 1000]).astype(int)
    delta = np.diff(values, axis=0, prepend=np.zeros((1, 4), dtype=int)).astype("<i2")
    if not np.array_equal(np.cumsum(delta.astype(int), axis=0), values):
        raise ValueError("trace overflow")
    if np.max(np.abs(t[:, :1] * 10 - np.rint(t[:, :1] * 10))) > 0.001:
        raise ValueError("tick rounding")
    cue = r["legs"][0]["landmark"] if r["legs"] else None
    steps = [[z["time"], z["turn"], z["metres"], bool(z["valid"])] for z in r["legs"]]
    return dict(
        path=packed(delta),
        end=r["metrics"]["time_s"],
        times=[z["time"] for z in raw["revisions"]],
        distance=round(r["metrics"]["distance_m"], 1),
        outcome=r["outcome"],
        passed=r["passed"],
        gap=None if r["typed_gap_m"] is None else round(r["typed_gap_m"], 3),
        status=r["status"],
        contact=not r["collision_free"],
        replans=r["metrics"]["replans"],
        cue=None
        if cue is None
        else dict(xy=cue["point"][:2], chart=round(cue["chart"], 6), score=round(cue["score"], 6)),
        legs=steps,
        proof=frames,
    )


def ortho(tile, folder):
    city = WEB / "atlas" / tile / "ortho.avif"
    if city.exists():
        return "atlas", "data:image/avif;base64," + b64(city.read_bytes())
    script = WEB / "cues" / (tile + ".js")
    file = script if script.exists() else folder / (tile + ".js")
    s = file.read_text()
    prefix = "window.cueItem(" + dumps(tile) + ","
    if not s.startswith(prefix) or not s.strip().endswith(");"):
        raise ValueError("wrong geographic image")
    data = json.loads(s.strip()[len(prefix) : -2])
    if not data.startswith("data:image/avif;base64,"):
        raise ValueError("wrong map type")
    return ("cues" if script.exists() else "embedded"), data


def example(a, tile, keys, records, labels, rows, area, names):
    images = {}
    terrain, data = ortho(tile, a.tiles)
    _, survey = charts(MODELS, area)
    cover = np.rint(survey.read(tile, (0, 0, 1000, 1000))[..., 1:4] * 100).astype(np.uint8)
    tilegrid = np.dstack((labels[tile], cover))
    body = dict(key=tile, grid=packed(tilegrid), cases={})
    for key in keys:
        pair = rows[key]
        prompt = {}
        cases = {}
        brief = {}
        for side in SIDES:
            cmd = WaterOrder.from_json(pair[side])
            prompt[side] = dict(
                zh=cmd.describe("zh"), en=cmd.describe("en"), kind=cmd.kind, raw=cmd.prompt
            )
        stem = key.removeprefix("new-")
        suffix = "" if key == stem else "new-"
        for method, r in records[suffix].items():
            scores = r["pairs"][stem]
            cases[method] = {}
            for side in SIDES:
                log = scores[side]
                path = a.cache / (suffix + method) / (stem + "-" + side + ".json.gz")
                check = inspect(log, pair[side], method, side, labels, path)
                if any(check[k] != log[k] for k in check):
                    raise ValueError("score verification failed " + key)
                cases[method][side] = entry(log, path, images)
            brief[method] = [scores[side]["outcome"] for side in SIDES]
        q = pair["asked"]
        names[key] = dict(
            tile=tile, kind=prompt["asked"]["kind"], foil=prompt["foil"]["kind"], results=brief
        )
        body["cases"][key] = dict(
            prompts=prompt,
            flights=cases,
            start=q["start"],
            heading=q["yaw_deg"],
            speed=q["speed"],
            scan=q["scan_m"],
            perturb=q["perturb"],
            seed=q["seed"],
        )
    web = dict(**body, images={i: "data:image/avif;base64," + pic[1] for i, pic in images.items()})
    if terrain == "embedded":
        web["ortho"] = data
    source = "window.WORDS['" + tile + "']=" + compact(web) + ";\n"
    write(a.web / "words" / (tile + ".js"), source, a.check)
    if a.standalone:
        offline = dict(
            **body,
            ortho=data,
            images={i: "data:image/webp;base64," + pic[0] for i, pic in images.items()},
        )
        script = "window.WORDS['" + tile + "']=" + compact(offline) + ";\n"
    else:
        script = ""
    return dict(
        storage=terrain, sha256=sha(source), photos=len(images), size=len(source.encode())
    ), script


def build(a):
    rows, records, panels, inputs = {}, {}, {}, {}
    total = 0
    labels = grids()
    area = locations()
    for group, design, arms in [("", DESIGN, a.preview or ARMS), ("new-", NEW, REPEAT)]:
        if group and a.preview:
            continue
        items = read(design)
        keys = [group + k for k in items]
        rows.update({group + k: v for k, v in items.items()})
        records[group] = {}
        for method in arms:
            file = OUT / (group + method + ".json")
            r = read(file)
            if (
                r["method"] != method
                or evaluate(r["pairs"]) != r["summary"]
                or set(items) != set(r["pairs"])
                or bool(r.get("experiment", {}).get("new_launch")) != bool(group)
            ):
                raise ValueError("incomplete experiment " + method)
            records[group][method] = r
            inputs[group + method] = digest(file)
        panels[group] = dict(
            keys=keys,
            arms=list(arms),
            tiles=len({r["asked"]["tile"] for r in items.values()}),
            summary={k: r["summary"] for k, r in records[group].items()},
        )
        total += len(items) * 2 * len(arms)
    names = {}
    groups = defaultdict(list)
    for k, row in rows.items():
        groups[row["asked"]["tile"]].append(k)
    bundle = []
    manifest = {}
    for tile, keys in sorted(groups.items()):
        meta, off = example(a, tile, keys, records, labels, rows, area[tile][0], names)
        bundle.append(off)
        manifest[tile] = meta
        print(tile, len(keys), meta["photos"], meta["size"], flush=True)
    index = dict(
        panels=panels,
        total=total,
        audit=read(OUT / "gate-audit.json")["cases"] if not a.preview else {},
        separation=review()["nearest_first_panel_m"],
        byTile=manifest,
        keys={k: names[k] for k in rows},
    )
    start = "window.WORDS={};window.WATER_STUDY=" + compact(index) + ";\n"
    write(a.web / "words-data.js", start, a.check)
    if not a.preview:
        write(
            MANIFEST,
            dumps(
                dict(
                    geography=manifest,
                    results=inputs,
                    index=sha(start),
                    pairs=len(names),
                    flights=total,
                )
            )
            + "\n",
            a.check,
        )
    if a.standalone:
        html = (WEB / "words.html").read_text()
        for name in ["lab.css", "words.css"]:
            html = html.replace(
                '<link rel="stylesheet" href="' + name + '">',
                "<style>" + (WEB / name).read_text() + "</style>",
            )
        html = html.replace(
            '<script src="words-data.js"></script>',
            "<script>" + start + "".join(bundle) + "window.LIVE=" + compact(SITE) + ";</script>",
        )
        html = html.replace(
            '<script src="words.js"></script>',
            "<script>" + (WEB / "words.js").read_text() + "</script>",
        )
        write(a.standalone / "Zurich-Water-Words.html", html, a.check)
    print(
        len(names),
        "pairs",
        total,
        "flights",
        sum(z["size"] for z in manifest.values()),
        "bytes",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/water-pairs")
    p.add_argument("--web", type=Path, default=WEB)
    p.add_argument("--tiles", type=Path, default=ROOT / "runs/landmarks/cues")
    p.add_argument("--standalone", type=Path)
    p.add_argument("--preview", nargs="+", choices=ARMS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.preview and a.web.resolve() == WEB.resolve():
        p.error("run a draft in a separate directory")
    build(a)
