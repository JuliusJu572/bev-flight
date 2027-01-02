"""Read an optional Zürich cantonal land-cover prior, separate from flight labels.

Keep area fractions for broad surface categories only. No building identifiers,
names, individual properties, ground truth rasters or flight requests are inputs.
This layer never goes into training, obstacle heights or simulation scores.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://maps.zh.ch/wfs/OGDZHWFS"
NAME = "ogd-0401_arv_basis_avzh_bodenbedeckung_f"
CREDIT = "Kanton Zürich, GIS-ZH · AV MOpublic, Bodenbedeckung · 401.1"
SOURCES = ["https://geolion.zh.ch/geodatensatz/1485", "https://geolion.zh.ch/geodatenservice/2030"]
KINDS = ("street", "flowing", "still", "basin", "path", "woodland", "roof")


def extent(key):
    if not re.fullmatch("[0-9]{4}-[0-9]{4}", key):
        raise ValueError("invalid tile")
    x, y = (int(q) * 1000 for q in key.split("-"))
    if not (2670000 <= x < 2700000 and 1240000 <= y < 1265000):
        raise ValueError("outside area")
    return x, y


def request_url(key):
    x, y = extent(key)
    params = dict(
        SERVICE="WFS",
        REQUEST="GetFeature",
        VERSION="2.0.0",
        TYPENAMES="ms:" + NAME,
        OUTPUTFORMAT="application/json; subtype=geojson",
        COUNT=15000,
        SRSNAME="EPSG:2056",
        BBOX=f"{x},{y},{x + 1000},{y + 1000},EPSG:2056",
        PROPERTYNAME="geometry,artchid,artzhid",
    )
    return URL + "?" + urllib.parse.urlencode(params)


def validate(doc):
    if doc.get("name") != NAME or not doc["crs"]["properties"]["name"].endswith("::2056"):
        raise ValueError("unexpected service or coordinate system")
    if len(doc["features"]) != int(doc["numberMatched"]) or not doc["features"]:
        raise ValueError("empty or truncated data")
    return doc


def acquire(cache, key):
    path = cache / (key + ".geojson.gz")
    url = request_url(key)
    if path.exists():
        raw = gzip.decompress(path.read_bytes())
        doc = validate(json.loads(raw))
    else:
        cache.mkdir(exist_ok=True, parents=True)
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=90) as response:
                    raw = response.read()
                if raw.startswith(b"\x1f\x8b"):
                    raw = gzip.decompress(raw)
                doc = validate(json.loads(raw))
                break
            except (OSError, EOFError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        temp = path.with_suffix(".part")
        temp.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
        temp.replace(path)
    return doc, dict(
        url=url, source_sha256=hashlib.sha256(raw).hexdigest(), features=len(doc["features"])
    )


def category(federal, canton):
    if federal == 1:
        return "street" if canton == 8 else "path"
    return {0: "roof", 6: "basin", 14: "still", 15: "flowing", 17: "woodland"}.get(federal)


def convert(doc, key):
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely import make_valid
    from shapely.geometry import box, shape

    x, y = extent(key)
    bounds = box(x, y, x + 1000, y + 1000)
    parts = {n: [] for n in KINDS}
    for f in doc["features"]:
        prop = f["properties"]
        kind = category(prop["artchid"], prop["artzhid"])
        if kind is None:
            continue
        g = shape(f["geometry"])
        if not g.is_valid:
            g = make_valid(g)
        a = g.intersection(bounds)
        if not a.is_empty and a.area > 0:
            parts[kind].append(a)
    # Rasterize each class independently on a 50 cm grid and pool each 10x10
    # footprint. Coordinates in the output increase east and north.
    out = np.zeros((200, 200, len(KINDS)), np.uint8)
    for i, k in enumerate(KINDS):
        if not parts[k]:
            continue
        px = rasterize(
            parts[k], (2000, 2000), transform=from_origin(x, y + 1000, 0.5, 0.5), dtype="uint8"
        )
        out[:, :, i] = px[::-1].reshape(200, 10, 200, 10).sum(axis=(1, 3))
    if not out.any() or out.max() > 100:
        raise ValueError("invalid cover")
    return out


def default_tiles():
    root = ROOT / "reports"
    files = ["commands-north", "commands-field", "commands-transfer", "command-tasks"]
    return list(
        dict.fromkeys(
            q["tile"]
            for file in files
            for q in json.loads((root / (file + ".json")).read_text()).values()
        )
    )


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/canton")
    p.add_argument("--out", type=Path, default=ROOT / "runs/cover")
    p.add_argument("--tiles", nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        from bevflight.vision.cover import Cover

        source = Cover(a.out)
        for key in source.keys:
            source.read(key, (0, 0, 1000, 1000))
        print("verified", len(source.keys))
        return
    a.out.mkdir(exist_ok=True, parents=True)
    info = {}
    for key in a.tiles or default_tiles():
        doc, desc = acquire(a.cache, key)
        out = convert(doc, key)
        dst = a.out / (key + ".npz")
        np.savez_compressed(dst, cover=out)
        info[key] = dict(**desc, sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
        print(key, len(doc["features"]), int(out.sum()), flush=True)
    meta = dict(
        source=CREDIT,
        links=SOURCES,
        kind=KINDS,
        format=1,
        crs="EPSG:2056",
        unit="percent area",
        tiles=info,
    )
    (a.out / "tiles.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    run()
