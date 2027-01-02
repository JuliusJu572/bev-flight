"""Stream released swissBUILDINGS3D CityGML faces into local metre-based tiles.

Read the typed LoD2 surfaces once. Do not also draw the duplicated lod2Solid.
Keep true, vertical walls and overhangs, including multiple heights per x,y.
A working set holds one archive member chunk and one output shard at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import mapbox_earcut
import numpy as np

from bevflight.zurich import BLIND, HELD, MORE, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

TILES = (*TRAIN, *MORE, *EXPANSION, *HELD, *BLIND, *RESERVE, *EXTENT)
END = b"</core:cityObjectMember>"
FACES = re.compile(rb"<bldg:(Roof|Wall)Surface\b[^>]*>(.*?)</bldg:\1Surface>", re.S)
POLYGONS = re.compile(rb"<gml:Polygon\b[^>]*>(.*?)</gml:Polygon>", re.S)
RINGS = re.compile(rb"<gml:posList(?: [^>]*)?>([^<]+)</gml:posList>")
BASE = re.compile(rb'name="GELAENDEPUNKT">\s*<gen:value>([-.0-9]+)</gen:value>')
RECORD = np.dtype([("vertices", "<u2", (3, 3)), ("style", "u1"), ("floor", "<u2")])
PAD = 128


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get(directory, key, meta):
    path = directory / (key + ".zip")
    if not path.exists():
        temp = path.with_suffix(".partial")
        with (
            urllib.request.urlopen(meta["url"], timeout=160) as response,
            temp.open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream, 1024 * 1024)
        if digest(temp) != meta["sha256"]:
            raise ValueError(f"incomplete geometry archive {key}")
        temp.replace(path)
    if digest(path) != meta["sha256"]:
        raise ValueError(f"unexpected data for {key}")
    return path


def members(stream):
    """The release uses one building per cityObjectMember, never expand a DOM."""
    rest = b""
    while part := stream.read(2**20):
        batch = (rest + part).split(END)
        rest = batch.pop()
        yield from batch
        # The final, very large style index binds uniform X3D materials
        # to the surfaces that were already streamed. It has no geometry.
        if rest.lstrip().startswith(b"<app:appearanceMember>"):
            return
        if len(rest) > 32 * 2**20:
            raise ValueError("unrecognised or oversized CityGML record")
    if b"<core:cityObjectMember>" in rest:
        raise ValueError("truncated CityGML member")


def tessellate(polygon, wall):
    rings = []
    for data in RINGS.findall(polygon):
        pts = np.fromstring(data, sep=" ", dtype=np.float64).reshape(-1, 3)
        if len(pts) > 1 and (pts[0] == pts[-1]).all():
            pts = pts[:-1]
        if len(pts) >= 3:
            rings.append(pts)
    if not rings:
        return None
    outer = rings[0]
    if len(outer) == 3 and len(rings) == 1:
        return outer[None]
    points = np.concatenate(rings) if len(rings) > 1 else outer
    # Orthogonal projection on the dominant coordinate plane. Only the ear
    # finder works in 2D. The returned vertices retain full survey geometry.
    normal = np.zeros(3)
    for i, j in ((1, 2), (2, 0), (0, 1)):
        normal[3 - i - j] = (
            np.dot(outer[:-1, i], outer[1:, j])
            - np.dot(outer[1:, i], outer[:-1, j])
            + outer[-1, i] * outer[0, j]
            - outer[-1, j] * outer[0, i]
        )
    drop = int(np.argmax(abs(normal)))
    if abs(normal[drop]) < 1e-7:
        return None
    planar = np.ascontiguousarray(points[:, ((drop + 1) % 3, (drop + 2) % 3)])
    indices = mapbox_earcut.triangulate_float64(
        planar, np.cumsum([len(r) for r in rings], dtype=np.uint32)
    )
    if not len(indices):
        return None
    return points[indices.reshape(-1, 3)]


def slabs(record, focus):
    faces = FACES.findall(record)
    if not faces:
        return
    first = RINGS.search(faces[0][1])
    if first is None:
        return
    xy = np.fromstring(first[1], sep=" ", count=2, dtype=np.float64)
    origin = tuple(np.floor(xy / 1000).astype(int))
    # Buildings intersecting a boundary can start in an adjacent kilometre.
    candidates = focus.get(origin)
    if not candidates:
        return
    floor = BASE.search(record)
    style = (zlib.crc32(first[1]) % 63) + 1
    groups = defaultdict(list)
    for kind, face in faces:
        wall = kind == b"Wall"
        for body in POLYGONS.findall(face):
            triangles = tessellate(body, wall)
            if triangles is not None:
                groups[style if wall else 0].append(triangles)
    if not groups:
        return
    tris = np.concatenate([np.concatenate(v) for v in groups.values()])
    materials = np.concatenate([np.full(sum(map(len, v)), k, np.uint8) for k, v in groups.items()])
    base = round(float(floor[1]) * 32) if floor else round(tris[:, :, 2].min() * 32)
    lo, hi = tris.min((0, 1)), tris.max((0, 1))
    for tile, x, y in candidates:
        if hi[0] < x - PAD or lo[0] > x + 1000 + PAD or hi[1] < y - PAD or lo[1] > y + 1000 + PAD:
            continue
        vertices = np.rint((tris - [x - 512, y - 512, 0]) * 32)
        ok = (vertices.min((1, 2)) >= 0) & (vertices.max((1, 2)) <= 65535)
        if not ok.any():
            continue
        out = np.empty(int(ok.sum()), RECORD)
        out["vertices"] = vertices[ok]
        out["style"] = materials[ok]
        out["floor"] = min(65535, max(0, base))
        yield tile, out


def split(path, out, targets):
    focus = defaultdict(list)
    for tile in targets:
        a, b = map(int, tile.split("-"))
        for i in range(a - 1, a + 2):
            for j in range(b - 1, b + 2):
                focus[i, j].append((tile, a * 1000, b * 1000))
    out.mkdir(parents=True, exist_ok=True)
    streams = {}
    count = 0
    try:
        with ZipFile(path) as z:
            (gml,) = [k for k in z.namelist() if k.endswith(".gml")]
            with z.open(gml) as stream:
                for record in members(stream):
                    for key, data in slabs(record, focus):
                        if key not in streams:
                            streams[key] = (out / (key + ".dat")).open("wb")
                        streams[key].write(data.tobytes())
                        count += len(data)
    finally:
        for f in streams.values():
            f.close()
    (out / "done.json").write_text(json.dumps(sorted(targets)))
    print(path.stem, len(streams), "tiles", count, "triangles before de-duplication", flush=True)


def combine(parts, out, tile):
    arrays = [np.fromfile(f, RECORD) for p in parts if (f := p / (tile + ".dat")).exists()]
    if not arrays:
        raise ValueError(f"no buildings on {tile}")
    packed = np.concatenate(arrays)
    v = packed["vertices"].astype(np.uint64)
    code = (v[:, :, 0] << 32) + (v[:, :, 1] << 16) + v[:, :, 2]
    key = np.sort(code, axis=1)
    _, idx = np.unique(key, axis=0, return_index=True)
    packed = packed[np.sort(idx)]
    # Eliminate triangles collapsed by quantisation.
    a, b, c = np.moveaxis(packed["vertices"].astype(np.float32), 1, 0)
    packed = packed[(np.cross(b - a, c - a) != 0).any(1)]
    root = out / tile
    root.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        root / "buildings.npz",
        vertices=packed["vertices"],
        material=packed["style"],
        base=packed["floor"],
    )
    return dict(
        triangles=len(packed),
        walls=int((packed["style"] > 0).sum()),
        bytes=(root / "buildings.npz").stat().st_size,
        sha256=digest(root / "buildings.npz"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("runs/lod2"))
    p.add_argument("--out", type=Path, default=Path("runs/geometry"))
    p.add_argument("--inventory", type=Path, default=Path("reports/zurich-buildings.json"))
    p.add_argument("--tiles", nargs="+", choices=TILES, default=TILES)
    p.add_argument("--sheets", nargs="+")
    p.add_argument("--split-only", action="store_true")
    a = p.parse_args()
    catalog = json.loads(a.inventory.read_text())["assets"]
    entries = a.sheets or list(catalog)
    a.raw.mkdir(exist_ok=True, parents=True)
    shards = []
    for key in entries:
        path = get(a.raw, key, catalog[key])
        folder = a.raw / "shards" / key
        done = folder / "done.json"
        if not done.exists() or not set(a.tiles) <= set(json.loads(done.read_text())):
            if folder.exists():
                for f in folder.glob("*.dat"):
                    f.unlink()
                done.unlink(missing_ok=True)
            split(path, folder, a.tiles)
        shards.append(folder)
    if a.split_only:
        return
    meta = {t: combine(shards, a.out, t) for t in a.tiles}
    (a.out / "geometry.json").write_text(
        json.dumps(
            dict(credit="©swisstopo", sheets=entries, tiles=meta), indent=2, ensure_ascii=False
        )
        + "\n"
    )
    print(len(meta), "packed CityGML tiles", sum(v["bytes"] for v in meta.values()), "bytes")


if __name__ == "__main__":
    main()
