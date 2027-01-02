"""Prepare the measured 5 m cells for a bilingual split-screen map audit.

The display preserves exact stored water mass and the eight-way argmax on
every observed cell. Other probabilities are deliberately not reconstructed.
The thumbnail is a preview of the actual observed mosaic, never a target.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from article.layout import SITE
from city_survey import all_records, settings
from fused_maps import OUT, OUTPUT, ROOT, digest, read
from hydrography import locations
from PIL import Image
from score_alignment import CLASS, ORDER, SUMMARY
from shore_quality import DEST, METHODS, SPECIALISTS

from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile

WEB = ROOT / "docs"
PAGE = "Zurich-Water-Map.html"
CHANNELS = 1 + 4 * len(METHODS)


def preview(file):
    with Image.open(file) as im:
        thumb = im.convert("RGB").resize((760, 760), Image.Resampling.LANCZOS)
    out = BytesIO()
    thumb.save(out, format="AVIF", quality=60, speed=6, max_threads=1)
    return "data:image/avif;base64," + base64.b64encode(out.getvalue()).decode()


def pack(p):
    u = p.astype(np.int16)
    if p.dtype != np.uint8 or p.shape != (200, 200, 8):
        raise ValueError("bad posterior archive")
    mass = u[..., :6].sum(-1)
    seen = mass == 255
    typed = np.stack((u[..., 6], u[..., 7], u[..., 3] - u[..., 6] - u[..., 7]))
    typed[:, ~seen] = 0
    if np.any(typed < 0) or np.any(p[~seen, :6] != 42) or np.any(p[~seen, 6:] != 0):
        raise ValueError("out of range")
    all_prob = np.concatenate([u[..., ORDER].transpose(2, 0, 1), typed])
    cls = all_prob.argmax(0)
    cls[~seen] = 255
    return np.concatenate((cls[None], typed), axis=0).astype(np.uint8), seen


def focus(y, planes):
    import cv2

    # A conspicuous recovery site, defined after the flights for illustration.
    # Candidates are all available to the reader, including entire missed tiles.
    base = planes[METHODS.index("joint")][0]
    after = planes[METHODS.index("context")][0]
    for mask in (
        (y == 7) & (base != 7) & (after == 7),
        (y == 7),
        (after == 7),
        (y == 5),
        (y == 6),
        (y == 3),
    ):
        if mask.any():
            count = cv2.boxFilter(mask.astype(np.float32), -1, (13, 13), normalize=False)
            middle = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            i = np.argmax((count + 0.5 * middle) * mask)
            return int(i)
    return int(np.flatnonzero(y != 255)[np.sum(y != 255) // 2])


def make(a, key, records, results):
    folder, card = records[key]
    panel, signature = locations()[key]
    root = getattr(a, panel)
    pic = a.storage / folder / key / "mosaic.jpg"
    if signature != digest(root / key / "reference.npz") or digest(pic) != card["rgb_sha256"]:
        raise ValueError("changed imagery or reference")
    scene = load_mesh_tile(root, key, render=False)
    with np.load(OUT / "subtypes.npz", allow_pickle=False) as f:
        sub = f[key]
    raw = CLASS[scene.semantic]
    if not np.array_equal(raw == 3, sub > 0):
        raise ValueError("unmatched subtypes")
    truth = np.where(raw > 3, raw - 1, raw).astype(np.uint8)
    truth[sub > 0] = sub[sub > 0] + 4
    planes = []
    seen = None
    for m in METHODS:
        path = OUTPUT / m / "maps"
        if read(path / "tiles.json")["tiles"][key]["sha256"] != digest(path / (key + ".npz")):
            raise ValueError("new prediction")
        with np.load(path / (key + ".npz"), allow_pickle=False) as f:
            codes, observed = pack(f["data"])
        if seen is None:
            seen = observed
            truth[~seen] = 255
        if not np.array_equal(observed, seen):
            raise ValueError("inconsistent coverage")
        expected = results["tiles"][key][m]["pool"]
        y, q = truth == 7, codes[0] == 7
        if expected != dict(tp=int((y & q).sum()), fp=int((q & ~y).sum()), fn=int((y & ~q).sum())):
            raise ValueError("changing a revealed score")
        planes.append(codes)
    data = np.concatenate([truth[None], *planes]).tobytes()
    if len(data) != CHANNELS * 40000 or int(seen.sum()) != card["observed"]:
        raise ValueError("bad display shape")
    blob = gzip.compress(data, compresslevel=6, mtime=0)
    return dict(
        key=key,
        region=panel,
        seen=int(seen.sum()),
        focus=focus(truth, planes),
        sha256=hashlib.sha256(data).hexdigest(),
        mosaic=preview(pic),
        binary=base64.b64encode(blob).decode(),
    )


def summary():
    base = read(SUMMARY)
    q = read(DEST)
    scores = {}
    if q["observed"] != base["observed"] or q["earlier"] != digest(SUMMARY):
        raise ValueError("unmatched study panels")
    for m in METHODS:
        data = (q["summaries"] if m in SPECIALISTS else base["summary"])["all"][m]
        saved = data["clean"]["stored_eight"]
        model = read(OUTPUT / m / "model.json")
        scores[m] = dict(
            bytes=model["onnx_bytes"],
            clean=data["clean"]["end_to_end"]["miou"],
            dim=data["dim"]["end_to_end"]["miou"],
            bright=data["bright"]["end_to_end"]["miou"],
            main=data["clean"]["main"]["miou"],
            pool=data["clean"]["end_to_end"]["iou"][-1],
            cells=q["pools"][m]["cells"],
            confusion=saved["confusion"],
            small=q["pools"][m]["target"],
        )
    return dict(
        observed=base["observed"],
        methods=METHODS,
        scores=scores,
        selection=q["selection"]["chosen"],
        site=SITE,
        tiles={},
    )


def write(path, body, check):
    if check:
        if path.read_bytes() != body.encode():
            raise ValueError(str(path) + " has changed")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)


def build(a):
    meta = summary()
    records = all_records()
    q = read(DEST)
    parts = []
    total = 0
    for k in sorted(q["tiles"]):
        path = WEB / "columns" / (k + ".js")
        if a.reuse:
            import json

            raw = path.read_text()
            data = json.loads(raw.removeprefix("window.paintTile(").removesuffix(");\n"))
            if data["key"] != k:
                raise ValueError("wrong tile")
        else:
            data = make(a, k, records, q)
        part = "window.paintTile(" + dumps(data, compact=True) + ");\n"
        write(path, part, a.check)
        if (
            hashlib.sha256(gzip.decompress(base64.b64decode(data["binary"]))).hexdigest()
            != data["sha256"]
        ):
            raise ValueError("invalid bytes")
        total += len(part)
        parts.append(part)
        meta["tiles"][k] = {v: data[v] for v in ("region", "seen", "focus", "sha256")}
        print(k, len(part), flush=True)
    if len(parts) != 55 or sum(q["seen"] for q in meta["tiles"].values()) != meta["observed"]:
        raise ValueError("incomplete map comparison")
    head = "window.COLUMNS=" + dumps(meta, compact=True) + ";\n"
    write(WEB / "columns-data.js", head, a.check)
    if a.standalone:
        doc = (WEB / "columns.html").read_text()
        for file in ("lab", "columns"):
            tag = f'<link rel="stylesheet" href="{file}.css">'
            doc = doc.replace(tag, "<style>" + (WEB / (file + ".css")).read_text() + "</style>")
        doc = doc.replace(
            '<script src="columns-data.js"></script>',
            "<script>"
            + head
            + "window.embedded={};window.paintTile=q=>window.embedded[q.key]=q;\n"
            + "".join(parts)
            + "</script>",
        )
        doc = doc.replace(
            '<script src="columns.js"></script>',
            "<script>" + (WEB / "columns.js").read_text() + "</script>",
        )
        if "<script src" in doc or 'rel="stylesheet"' in doc:
            raise ValueError("missing offline resource")
        write(a.standalone / PAGE, doc, a.check)
    print(len(parts), meta["observed"], total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--standalone", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--reuse", action="store_true")
    build(p.parse_args())
