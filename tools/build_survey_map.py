"""Visual audit of the same sampled cells for all Zürich transfer models.

Use the original, independently logged camera sequence + survey mosaic.
Do not simulate a causal semantic output by revealing a final prediction
during acquisition. The time slider in the UI reveals only first visits on
a neutral background. All class probabilities appear after the full survey.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from build_patrol import packed, preview
from fused_maps import ROOT, digest, read
from score_alignment import CLASS, stats
from survey_digest import MODELS, VIEWS, combine
from transfer_area import AREA, KEYS, REPORT
from transfer_survey import OUT

from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile

SRC = ROOT / "tools/map_compare"
PANELS = REPORT / "forecasts"
SITES = ROOT / "docs/forecast"
ORDER = (
    "patrol",
    "canton",
    "joint",
    "context",
    "pixels",
    "objects",
    "extend",
    "distil",
    "patch",
    "patch-distil",
    *MODELS,
)


def encode(p, seen, labels):
    """Exact modal IDs, 8-bit confidence and 8-bit marginal water probability."""
    if (
        p.shape[:3] != (3, 200, 200)
        or p.shape[-1] < 6
        or seen.shape != labels.shape
        or np.any(~np.isfinite(p))
    ):
        raise ValueError("malformed probability grid")
    q = p[..., :6]
    if not np.allclose(q[:, seen].sum(-1), 1, atol=2e-5) or np.any(q[:, seen] < -1e-6):
        raise ValueError("not class probabilities")
    ids = q.argmax(-1)
    conf = q.max(-1)
    votes = np.stack([ids, np.rint(conf * 255), np.rint(q[..., 3] * 255)], axis=1)
    votes[:, :, ~seen] = 0
    if np.any((votes < 0) | (votes > 255)):
        raise ValueError("out of range")
    data = votes.astype(np.uint8)
    checks = []
    for i in range(3):
        actual = labels[seen].astype(int)
        cm = np.bincount(actual * 6 + data[i, 0, seen], minlength=36).reshape(6, 6)
        for layer, field in [(1, conf), (2, q[..., 3])]:
            if abs(data[i, layer, seen] / 255.0 - field[i, seen]).max() > 0.001962:
                raise ValueError("probability display rounded by more than half a byte")
        checks.append(stats(cm))
    return packed(data), checks


def get_layer(root, k, tag, seen, labels):
    teacher = tag in MODELS
    path = root / ("teachers" if teacher else "predicted") / tag / (k + ".npz")
    if teacher:
        output = read(PANELS / ("teacher-" + tag + ".json"))
        score = read(PANELS / ("teacher-" + tag + "-quality.json"))
        expected = output["tiles"][k]["raw"]
    else:
        expected = read(PANELS / (tag + "-outputs.json"))["raw"][k]
    if digest(path) != expected:
        raise ValueError("changed posterior " + k + " " + tag)
    with np.load(path, allow_pickle=False) as src:
        if not np.array_equal(seen, src["seen"]):
            raise ValueError("inconsistent missing cells")
        grid, scores = encode(src["posterior"], seen, labels)
    if teacher and any(
        score["per_tile"][k][v] != s["confusion"] for v, s in zip(VIEWS, scores, strict=True)
    ):
        raise ValueError("teacher display confusion mismatch")
    return grid, scores


def relief(z, mask):
    dm = np.rint(10 * np.where(mask, z, 0))
    encoded = dm.astype("<i2")
    if abs(z[mask] - 0.1 * encoded[mask]).max() > 0.05002:
        raise ValueError("display height quantisation")
    return encoded.view(np.uint8).reshape(200, 200, 2).transpose(2, 0, 1)


def one(a, k, labels, table, models):
    root = a.storage / "transfer"
    folder = root / "survey" / k
    log = read(folder / "log.json")
    spec = table[k]
    for key, name in [("range", "returns.npz"), ("rgb", "mosaic.jpg"), ("first", "first.npz")]:
        signature = digest(folder / name)
        if signature != spec[key + "_sha256"] or log[key + "_sha256"] != signature:
            raise ValueError("source image or footprint changed")
    with np.load(folder / "first.npz") as src:
        first = src["first"]
    with np.load(folder / "returns.npz") as src:
        hits, top = src["hits"], src["top"]
    seen = hits > 0
    if (
        not np.array_equal(seen, first > 0)
        or first.max() > 255
        or hits.max() > 255
        or first.max() > len(log["cameras"])
        or int(seen.sum()) != spec["observed"]
    ):
        raise ValueError("coverage inconsistent")
    tile = load_mesh_tile(a.maps, k, render=False)
    truth = CLASS[tile.semantic]
    if truth.min() < 0 or truth.max() > 5:
        raise ValueError("six classes required")
    # Height is an elevation above a local datum. It is not an AGL estimate.
    raw = np.concatenate(
        [
            np.stack([first, hits, truth]).astype("uint8"),
            relief(top, seen),
            relief(tile.top, np.ones_like(seen)),
        ]
    )
    clocks = [c["t"] for c in log["cameras"]]
    ticks = np.asarray(log["path"])
    if (
        len(clocks) != spec["images"]
        or clocks != sorted(set(clocks))
        or not np.allclose(ticks[:, 0], np.arange(len(ticks)) / 10, atol=1e-5, rtol=0)
    ):
        raise ValueError("clock mismatch")
    track = ticks[np.unique(np.r_[np.arange(0, len(ticks), 5), len(ticks) - 1])]
    data = dict(
        key=k,
        area=AREA[k],
        rgb=preview(folder / "mosaic.jpg"),
        field=packed(raw),
        layers={},
        shutter=clocks,
        track=track.round(4).tolist(),
        hits=int(hits.sum()),
        count=int(seen.sum()),
        duration=ticks[-1, 0],
        status=spec["row"]["status"],
        rgb_sha256=spec["rgb_sha256"],
    )
    checks = {}
    for tag in models:
        data["layers"][tag], scores = get_layer(root, k, tag, seen, truth)
        checks[tag] = [s["confusion"] for s in scores]
        for v, s in zip(VIEWS, scores, strict=True):
            if tag not in MODELS and abs(s["miou"] - labels[k][tag][v]["main"]) > 1e-10:
                raise ValueError(f"mIoU not reproduced for {k} {v} {tag}")
    return data, checks


def save(path, body, check):
    if check:
        if path.read_text(encoding="utf-8") != body:
            raise ValueError("stale asset " + path.name)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")


def build(a):
    table = read(OUT)
    labels = read(PANELS / "quality.json")["tiles"]
    if set(table) != set(KEYS) or set(labels) != set(KEYS):
        raise ValueError("incomplete surveys")
    choices = ORDER[: -len(MODELS)] if a.preview else ORDER
    keys = a.preview or KEYS
    destination = a.out if a.preview else SITES
    if a.preview and (a.out is None or a.check or not set(keys) <= set(KEYS)):
        raise ValueError("a private output directory is required for previews")
    rows = {}
    blocks = {}
    total = np.zeros((len(choices), len(VIEWS), 6, 6), np.int64)
    for k in keys:
        item, checks = one(a, k, labels, table, choices)
        row = dict(key=k, area=item["area"], count=item["count"], matrices=checks)
        total += np.array([checks[tag] for tag in choices])
        rows[k] = row
        text = dumps(item, compact=True)
        save(destination / (k + ".json"), text, a.check)
        if a.standalone:
            blocks[k] = text
        print(k, len(text), item["count"], flush=True)
    count = sum(r["count"] for r in rows.values())
    if not np.all(total.sum((2, 3)) == count):
        raise ValueError("support differs")
    if not a.preview:
        metrics = combine("transfer")
        for tag, arr in zip(choices, total, strict=True):
            for view, mat in zip(VIEWS, arr, strict=True):
                score = stats(mat)
                if abs(score["miou"] - metrics["models"][tag][view]["miou"]) > 1e-10:
                    raise ValueError("pooled mIoU mismatch")
    entry = dict(tags=list(choices), tiles=rows, observed=count, overall=total.tolist())
    template = (SRC / "index.html").read_text()
    template = template.replace("/*STYLE*/", (SRC / "style.css").read_text())
    template = template.replace("/*RUN*/", (SRC / "map.js").read_text())
    template = template.replace("/*TABLE*/", dumps(entry, compact=True))
    save(destination / "index.html", template.replace("/*OFFLINE*/", ""), a.check)
    if a.standalone:
        assets = "".join(
            '<script type="application/json" id="d-' + k + '">' + body + "</script>\n"
            for k, body in blocks.items()
        )
        save(a.standalone, template.replace("/*OFFLINE*/", assets), a.check)
    print(count, "observed", len(choices), "models", len(keys), "areas")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--preview", nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--standalone", type=Path)
    build(p.parse_args())
