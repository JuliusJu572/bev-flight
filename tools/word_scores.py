"""Audit vocabulary competition over identical images. No navigation score.

Use every fifth front and nadir exposure of all 72 matched-noun launches.
Test all three nouns in every scene, even when they do not match the
request. Ignore points outside the tile. A map label is a weak reference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from air_pairs import OUT, digest, order_path, read, unpack
from hydrography import grids
from pair_boxes import THRESHOLD, WEIGHTS, WORDS
from transfer_paired import write
from water_shutters import plan
from word_probe import NOUNS, PROMPTS, STRIDE, ids

from bevflight.model import Land
from bevflight.vision.rig_pair import CROPS, full_rig


def ground(folder, name, frame, labels):
    path = folder / "reference" / name / frame["shutter"]
    if digest(path) != frame["audit"]:
        raise ValueError("different ground reference")
    with np.load(path, allow_pickle=False) as f:
        z, kind = f["z"], f["kind"]
    out = np.zeros((2, 96, 96), np.uint8)
    for c, cam in enumerate(full_rig(unpack(frame["pose"]))):
        y, x = np.nonzero((z[c] > 0) & (z[c] < 240) & (kind[c] == Land.WATER))
        p = cam.unproject(np.column_stack((x, y)) * 5 + 2, z[c, y, x])
        i, j = np.floor(p[:, :2].T / 5).astype(int)
        use = (i >= 0) & (i < 200) & (j >= 0) & (j < 200)
        out[c, y[use], x[use]] = labels[j[use], i[use]]
    return out


def audit(boxes, truth, word):
    covered = np.zeros_like(truth, bool)
    total = 0
    peak = 0
    uv = np.arange(96) * 5 + 2
    for label, q, x0, y0, x1, y1 in boxes:
        if word != label:
            continue
        if q < THRESHOLD or not 0 <= x0 < x1 <= 480 or not 0 <= y0 < y1 <= 480:
            raise ValueError("invalid proposed box")
        peak = max(peak, q)
        total += 1
        x = (uv >= x0) & (uv < x1)
        y = (uv >= y0) & (uv < y1)
        covered |= x[None, :] & y[:, None]
    n = int(truth.sum())
    eligible = n >= 16
    overlap = int((covered & truth).sum())
    hit = overlap >= 4 and eligible
    return dict(
        images=1,
        positive=int(eligible),
        absent=int(n == 0),
        boxes=total,
        visible_box=int(bool(total) and eligible),
        any_box=int(bool(total)),
        hit=int(hit),
        false_box=int(n == 0 and total > 0),
        true_pixels=n,
        covered=int(covered.sum()),
        overlap=overlap,
        peak=peak,
    )


def total(rows):
    totals = Counter()
    for v in rows:
        totals.update({k: n for k, n in v.items() if k != "peak"})
    totals["peak"] = max(v["peak"] for v in rows)
    return dict(totals)


def one(a):
    folder = order_path(a.storage, "water-" + a.panel)
    base = folder / "words-mps"
    ref = grids()
    logs = {}
    n = 0
    settings = {k: read(base / k / "engine.json") for k in PROMPTS}
    default = read(folder / "boxes-mps/engine.json")
    for k, e in settings.items():
        if (
            e["stride"] != STRIDE
            or e["words"] != list(PROMPTS[k])
            or e["confidence"] != THRESHOLD
            or e["weights"] != WEIGHTS
            or default["weights"] != WEIGHTS
            or default["prompts"] != list(WORDS)
            or e["device"] != "mps"
            or e["batch"] != default["batch"]
            or e["iou"] != default["iou"]
            or e["size"] != default["pixels"]
            or any(e[name] != default["versions"][name] for name in ("torch", "ultralytics"))
        ):
            raise ValueError("unmatched detector settings")
    for name, spec in plan(a.panel).items():
        frames = read(folder / "index" / (name + ".json"))["frames"]
        original = read(folder / "boxes-mps" / (name + ".json"))
        selected = ids(folder / "input", name)
        if [f"{t:04d}" for t in range(0, len(frames), STRIDE)] != selected or len(frames) != len(
            original
        ):
            raise ValueError("different sampling rule")
        runs = {k: read(base / k / (name + ".json")) for k in PROMPTS}
        if any(len(row) != len(selected) for row in runs.values()):
            raise ValueError("incomplete run")
        report = {k: {w: [] for w in NOUNS} for k in ("twelve", "three", "separate")}
        for offset, num in enumerate(selected):
            j = int(num)
            frame = frames[j]
            if frame["rgb"] != original[j]["rgb"] or any(
                t[offset]["t"] != j or t[offset]["rgb"] != frame["rgb"] for t in runs.values()
            ):
                raise ValueError("different RGB inputs")
            truth = ground(folder, name, frame, ref[spec["tile"]])
            for c, cam in enumerate(CROPS):
                first = [[WORDS[i], *z] for i, *z in original[j][cam]]
                together = runs["three"][offset][cam]
                for i, w in enumerate(NOUNS):
                    alone = runs[("river", "lake", "pool")[i]][offset][cam]
                    for m, boxes in zip(report, (first, together, alone), strict=True):
                        report[m][w].append(audit(boxes, truth[c] == i + 1, w))
            n += 1
        logs[name] = {k: {w: total(series) for w, series in v.items()} for k, v in report.items()}
    totals = {
        k: {w: total([v[k][w] for v in logs.values()]) for w in NOUNS}
        for k in ("twelve", "three", "separate")
    }
    if {q["images"] for row in totals.values() for q in row.values()} != {2 * n}:
        raise ValueError("different populations")
    payload = dict(
        panel=a.panel,
        exposures=n,
        settings=settings,
        baseline=default,
        totals=totals,
        cases=logs,
        definition="Every fifth shutter, both cameras. Positive if >=16 first-hit references in the 96² image grid. A hit covers >=4 of those. Count off-noun boxes separately on zero-pixel views. Sparse positives 1–15 are neither. All queries issued on all images. This measures prompt response, not mission success or detection AP.",
    )
    write(OUT / "water" / (a.panel + "-vocabulary.json"), payload, a.check)
    for k, v in totals.items():
        for word, row in v.items():
            print(
                k,
                word,
                row["positive"],
                row["hit"],
                row["absent"],
                row["false_box"],
                row["boxes"],
                row["peak"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--panel", choices=("first", "next"), default="first")
    p.add_argument("--check", action="store_true")
    one(p.parse_args())
