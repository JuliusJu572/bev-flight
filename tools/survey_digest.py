"""Reconcile prediction quality, coverage, perturbations and tile contrasts.

Uses published statistics only. Do not combine the earlier test area with
new geography. The pooled mIoU is a ratio over the whole confusion matrix.
Changes on an equally weighted tile are a different statistic. The bootstrap
over the latter describes sensitivity to the sampled tiles in this city.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bevflight.report import dumps

ROOT = Path(__file__).resolve().parents[1] / "reports"
VIEWS = ("clean", "dim", "bright")
LABELS = ("other", "building", "tree", "water", "road", "field")
MODELS = ("small", "base", "large")
COMPARISONS = (
    ("joint", "patrol"),
    ("joint", "canton"),
    ("distil", "extend"),
    ("patch-distil", "patch"),
    ("small", "extend"),
    ("base", "small"),
    ("large", "base"),
)
TRIALS = 5000


def fetch(name, manifest):
    raw = (ROOT / (name + ".json")).read_bytes()
    manifest[name] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def metric(mat):
    cm = np.asarray(mat, dtype=np.int64)
    if cm.shape != (6, 6) or cm.min() < 0 or not cm.sum():
        raise ValueError("expected nonempty six-class bin counts")
    n = cm.sum(1)
    use = n > 0
    overlap = cm.diagonal()[use]
    return float((overlap / (n[use] + cm.sum(0)[use] - overlap)).mean())


def compact(item):
    d = item["main"]
    if abs(metric(d["confusion"]) - d["miou"]) > 1e-9:
        raise ValueError("aggregate mIoU")
    h = item.get("end_to_end")
    return dict(
        miou=d["miou"],
        iou=d["iou"],
        nll=d["nll"],
        ece=d["ece"],
        brier=d["brier"],
        eight_miou=h["miou"] if h else None,
        pool=h["iou"][-1] if h else None,
        stored=item.get("stored", {}).get("miou"),
    )


def contrasts(a, b, tiles, poses):
    diff = np.array([a[k] - b[k] for k in tiles])
    delta = diff[poses].mean(1)
    return dict(
        n=len(diff),
        win=int((diff > 0).sum()),
        tie=int((diff == 0).sum()),
        mean=float(diff.mean()),
        median=float(np.median(diff)),
        interval=np.percentile(delta, [2.5, 97.5]).tolist(),
        best=tiles[diff.argmax()],
        worst=tiles[diff.argmin()],
    )


def combine(split, sizes=MODELS):
    review = split == "review"
    if split not in ("review", "transfer"):
        raise ValueError("unknown split")
    files = {}
    folder = "coverage/distil" if review else "transfer24/forecasts"
    measured = fetch(folder + "/quality", files)
    keys = sorted(measured["tiles"])
    if len(keys) != (55 if review else 24):
        raise ValueError("wrong number of geographic units")
    summary = {}
    by_tile = {}
    if review:
        previous = fetch("coverage/quality", files)
        specialist = fetch("coverage/shore/quality", files)
        summary.update(previous["summary"]["all"])
        summary.update(specialist["summaries"]["all"])
        if set(keys) != set(previous["tiles"]) or set(keys) != set(specialist["tiles"]):
            raise ValueError("unmatched earlier panel")
        for name in previous["summary"]["all"]:
            by_tile[name] = {
                k: previous["tiles"][k]["scores"][name]["clean"]["main"] for k in keys
            }
    summary.update(measured["summaries"]["all"])
    for name in measured["summaries"]["all"]:
        by_tile[name] = {k: measured["tiles"][k][name]["clean"]["main"] for k in keys}
    for name in sizes:
        q = fetch(folder + "/teacher-" + name + "-quality", files)
        if keys != sorted(q["per_tile"]):
            raise ValueError("different teacher footprint")
        summary[name] = q["metrics"]
        by_tile[name] = {k: metric(q["per_tile"][k]["clean"]) for k in keys}
        for v in VIEWS:
            cm = np.sum([q["per_tile"][k][v] for k in keys], axis=0)
            np.testing.assert_array_equal(cm, q["metrics"][v]["main"]["confusion"])
    n = measured["observed"]
    support = summary["patrol"]["clean"]["main"]["support"]
    if sum(support) != n or measured["possible"] != len(keys) * 40000:
        raise ValueError("different counts")
    models = {}
    for name, views in summary.items():
        if set(views) != set(VIEWS) or any(views[v]["main"]["support"] != support for v in VIEWS):
            raise ValueError("different support")
        models[name] = {v: compact(views[v]) for v in VIEWS}
        changes = [views[v]["main"]["miou"] - views["clean"]["main"]["miou"] for v in VIEWS[1:]]
        models[name]["worst_change"] = min(changes)
    samples = np.random.default_rng(94207).integers(len(keys), size=(TRIALS, len(keys)))
    compared = {}
    for a, b in COMPARISONS:
        if a in by_tile and b in by_tile:
            t = contrasts(by_tile[a], by_tile[b], keys, samples)
            t["pooled_change"] = models[a]["clean"]["miou"] - models[b]["clean"]["miou"]
            compared[a + " minus " + b] = t
    return dict(
        source=files,
        tiles=keys,
        observed=n,
        possible=measured["possible"],
        support=support,
        models=models,
        paired=compared,
        clean_by_tile=by_tile,
    )


def study():
    r = combine("review")
    t = combine("transfer")
    design = json.loads((ROOT / "coverage/quality.json").read_text())["design"]
    seen = design["fit"] + design["dev"] + r["tiles"] + t["tiles"]
    if len(set(seen)) != len(seen) or len(seen) != 98 or design["classes"] != list(LABELS):
        raise ValueError("overlap or label change")
    return dict(
        labels=LABELS,
        population="Earlier research geography and new contiguous regions are reported separately. All models share the same observed cells. Blank cells are counted separately.",
        method="Six-class mIoU pools confusion counts over observed cells. Eight-class splits water by type. Pool IoU includes all non-water false positives. Dropped classes have zero reference support. Stored uses quantized clean posteriors.",
        variability="Paired mean of individual clean tile mIoU differences with equal tile weights. 5000 resamples (seed 94207) with replacement. Adjacent tiles share geography. Intervals are descriptive and unadjusted for model comparisons.",
        review=r,
        transfer=t,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    arg = p.parse_args()
    data = study()
    dst = ROOT / "coverage/survey-digest.json"
    body = dumps(data) + "\n"
    if arg.check:
        if body != dst.read_text():
            raise ValueError("the survey summary has changed")
    else:
        dst.write_text(body)
    for row in ("review", "transfer"):
        q = data[row]
        print(row, q["observed"], q["possible"])
        for name, stats in q["models"].items():
            print(name, *[round(stats[v]["miou"], 5) for v in VIEWS])
