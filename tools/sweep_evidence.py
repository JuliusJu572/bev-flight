"""Recompute held-out sweep forecasts and paired mission results after flight."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from district_study import passed, summarize
from sweep_flights import BASE, ROOT, digest, read, settings, source, tiles
from sweep_forecast import AREAS, DEFAULT, MODES, check, choose, variant
from sweep_inputs import load_capture
from sweep_study import ARMS, document, evaluate, load

from bevflight.report import dumps
from bevflight.vision.chart import Chart
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich import IDS, INDEX
from bevflight.zurich_splits import FIELD

SAT = "aerial"
DATA = ROOT / "examples/zurich"


def forecasts(panel, key, mode, root=DEFAULT):
    if mode in MODES:
        return root / panel / mode
    if mode != SAT:
        raise ValueError(mode)
    return DATA / ("charts" if panel == "district" else "field" if key in FIELD else "outer")


def matrix(p, y, seen):
    pred = p.argmax(axis=-1)
    return np.bincount(y[seen].astype(int) * 6 + pred[seen], minlength=36).reshape(6, 6)


def pooled(data):
    total = np.sum(data, axis=0)
    union = total.sum(0) + total.sum(1) - total.diagonal()
    iou = total.diagonal() / union.clip(1)
    if total.shape != (6, 6) or total.sum() == 0 or total.min() < 0:
        raise ValueError("invalid confusion matrix")
    return dict(
        n=int(total.sum()),
        miou=float(iou[total.sum(1) > 0].mean()),
        iou=iou.tolist(),
        confusion=total.tolist(),
    )


def load_prob(folder, key):
    with np.load(folder / (key + ".npz"), allow_pickle=False) as data:
        return data["prob"]


def geometry(a, panel, flights):
    # Load the held-out labels only after all predictions have been frozen.
    for mode in MODES:
        check(a, panel, mode, tiles(panel), flights)
    rows = {}
    for tile in tiles(panel):
        _, hits, _ = load_capture(a.storage, tile)
        seen = hits > 0
        ref = load_mesh_tile(source(a, tile), tile, render=False)
        y = INDEX[ref.semantic]
        summary = {}
        for mode in (*MODES, SAT):
            folder = forecasts(panel, tile, mode, a.out)
            if mode == SAT:
                reader = Chart(folder)
                reader.probability(tile, (0, 0, 1000, 1000), IDS[0])
            p = load_prob(folder, tile)
            if mode != SAT and not np.all(p[~seen] == 42):
                raise ValueError("predictions on missing cells")
            summary[mode] = dict(
                sha256=digest(folder / (tile + ".npz")), confusion=matrix(p, y, seen).tolist()
            )
        rows[tile] = dict(
            observed=int(seen.sum()),
            source_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
            metrics=summary,
            support=np.bincount(y.ravel(), minlength=6).tolist(),
        )
    return rows


def paired(panel, rows):
    # Cluster together all routes from each tile. Their shared geometry,
    # images and model errors make a per-launch bootstrap inappropriate.
    rng = np.random.default_rng(206787)
    keys = list(tiles(panel))
    a = rows["local"]
    groups = {k: [i for i, x in a.items() if x["tile"] == k] for k in keys}
    if not all(groups.values()):
        raise ValueError("tile without runs")
    pick = rng.integers(0, len(keys), size=(4096, len(keys)))
    n = np.array([len(g) for g in groups.values()])
    result = {}
    for key, b in rows.items():
        gain = [i for i in a if not passed(a[i]) and passed(b[i])]
        loss = [i for i in a if passed(a[i]) and not passed(b[i])]
        counts = np.array(
            [
                sum(int(passed(b[i])) - int(passed(a[i])) for i in group)
                for group in groups.values()
            ]
        )
        pp = 100 * counts[pick].sum(1) / n[pick].sum(1)
        result[key] = dict(
            gained=gain,
            lost=loss,
            delta_pp=float(100 * counts.sum() / n.sum()),
            tile_interval_pp=np.quantile(pp, [0.025, 0.975]).tolist(),
            passed=sum(int(passed(x)) for x in b.values()),
            road=sum(int(passed(x)) for x in b.values() if x["group"] == "road"),
            water=sum(int(passed(x)) for x in b.values() if x["group"] == "corridor"),
            arrivals=sum(x["status"] == "arrived" for x in b.values()),
            total_replans=sum(x["replans"] for x in b.values()),
            contact=sum(x["collision_free"] != 1 for x in b.values()),
            mean_time=float(np.mean([x["time_s"] for x in b.values()])),
            mean_comfort=float(np.mean([x["comfort_rms"] for x in b.values()])),
            peak_jerk=max(x["peak_jerk_mps3"] for x in b.values()),
        )
    return result


def flight_rows(panel, root=DEFAULT, edition=Path()):
    tasks = load(panel)
    rows = {}
    for arm in ARMS:
        folder = BASE / edition if arm in MODES else BASE
        report = read(folder / "flights" / panel / (arm + ".json"))
        _, design = document(panel, arm, tasks, root)
        if (
            design != report["settings"]
            or evaluate(tasks, design, report["cases"]) != report["summary"]
        ):
            raise ValueError("different flight assembly")
        rows[arm] = report["cases"]
    file = "districts/view" if panel == "district" else "expansion/lite"
    prior = read(ROOT / "reports" / (file + ".json"))["cases"]
    rows[SAT] = {k: prior[k] for k in tasks}
    if summarize(tasks, rows[SAT])["unsafe"]:
        raise ValueError("check existing aerial control")
    for k in tasks:
        if len({q[k]["task_sha"] for q in rows.values()}) != 1:
            raise ValueError("launch condition mismatch")
    return rows


def coverage(records):
    values = list(records.values())
    seen = sum(v["observed"] for v in values)
    return dict(
        tiles=len(records),
        passed=sum(v["row"]["pass_mission"] for v in values),
        arrived=sum(v["row"]["status"] == "arrived" for v in values),
        frames=sum(v["images"] for v in values),
        covered=seen,
        coverage=seen / (40000 * len(records)),
        worst=min(v["observed"] for v in values) / 40000,
        repeated=sum(v["repeated"] for v in values),
        distance_m=sum(v["row"]["distance_m"] for v in values),
        seconds=sum(v["row"]["time_s"] for v in values),
        no_contact=sum(v["row"]["collision_free"] for v in values),
        candidate_cells=40000 * len(records),
        replan_total=sum(v["row"]["replans"] for v in values),
        mosaic_bytes=max(v["mosaic_bytes"] for v in values),
    )


def collect(a, panel, flights, data):
    if set(data) != set(tiles(panel)) or set(flights) != set(data):
        raise ValueError("incomplete tiles " + panel)
    final = {}
    for arm in (*MODES, SAT):
        cms = []
        for k, r in data.items():
            m = r["metrics"][arm]
            cm = np.array(m["confusion"])
            path = forecasts(panel, k, arm, a.out) / (k + ".npz")
            if (
                digest(path) != m["sha256"]
                or cm.sum() != r["observed"]
                or cm.sum() != flights[k]["observed"]
                or sum(r["support"]) != 40000
                or (cm.sum(1) > r["support"]).any()
            ):
                raise ValueError("wrong forecast identity, coverage or support")
            cms.append(cm)
        final[arm] = pooled(cms)
        if not np.array_equal(
            np.array(final[arm]["confusion"]).sum(1), np.array(final["rgb"]["confusion"]).sum(1)
        ):
            raise ValueError("unmatched semantic labels")
    return dict(
        panel=panel,
        tiles=data,
        coverage=coverage(flights),
        measured=final,
        paired=paired(panel, flight_rows(panel, a.out, choose(a))),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--out", type=Path, default=DEFAULT, help="forecast root")
    p.add_argument("--models", type=Path, default=DEFAULT)
    p.add_argument(
        "--check", action="store_true", help="recompute from archived confusion matrices"
    )
    p.add_argument(
        "--verify", action="store_true", help="also reopen original maps and recordings"
    )
    variant(p)
    a = p.parse_args()
    folder = BASE / choose(a)
    a.storage = a.storage / choose(a)
    a.out = a.out / choose(a)
    if a.panel not in AREAS:
        p.error("use district or expansion")
    file = folder / (a.panel + "-study.json")
    records = read(folder / (a.panel + ".json"))
    data = read(file)["tiles"] if a.check and not a.verify else geometry(a, a.panel, records)
    result = collect(a, a.panel, records, data)
    if a.check:
        if read(file) != result:
            raise ValueError("sweep report mismatch")
    else:
        file.write_text(dumps(result) + "\n")
    print(a.panel, result["coverage"])
    for name, r in result["paired"].items():
        print(
            name,
            r["passed"],
            r["lost"],
            r["tile_interval_pp"],
            result["measured"].get(name, {}).get("miou"),
        )


if __name__ == "__main__":
    main()
