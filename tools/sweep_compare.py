"""Compare mapping strategies over identical districts, cells, and follow-up tasks.

Each experiment has three denominators. The collection pass is scored over
every prescribed tile, including an obstructed waypoint. Image recognition is
reported both on actually observed cells and on their common intersection.
The follow-up test always uses all 48 flights, even if a prior is incomplete.
"""

from __future__ import annotations

import argparse
import hashlib
from argparse import Namespace
from pathlib import Path

import numpy as np
from district_study import passed
from guard_study import SPEEDS, Guard
from sweep_evidence import (
    SAT,
    coverage,
    flight_rows,
    forecasts,
    load_prob,
    matrix,
    pooled,
)
from sweep_flights import BASE, ROOT, digest, patrol, read, source, tiles, verify
from sweep_forecast import AREAS, DEFAULT, MODES

from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.zurich import INDEX

METHODS = (*MODES, SAT)
PATHS = {
    "corners": Path(),
    "rolling": Path("rolling"),
    **{f"guard-{s}": Path("guarded") / str(s) for s in SPEEDS},
}
WINDOW = 120
TOLERANCE = 1.0
PANEL_NAMES = ("train", *AREAS)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def speed_log(track, key, target):
    """10 Hz mean segment speeds, over all ticks and away from any stop."""
    p = np.asarray(track, float)
    if p.shape[1] != 5 or not np.allclose(np.diff(p[:, 0]), 0.1):
        raise ValueError("expected the unthinned control path")
    xy = p[:, 1:3]
    centres = (xy[1:] + xy[:-1]) * 0.5
    motion = np.linalg.norm(np.diff(xy, axis=0), axis=1) / 0.1
    r = patrol(key)
    mask = np.ones(len(motion), bool)
    for stop in (r.start, *r.via, r.end):
        mask &= np.sum((centres - np.array(stop[:2])) ** 2, axis=1) > WINDOW**2
    result = {}
    for label, v in {"full": motion, "interior": motion[mask]}.items():
        result[label] = dict(
            n=len(v),
            in_range=int(np.count_nonzero(abs(v - target) <= TOLERANCE)),
            total=float(v.sum()),
            squares=float(v @ v),
            error2=float(np.sum((v - target) ** 2)),
        )
    return result


def aggregate(samples):
    if any(not s["n"] or not 0 <= s["in_range"] <= s["n"] for s in samples):
        raise ValueError("empty speed bin")
    n = sum(s["n"] for s in samples)
    mean = sum(s["total"] for s in samples) / n
    moment = sum(s["squares"] for s in samples) / n
    return dict(
        ticks=n,
        mean=mean,
        sd=float(max(0, moment - mean**2) ** 0.5),
        rmse=float((sum(s["error2"] for s in samples) / n) ** 0.5),
        within_one=sum(s["in_range"] for s in samples) / n,
    )


def measure(a, panel, editions):
    data = {}
    for key in tiles(panel):
        measurements = {}
        intersection = np.ones((200, 200), bool)
        masks = []
        for name, version in editions.items():
            storage = a.storage / version
            guard = Guard(int(version.name)) if name.startswith("guard") else None
            record = verify(storage, key, rolling=name == "rolling", guard=guard)
            path = storage / key / "log.json"
            log = read(path)
            if record != read(BASE / version / (panel + ".json"))[key]:
                raise ValueError("raw patrol mismatch " + key)
            with np.load(storage / key / "returns.npz", allow_pickle=False) as d:
                seen = d["hits"] > 0
            intersection &= seen
            masks.append(seen)
            measurements[name] = dict(
                log_sha256=digest(path),
                range_sha256=record["range_sha256"],
                speed=speed_log(log["path"], key, record["row"]["cruise_target_mps"]),
            )
        out = dict(
            profiles=measurements,
            common=int(intersection.sum()),
            union=int(np.logical_or.reduce(masks).sum()),
            mask_sha256=sha(intersection.tobytes()),
        )
        if panel in AREAS:
            scene = load_mesh_tile(
                source(Namespace(**vars(a), panel=panel), key), key, render=False
            )
            y = INDEX[scene.semantic]
            out.update(
                labels_sha256=sha(y.tobytes()),
                counts=np.bincount(y[intersection], minlength=6).tolist(),
            )
            for name, version in editions.items():
                compare = {}
                for mode in METHODS:
                    folder = forecasts(panel, key, mode, DEFAULT / version)
                    arr = load_prob(folder, key)
                    compare[mode] = dict(
                        sha256=digest(folder / (key + ".npz")),
                        matrix=matrix(arr, y, intersection).tolist(),
                    )
                measurements[name]["scores"] = compare
        data[key] = out
        print(panel, key, out["common"], out["union"], flush=True)
    return data


def survey(records, profiles):
    rows = [v["row"] for v in records.values()]
    guards = [v.get("guard", {}) for v in records.values()]
    speed = {
        part: aggregate([v["speed"][part] for v in profiles]) for part in ("full", "interior")
    }
    s = coverage(records)
    s.update(
        speed=speed,
        targets=sorted({v["cruise_target_mps"] for v in rows}),
        observations=sum(r["observations"] for r in rows),
        safe=sum(r["safe"] for r in rows),
        issued=sum(r.get("checks", 0) for r in guards),
        brake_options=sum(r.get("with_brakes", 0) for r in guards),
        handovers=sum(len(r.get("fallbacks", [])) for r in records.values()),
        renewals=sum(r.get("renewals", 0) for r in records.values()),
        max_jump=max(max(r["seam_max_jump"] for r in rows), max(q.get("jump", 0) for q in guards)),
        worst_jerk=max(r["peak_jerk_mps3"] for r in rows),
        worst_accel=max(r["peak_accel_mps2"] for r in rows),
        mean_comfort=float(np.mean([r["comfort_rms"] for r in rows])),
        reversals=sum(r["yaw_reversals_10deg"] for r in rows),
        speed_reversals=sum(r["speed_reversals"] for r in rows),
        expanded=sum(r["expanded"] for r in rows),
        wall_s=sum(r["elapsed_s"] for r in records.values()),
        incomplete=[k for k, r in records.items() if r["row"]["status"] != "arrived"],
    )
    return s


def summarize(paneldata, editions):
    panels = list(paneldata)
    names = list(editions)
    if panels != list(PANEL_NAMES) and panels != list(AREAS):
        raise ValueError("comparison needs both flight panels")
    rows, log, common, original, follow = {}, {}, {}, {}, {}
    for name, version in editions.items():
        rows[name], log[name], common[name], original[name], follow[name] = {}, {}, {}, {}, {}
        for panel, data in paneldata.items():
            report = read(BASE / version / (panel + ".json"))
            if list(tiles(panel)) != list(report) or list(data) != list(report):
                raise ValueError("incomplete panel")
            if panel in AREAS:
                full = read(BASE / version / (panel + "-study.json"))["tiles"]
                flights = flight_rows(panel, DEFAULT / version, version)
                for arm, cases in flights.items():
                    group = follow[name].setdefault(arm, {})
                    for case, r in cases.items():
                        group[panel + "-" + case] = r
            for key, v in data.items():
                current = v["profiles"][name]
                record = report[key]
                if (
                    list(v["profiles"]) != names
                    or key in log[name]
                    or current["range_sha256"] != record["range_sha256"]
                    or not 0 < v["common"] <= record["observed"] <= v["union"] <= 40000
                    or current["speed"]["full"]["n"] != round(record["row"]["time_s"] * 10)
                ):
                    raise ValueError("coverage or profile mismatch")
                rows[name][key] = record
                log[name][key] = current
                if panel not in AREAS:
                    continue
                if v["labels_sha256"] != full[key]["source_sha256"]:
                    raise ValueError("different grading map")
                for arm in METHODS:
                    fixed = full[key]["metrics"][arm]
                    cm = fixed["confusion"]
                    mon = current["scores"][arm]
                    chosen = np.asarray(mon["matrix"])
                    if (
                        mon["sha256"] != fixed["sha256"]
                        or chosen.sum() != v["common"]
                        or not np.array_equal(chosen.sum(1), v["counts"])
                        or (chosen > cm).any()
                        or (chosen < 0).any()
                    ):
                        raise ValueError("unmatched score")
                    common[name].setdefault(arm, []).append(chosen)
                    original[name].setdefault(arm, []).append(cm)

    result = {}
    hold = [key for p in AREAS for key in tiles(p)]
    for name, catalogue in rows.items():
        recog = {
            k: dict(common=pooled(mats), seen=pooled(original[name][k]))
            for k, mats in common[name].items()
        }
        trips = {}
        for arm, runs in follow[name].items():
            if len(runs) != 48 or any(
                x["task_sha"] != follow["corners"]["local"][k]["task_sha"] for k, x in runs.items()
            ):
                raise ValueError("different follow-up missions")
            before = follow["corners"][arm]
            trips[arm] = dict(
                n=len(runs),
                safe=sum(v["safe"] for v in runs.values()),
                arrived=sum(v["status"] == "arrived" for v in runs.values()),
                passed=sum(int(passed(v)) for v in runs.values()),
                road=sum(int(passed(v)) for v in runs.values() if v["group"] == "road"),
                river=sum(int(passed(v)) for v in runs.values() if v["group"] == "corridor"),
                misses=[k for k, v in runs.items() if not passed(v)],
                gained=[k for k, v in runs.items() if passed(v) and not passed(before[k])],
                lost=[k for k, v in runs.items() if not passed(v) and passed(before[k])],
                replans=sum(v["replans"] for v in runs.values()),
                comfort=float(np.mean([v["comfort_rms"] for v in runs.values()])),
                seams=max(v["seam_max_jump"] for v in runs.values()),
            )
        result[name] = dict(
            all=survey(catalogue, log[name].values()),
            held=survey({key: catalogue[key] for key in hold}, [log[name][key] for key in hold]),
            recognition=recog,
            tasks=trips,
        )
        current = result[name]
        if (
            current["recognition"][SAT]["common"]
            != result["corners"]["recognition"][SAT]["common"]
        ):
            raise ValueError("negative control has changed")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/urban")
    p.add_argument("--field", type=Path, default=ROOT / "runs/field")
    p.add_argument("--outer", type=Path, default=ROOT / "runs/outer")
    p.add_argument("--storage", type=Path, default=ROOT / "runs/sweeps")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--held-only", action="store_true")
    p.add_argument("--skip-guards", action="store_true")
    p.add_argument("--out", type=Path, default=BASE / "comparison.json")
    a = p.parse_args()
    if a.out == BASE / "comparison.json" and (a.held_only or a.skip_guards):
        p.error("save a subset as a separate result")
    versions = {k: v for k, v in PATHS.items() if not a.skip_guards or not k.startswith("guard")}
    panels = AREAS if a.held_only else PANEL_NAMES
    if a.check and not a.verify:
        data = read(a.out)["tiles"]
    else:
        data = {p: measure(a, p, versions) for p in panels}
    report = dict(
        radius_m=WINDOW,
        tolerance_mps=TOLERANCE,
        panels=list(panels),
        tiles=data,
        results=summarize(data, versions),
    )
    if a.check:
        if read(a.out) != report:
            raise ValueError("survey comparison mismatch")
    else:
        a.out.write_text(dumps(report) + "\n")
    for name, row in report["results"].items():
        print(name)
        for k in ("all", "held"):
            v = row[k]
            print(
                k,
                *(
                    v[z]
                    for z in (
                        "passed",
                        "tiles",
                        "coverage",
                        "seconds",
                        "replan_total",
                        "issued",
                        "reversals",
                        "mean_comfort",
                    )
                ),
                v["speed"]["interior"]["within_one"],
            )
        print(
            "common",
            row["recognition"][SAT]["common"]["n"],
            {k: round(r["common"]["miou"], 4) for k, r in row["recognition"].items()},
        )
        print({k: r["passed"] for k, r in row["tasks"].items()})


if __name__ == "__main__":
    main()
