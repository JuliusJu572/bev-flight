"""Connect the review and transfer ledgers to the exact flights they describe.

Keep the two panels and their baselines distinct. Every column has the same
requests within a panel. A disabled intervention inherits the actual parent
trace. An admission refusal stays in its denominator and has no trajectory.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from arrival_study import assembled as guarded
from build_challenge import PRECISION, WEB, compact, save, state_columns
from build_patrol import packed
from connected_study import assembled
from detour_study import baseline
from elastic_study import study_reference
from extended_tasks import FOLLOW
from fused_maps import ROOT, digest, read
from link_study import evaluated
from route_breakdown import PLACES, compare, grade, origins, outcome, strata
from sightline_study import restore
from transfer_alignment import atlas, record

from bevflight.comfort import signals
from bevflight.model import Land
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.mosaic import parts, read_roofs
from bevflight.zurich import INDEX

STEPS = (
    "reference",
    "survey",
    "passage",
    "brake",
    "detour",
    "elastic",
    "sightline",
    "link",
    "connected",
    "arrival",
)
N = {"review": 288, "transfer": 360}
MODELS = {"review": ("glide-heading", "terrain-relief"), "transfer": ("local", "survey")}
FOLDERS = {"glide-heading": "glide/heading", "terrain-relief": "terrain/relief"}
SITE = WEB / "missions"
SOURCE = ROOT / "tools" / "missions"
NAME = "Zurich-Mission-Ledger.html"
OUTPUT = ROOT / "reports" / "missions"


def stage(area, tasks, blocked, split, key):
    if key in STEPS[:3]:
        model = dict(zip(STEPS[:3], (*MODELS[split], "passage"), strict=True))[key]
        path = area / (model + ".json")
        f = read(path)
        if "checks" in f:
            audit = f
        else:
            audit = read(area / (model + "-audit.json"))
            if audit["source"] != digest(path):
                raise ValueError("stale audit")
        return (f["cases"], audit["checks"]), {k: model for k in f["cases"]}
    if key == "brake":
        both, brake = baseline(area, tasks, blocked)
        return both, {
            k: ("brake-passage" if k in brake["replays"] else "passage") for k in both[0]
        }
    if key == "detour":
        return study_reference(area, tasks, blocked)
    if key == "elastic":
        return restore(area, tasks, blocked)
    if key in ("sightline", "link"):
        return evaluated(area, tasks, blocked, final=key == "link")
    if key == "connected":
        return assembled(area, tasks, blocked)
    if key == "arrival":
        return guarded(area, tasks, blocked)
    raise ValueError(key)


def policies(split, last):
    area = PLACES[split]
    tasks = read(area.parent / "tasks.json")["tasks"]
    blocked = read(area / "admission.json")["blocked"]
    if len(tasks) != N[split] or set(Counter(r["group"] for r in tasks.values()).values()) != {24}:
        raise ValueError("wrong family count")
    stages = {}
    for step in STEPS[: STEPS.index(last) + 1]:
        pair, names = stage(area, tasks, blocked, split, step)
        rows, checks = pair
        missing = set() if step == "reference" and split == "review" else set(blocked)
        if (
            set(names) != set(rows)
            or set(names) != set(checks)
            or set(names) != set(tasks) - missing
        ):
            raise ValueError("wrong request set " + split + " " + step)
        stages[step] = (pair, names)
    return tasks, stages


def rollup(split, tasks, stages):
    keys = strata(split, tasks)
    snapshots = {}
    for step, (pair, names) in stages.items():
        table = {k: grade(row, *pair) for k, row in keys.items()}
        snapshots[step] = dict(
            outcomes=table,
            all_families=all(
                v["above_target"] for k, v in table.items() if k.startswith("family/")
            ),
            sources=Counter(names.values()),
            assignments={k: names.get(k) for k in tasks},
        )
    checkpoints = list(stages)
    last = checkpoints[-1]
    pairs = list(zip(checkpoints, checkpoints[1:], strict=False)) + [
        (q, last) for q in checkpoints[:3] if q != last
    ]
    effects = {
        a + "--" + b: {k: compare(row, stages[a][0], stages[b][0]) for k, row in keys.items()}
        for a, b in pairs
    }
    return dict(
        split=split,
        tasks=digest(PLACES[split].parent / "tasks.json"),
        n=len(tasks),
        sources=MODELS[split],
        metric="Mission pass with continuous audit and physical limits. Admission declines count as misses. Compare motion only on shared safe arrivals. A repeated trace is not a new assignment.",
        stages=snapshots,
        effects=effects,
    )


def stat(row, checks, why):
    orders = row.get("orders", [])
    accepted = [q for q in orders if q.get("accepted")]
    common = checks["common_scales"]
    return dict(
        outcome=why,
        status=row["status"],
        unsafe=bool(not row["safe"] or not row["collision_free"] or checks["geofence_touches"]),
        contacts=not row["collision_free"],
        exclusions=checks["geofence_touches"],
        duration=row["time_s"],
        length=row["distance_m"],
        updates=row["replans"],
        scans=row["observations"],
        grants=sum(len(o.get("checks", [])) for o in orders) if "orders" in row else None,
        retained=sum(not o.get("fallback") for o in accepted) if "orders" in row else None,
        reversals=row["yaw_reversals_10deg"],
        oscillations=row["speed_reversals"],
        speed=row["horizontal_peak_mps"],
        cap=row["cap"],
        comfort=common["comfort_rms"],
        heading=row["yaw_travel_deg"],
        jerk=row["peak_jerk_mps3"],
        cruise=common.get("cruise_share"),
        join=row["seam_max_jump"],
        dv=row["peak_switch_dv_mps"],
        direction=row["switch_yaw_step_deg"],
        band=checks.get("lateral_interval"),
        grid=checks.get("snapped"),
        pops=row["expanded"],
        storage=row["map_bytes"],
        file=row["trace_sha256"],
    )


# Existing eight displays plus longitudinal/lateral speeds, triaxial
# acceleration and jerk in the level heading frame, and instantaneous cost.
RESOLUTION = np.r_[PRECISION, [100, 100, 1000, 1000, 1000, 1000, 1000, 1000, 1000]]


def telemetry(path, row, checks):
    with np.load(path, allow_pickle=False) as data:
        state = data["state"]
        events = [
            [round(float(p[0]) * 10), str(label)]
            for p, label in zip(data["plans"], data["reasons"], strict=True)
        ]
    if (
        len(state) != round(row["time_s"] * 10) + 1
        or max(0, len(events) - 1) != row["replans"]
        or not np.allclose(state[-1, 1:4], row["end"])
        or not np.allclose(state[:, 0], np.arange(len(state)) * 0.1)
        or any(j < 0 or j >= len(state) for j, _ in events)
    ):
        raise ValueError("unmatched trajectory")
    common = checks["common_scales"]
    v, a, j, cost = signals(
        state[:, 0], state[:, 4:7], state[:, 10:13], state[:, 7], common["cruise_target_mps"]
    )
    if not np.isclose(np.sqrt(np.mean(cost**2)), common["comfort_rms"], atol=1e-6, rtol=0):
        raise ValueError("inconsistent comfort weights")
    fields = np.column_stack([state_columns(state), v[:, :2], a, j, cost])
    bins = np.rint(fields * RESOLUTION).astype(int)
    delta = np.diff(bins, axis=0, prepend=np.zeros((1, fields.shape[1]), int)).T.astype("<i2")
    if not np.isfinite(fields).all() or not np.array_equal(
        np.cumsum(delta.astype(int), axis=1).T, bins
    ):
        raise ValueError("display overflow")
    return dict(deltas=packed(delta), n=len(state), events=events)


def preview_tile(a, split, key):
    if split == "review":
        # The same logged patrol also appears in the earlier challenge.
        header = 'window.FlightChunk("' + key + '",'
        s = (WEB / "challenge" / (key + ".js")).read_text()
        if not s.startswith(header) or not s.endswith(");\n"):
            raise ValueError("unexpected patrol image")
        return json.loads(s[len(header) : -3])
    page = read(WEB / "forecast" / (key + ".json"))
    if page["key"] != key:
        raise ValueError("wrong patrol image")
    tile = load_mesh_tile(a.maps, key, render=False)
    roof = read_roofs(a.maps, key, (0, 0, 1000, 1000)) | (tile.semantic == Land.BUILDING)
    p, _, seen = atlas("transfer", "context").read(key)
    flags = (
        (tile.semantic == Land.WATER).astype(int)
        + 2 * (tile.semantic == Land.ROAD)
        + 4 * roof
        + 8 * ~seen
        + 16 * 3
        + 128 * (tile.semantic == Land.TREE)
    )
    probs = np.rint(p[..., [INDEX[Land.WATER], INDEX[Land.ROAD]]] * 255).astype(np.uint8)
    if (
        np.abs(probs[seen] / 255.0 - p[..., [INDEX[Land.WATER], INDEX[Land.ROAD]]][seen]).max()
        > 0.001962
    ):
        raise ValueError("probability quantization")
    layers = np.stack((flags, probs[..., 0], probs[..., 1])).astype(np.uint8)
    return dict(rgb=page["rgb"], cells=packed(layers))


def media(a, split, tasks, stages):
    storage = a.storage / ("extended" if split == "review" else "transfer") / "tracks"
    visible, tiles, panels = {}, set(), {}
    for k, spec in tasks.items():
        if a.only and k not in a.only:
            continue
        task = spec["task"]
        tile = task["tile"]
        layers = parts(tile) if tile.endswith("+2") else ((tile, 0, 0),)
        tiles.update(t for t, _, _ in layers)
        results, paths, refs, recordings = {}, {}, {}, {}
        for step, ((rows, checks), names) in stages.items():
            if k not in rows:
                results[step] = None
                continue
            r = rows[k]
            sha = r["trace_sha256"]
            name = names[k]
            why = outcome(k, rows, checks)
            q = stat(r, checks[k], why)
            if name not in recordings:
                path = storage / FOLDERS.get(name, name) / (k + ".npz")
                if digest(path) != sha:
                    raise ValueError("track has changed: " + str(path))
                if sha not in refs:
                    refs[sha] = str(len(refs))
                    f = telemetry(path, r, checks[k])
                    if f["n"] != checks[k]["ticks"]:
                        raise ValueError("wrong telemetry")
                    paths[refs[sha]] = f
                q.update(path=refs[sha])
                recordings[name] = q
            elif {i: j for i, j in recordings[name].items() if i != "path"} != q:
                raise ValueError("reused path scored inconsistently")
            results[step] = name
        if not recordings and any(results.values()):
            raise ValueError("refusal logged as a flight")
        group = spec["group"]
        visible[k] = dict(
            group=group,
            area=origins(split, spec),
            parts=layers,
            follow=group in FOLLOW,
            task=task,
            perturb=spec["perturb"],
            chord=spec["chord_m"],
            blocked=spec["chord_fences"],
            obstacles=spec["chord_obstacles"],
            origins=results,
            runs=recordings,
        )
        panels.setdefault(group, {})[k] = paths
    return visible, tiles, panels


def template(playback, inline=None):
    text = (SOURCE / "index.html").read_text()
    text = text.replace("/*THEME*/", (SOURCE / "screen.css").read_text())
    text = text.replace("/*PLAYER*/", (SOURCE / "compare.js").read_text())
    return text.replace(
        "/*INDEX*/", "window.missions=" + compact(playback) + ";\n" + (inline or "")
    )


def build(a):
    # Production uses the two registered controls on the unseen geography.
    # The larger ladder of retrospective policy experiments is review-only.
    plan = {s: a.last for s in a.split}
    if a.registered:
        if set(a.split) != set(PLACES) or a.last != STEPS[-1] or a.only:
            raise ValueError("the release requires every request on both panels")
        plan["transfer"] = "survey"
    partial = a.last != STEPS[-1] or a.only or len(a.split) < 2
    if partial and not a.preview:
        raise ValueError("incomplete runs can only be inspected with --preview")
    home = a.preview or SITE
    if a.preview and (
        home == WEB or WEB in home.resolve().parents or ROOT in home.resolve().parents
    ):
        raise ValueError("preview must be outside the repository")
    data = dict(
        scale=RESOLUTION.tolist(),
        stages={s: list(STEPS[: STEPS.index(last) + 1]) for s, last in plan.items()},
        panels={},
        preview=bool(partial),
    )
    chunks = {}
    for split in a.split:
        tasks, stages = policies(split, plan[split])
        scores = rollup(split, tasks, stages)
        if not a.preview:
            record(OUTPUT / (split + ".json"), scores, a.check)
        for k, info in scores["stages"].items():
            z = info["outcomes"]["all"]
            print(
                split,
                k,
                z["combined"],
                "/",
                z["requests"],
                "unsafe",
                len(z["unsafe"]),
                z["counts"],
                flush=True,
            )
        if a.summary:
            continue
        visible, tiles, groups = media(a, split, tasks, stages)
        data["panels"][split] = visible
        for t in sorted(tiles):
            content = preview_tile(a, split, t)
            if t in chunks and chunks[t] != content:
                raise ValueError("incompatible image")
            chunks[t] = content
        for g, body in groups.items():
            chunks[split + "-" + g] = body
        print(
            split,
            len(visible),
            "requests",
            len(tiles),
            "tiles",
            sum(len(p) for g in groups.values() for p in g.values()),
            "distinct traces",
            flush=True,
        )
    if a.summary:
        return
    for k, value in chunks.items():
        save(home / (k + ".json"), compact(value) + "\n", a.check)
    head = "window.archive=" + compact(chunks) + ";"
    save(home / "index.html", template(data), a.check)
    if a.standalone:
        save(a.standalone / NAME, template(data, head), a.check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--preview", type=Path)
    p.add_argument("--standalone", type=Path)
    p.add_argument("--split", choices=PLACES, default=list(PLACES), nargs="+")
    p.add_argument(
        "--registered",
        action="store_true",
        help="publish all review steps and the two preselected transfer controls",
    )
    p.add_argument("--last", choices=STEPS, default=STEPS[-1])
    p.add_argument("--only", nargs="+")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--check", action="store_true")
    build(p.parse_args())
