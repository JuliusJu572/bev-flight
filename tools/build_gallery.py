"""Replay the Zürich gallery with the same models used by the flight CLI."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from demo_labels import labels
from PIL import Image
from score_zurich import score

from bevflight.gallery import FAMILY
from bevflight.gallery import GALLERY as ROUTES
from bevflight.model import Land
from bevflight.report import dumps, payload, task_metrics, write_player
from bevflight.route_io import encode_route
from bevflight.zurich import IDS
from bevflight.zurich_cli import VARIANTS, atlas_replay, load_profile, options, panorama
from bevflight.zurich_flights import fly

RECIPES = {
    name: {
        "sensor": "sensor",
        "handoff": "handoff",
        "comfort": "comfort",
    }.get(
        FAMILY[name], {"river": "mission", "bend": "corridor", "boulevard": "corridor"}.get(name)
    )
    for name in ROUTES
}
LABELS = labels()


def web_previews(data, *, quality=92, bank=None):
    """Transcode display strips only. Keep all frames, cells and scalar logs."""
    if bank:
        from preview_study import cached

        entry = cached(data["feeds"], quality, bank)
        data.update(preview_metrics=entry["profile"], preview_webp=True, feeds=entry["frames"])
        return data
    strips = []
    for text in data["feeds"]:
        with Image.open(BytesIO(base64.b64decode(text))) as image:
            buf = BytesIO()
            image.save(buf, "WEBP", quality=quality, method=2)
            strips.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    data.update(preview_webp=True, feeds=strips)
    return data


def evaluate(run, name):
    route = ROUTES[name]
    group = FAMILY[name]
    if group == "refusal":
        group = "absent" if route.search else "enclosed"
    elif group == "bend":
        group = "corridor"
    elif route.via and group == "mixed":
        group = "patrol"
    return score(run, group, route)


def sample_track(ticks):
    """A point every second and the true final sample for the overview only."""
    rows = [ticks[0]]
    for row in ticks[1:-1]:
        if row[0] - rows[-1][0] >= 1 - 1e-6:
            rows.append(row)
    rows.append(ticks[-1])
    return [[round(float(v), 2) for v in row[:4]] for row in rows]


def cell_log(run):
    """Show a real cell near the middle of the river flight with a full window.

    Pick the nearest complete window starting below 85% class confidence.
    Reference labels and subsequent predictions never rank the candidates.
    The weak label and reference surface are attached after the run for context.
    """
    g = run.scene.grid
    mid = np.mean([run.scene.initial.position, run.scene.goal], axis=0)
    x, y = g.axes()
    closest = np.argsort(np.hypot(x[None, :] - mid[0], y[:, None] - mid[1]).ravel())
    for cell in closest[:1000]:
        rows = []
        for m in run.maps:
            i = np.searchsorted(m.visible, cell)
            if i >= len(m.visible) or m.visible[i] != cell:
                rows = []
                continue
            raw = np.frombuffer(m.evidence, np.uint8).reshape(-1, 11)[i]
            if raw[9] == 1:
                rows = []
            if int(raw[9]) != len(rows) + 1:
                rows = []
                continue
            prob = raw[:6].astype(float)
            rows.append(
                dict(
                    t=m.time,
                    n=int(raw[9]),
                    z=round((int(raw[6]) + 256 * int(raw[7])) / 10 - 100, 1),
                    sigma=round(raw[8] / 60, 3),
                    p=(prob / prob.sum()).round(5).tolist(),
                    soft_cost=round(raw[10] / 32, 3),
                )
            )
            if len(rows) == 5:
                if max(rows[0]["p"]) >= 0.85:
                    rows = []
                    continue
                return dict(
                    tile=ROUTES["river"].tile,
                    xy=g.centre(int(cell % g.width), int(cell // g.width)),
                    classes=[Land(k).name for k in IDS],
                    reference=Land(run.scene.semantic.flat[cell]).name,
                    surface=float(run.scene.top.flat[cell]),
                    frames=rows,
                )
    raise ValueError("no central cell with a complete time window")


def make_one(a, net, name):
    spec = RECIPES[name]
    primary, control = VARIANTS.get(spec, ("main", None))
    variants = {}
    river_cell = None
    main_scene = None
    for key, variant in [(primary, "main"), (control, control)]:
        if key is None:
            continue
        run = fly(a.root, net, name, variant, route=ROUTES[name])
        if main_scene is None:
            main_scene = run.scene
        data = payload(run, key)
        if variant == "main":
            track = sample_track(data["ticks"])
        if variant == "main" and name == "river":
            river_cell = cell_log(run)
        # Use the identical scoring rule even when its preference is disabled.
        check = task_metrics(replace(run, scene=main_scene))
        variants[key] = dict(
            metrics=data["metrics"],
            assessment=evaluate(run, name),
            scored_rules=check,
            reasons=[(e["time"], e["reason"]) for e in data["events"]],
        )
        path = a.cache / f"{name}-{key}.json.gz"
        with gzip.open(path, "wt", compresslevel=3, encoding="utf8") as fp:
            fp.write(dumps(data, compact=True))
        print(
            name,
            key,
            run.status,
            data["metrics"]["time_s"],
            "s",
            "band_s",
            variants[key]["assessment"]["time_in_band_s"],
            "pass",
            variants[key]["assessment"]["pass_mission"],
            flush=True,
        )
        del data, run
    manifest = dict(
        profile=a.profile,
        route=encode_route(ROUTES[name]),
        group=FAMILY[name],
        track=track,
        device=net.device,
        temporal=net.temporal,
        tile=ROUTES[name].tile,
        variants=variants,
        cell=river_cell,
    )
    (a.cache / f"{name}.json").write_text(dumps(manifest) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    options(cli)
    cli.add_argument("--out", type=Path, default=Path("runs/gallery"))
    cli.add_argument("--report", type=Path, default=Path("runs/gallery.json"))
    cli.add_argument("--cache", type=Path, default=Path("runs/gallery-cache"))
    cli.add_argument(
        "--previews", type=Path, help="pixel-checked display frames from preview_study.py"
    )
    cli.add_argument("--resume", action="store_true", help="reuse a matching cache in this run")
    cli.add_argument("--standalone", action="store_true", help="embed all display files and PNGs")
    cli.add_argument(
        "--atlas",
        action="store_true",
        help="serve shared ../atlas files and binary telemetry over HTTP",
    )
    cli.add_argument("--only", nargs="+", choices=tuple(RECIPES))
    cli.add_argument(
        "--repack",
        action="store_true",
        help="refresh viewer assets without rerunning cached simulations",
    )
    cli.add_argument("--lang", choices=["zh", "en"], default="zh")
    a = cli.parse_args()
    if a.standalone and a.atlas:
        cli.error("use --standalone or --atlas")
    a.cache.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    a.report.parent.mkdir(exist_ok=True, parents=True)
    net = None if a.repack else load_profile(a)
    report = {}
    for name in a.only or RECIPES:
        meta = a.cache / f"{name}.json"
        spec = json.loads(meta.read_text()) if (a.repack or a.resume) and meta.is_file() else {}
        pair = VARIANTS.get(RECIPES[name], ("main", None))
        keys = [k for k in pair if k]
        valid = (
            spec.get("route") == encode_route(ROUTES[name])
            and spec.get("profile") == a.profile
            and (a.repack or spec.get("device") == net.device)
            and list(spec.get("variants", {})) == keys
            and all((a.cache / f"{name}-{k}.json.gz").is_file() for k in keys)
        )
        if not valid:
            if a.repack:
                cli.error(f"cache missing or mismatched for {name} with --profile {a.profile}")
            make_one(a, net, name)
            spec = json.loads(meta.read_text())
        runs = []
        for key in spec["variants"]:
            with gzip.open(a.cache / f"{name}-{key}.json.gz", "rt", encoding="utf8") as fp:
                data = json.load(fp)
                data["display_title"] = LABELS[name]["title"][::-1]
                runs.append(data if a.standalone else web_previews(data, bank=a.previews))
                del data
        write_player(
            a.out / f"{name}.html",
            atlas_replay(spec["tile"], runs) if a.atlas else panorama(a.root, spec["tile"], runs),
            a.lang,
            share_city="atlas" if a.atlas else not a.standalone,
        )
        del runs
        report[name] = spec
        print("Packed", name, (a.out / f"{name}.html").stat().st_size, flush=True)
    a.report.write_text(dumps(report) + "\n")


if __name__ == "__main__":
    main()
