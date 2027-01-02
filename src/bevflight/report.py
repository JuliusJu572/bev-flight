"""Portable traces, detailed tables and a self-contained browser replay."""

from __future__ import annotations

import base64
import csv
import gzip
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import numpy as np

from .comfort import signals
from .model import Land
from .navigation import Revision
from .simulation import Run
from .vision.feeds import feeds


def dumps(value, *, compact=False) -> str:
    text = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
        default=lambda obj: obj.item() if isinstance(obj, np.generic) else obj.tolist(),
    )
    # The payload is inserted in a script element in an offline HTML document.
    return text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def event(rev: Revision, *, display=False):
    p = rev.plan
    ref = rev.reference
    base = dict(
        time=rev.time,
        reason=rev.reason,
        method=ref.method,
        duration=ref.duration,
        cost=p.cost,
        comfort_cost=p.comfort_cost,
        expanded=p.expanded,
        candidates=p.candidates,
        frontier=p.frontier,
        indirect=p.indirect,
        sightline=p.sightline,
        tail_cost=p.tail_cost,
        seam=asdict(rev.seam) if rev.seam else None,
    )
    if not display:
        return {**base, "path_m": p.points.tolist(), "nodes_xykhm": p.nodes}
    return {
        **base,
        "nodes": p.points.round(3).tolist(),
        "dt": ref.dt,
        "path": ref.position.round(3).tolist(),
    }


def _intervals(ids):
    """Run-length encode consecutive visible cells."""
    if not len(ids):
        return []
    split = np.nonzero(np.diff(ids) != 1)[0]
    return (
        np.stack((ids[np.r_[0, split + 1]], ids[np.r_[split, len(ids) - 1]]), 1).ravel().tolist()
    )


def _maps(run: Run):
    previous = {}
    out = []
    for m in run.maps:
        current = {
            int(i): (round(g, 1), round(t, 1), int(label), int(approx))
            for i, g, t, label, approx in m.cells
        }
        out.append(
            dict(
                time=m.time,
                new=m.new,
                bytes=m.stored_bytes,
                update=[[i, *v] for i, v in current.items() if previous.get(i) != v],
                remove=sorted(previous.keys() - current.keys()),
                visible=_intervals(m.visible),
                air=m.air.round(1).tolist(),
                evidence=base64.b64encode(m.evidence).decode("ascii") if m.evidence else None,
                nadir=base64.b64encode(m.nadir).decode("ascii") if m.nadir else None,
                band=base64.b64encode(m.band).decode("ascii") if m.band else None,
            )
        )
        previous = current
    return out


def task_metrics(run: Run):
    """Score rules using truth after the flight, independent of onboard estimates.

    Distance is sampled at the centre of each traversed grid cell, weighted
    by arc length so that stationary turns and final hover do not dominate.
    """
    s = run.scene
    if not s.mission.rules:
        return []
    field = s.mission.field(s.grid, s.semantic, np.ones(s.grid.shape, bool))
    path = np.array([t.state.position for t in run.ticks])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    ids = np.array([s.grid.index(*p[:2]) for p in path[1:]], dtype=int).reshape(-1, 2)
    valid = (ids >= 0).all(1) & (ids[:, 0] < s.grid.width) & (ids[:, 1] < s.grid.height)
    x, y = ids[valid].T
    out = []
    for rule, distances in zip(s.mission.rules, field.distances, strict=True):
        d = distances[y, x]
        weights = steps[valid]
        entry = dict(kind=rule.kind.name.lower(), effect=rule.effect)
        if not len(d) or not np.isfinite(d).all() or not weights.sum():
            out.append(
                {
                    **entry,
                    "mean_distance_m": None,
                    "min_distance_m": None,
                    "within_buffer_fraction": None,
                }
            )
        else:
            out.append(
                {
                    **entry,
                    "mean_distance_m": float(np.average(d, weights=weights)),
                    "min_distance_m": float(d.min()),
                    "within_buffer_fraction": float(np.average(d <= rule.buffer, weights=weights)),
                }
            )
    return out


def kinematics(run: Run):
    return signals(
        np.array([t.time for t in run.ticks]),
        np.array([t.state.velocity for t in run.ticks]),
        np.array([t.acceleration for t in run.ticks]),
        np.array([t.state.yaw for t in run.ticks]),
        run.scene.limits.target,
        run.policy.weights.scales,
    )


def payload(run: Run, name="main"):
    """Only the viewer and scorer receive the complete, synthetic truth layers."""
    s = run.scene
    g = s.grid
    field = s.mission.field(g, s.semantic, np.ones(g.shape, bool))
    ticks = []
    for t in run.ticks:
        st = t.state
        row = [
            t.time,
            *st.position,
            st.yaw,
            np.linalg.norm(st.velocity),
            np.linalg.norm(t.acceleration),
            np.linalg.norm(t.command),
            *t.reference,
            t.agl,
            t.clearance if isfinite(t.clearance) else None,
            *t.command,
            t.yaw_rate,
            st.pitch,
            st.roll,
        ]
        ticks.append([None if a is None else round(float(a), 4) for a in row])
    events = [event(rev, display=True) for rev in run.revisions]
    if run.stop_time is not None:
        stop = run.stop_reference
        events.append(
            dict(
                time=run.stop_time,
                reason=run.status,
                method="C2 stop" if stop else "stop",
                duration=stop.duration if stop else 0,
                dt=stop.dt if stop else 1,
                path=stop.position.round(3).tolist() if stop else [],
                nodes=[],
                seam=None,
                cost=0,
                expanded=0,
                candidates=0,
                frontier=False,
                indirect=False,
                tail_cost=0,
            )
        )
    return dict(
        id=name,
        scene=s.name,
        mode=run.mode,
        chart_digest=run.chart_digest,
        guide_source=getattr(
            run.corridor_guide, "source_label", "aerial RGB" if run.chart_digest else "onboard"
        )
        if run.corridor_guide
        else None,
        guide=(
            run.corridor_guide.ribbon.points.tolist()
            if run.corridor_guide and run.chart_digest and run.corridor_guide.ribbon is not None
            else None
        ),
        metrics=run.metrics(),
        detail=run.detail,
        task=task_metrics(run),
        grid=asdict(g),
        limits=asdict(s.limits),
        band_m=run.policy.weights.influence,
        proximity=run.policy.weights.proximity,
        start=s.initial.position,
        goal=run.search.waypoints[0] if run.search else s.goal,
        search=run.search.events if run.search else [],
        prompt=run.search.prompt if run.search else None,
        range=s.sensor_range,
        footprint=asdict(s.footprint) if s.footprint else None,
        rules=asdict(s.mission),
        ticks=ticks,
        dynamics=np.column_stack(kinematics(run)).round(4).tolist(),
        maps=_maps(run),
        feeds=feeds(run),
        events=events,
        truth=dict(
            mesh=dict(
                data=base64.b64encode(s.display_surface.tobytes()).decode("ascii"),
                shape=s.display_surface.shape,
            )
            if s.display_surface is not None
            else None,
            photo=base64.b64encode(s.photo).decode("ascii") if s.photo else None,
            labels=s.semantic.ravel().tolist(),
            ground=s.ground.round(1).ravel().tolist(),
            top=s.top.round(1).ravel().tolist(),
            blocked=np.flatnonzero(field.blocked).tolist(),
            cost=field.cost.ravel().round(2).tolist(),
        ),
    )


def write_replay(path: Path, runs: dict[str, Run], language: str = "en"):
    """Bundle the player and data. It works without a server or network requests."""
    if not runs or language not in {"en", "zh"}:
        raise ValueError("provide at least one run and language en or zh")
    write_player(path, [payload(run, name) for name, run in runs.items()], language)


def city_js():
    """Use identical shader sources in the offline replay and city explorer."""
    script = Path(__file__).with_name("city.js").read_text("utf8")
    script = script.replace(
        "__CITY_FAR__", Path(__file__).with_name("city_far.js").read_text("utf8")
    )
    for key, name in [
        ("__CITY_MATERIAL__", "city_material.glsl"),
        ("__CITY_DETAIL__", "city_high.glsl"),
        ("__TREE_VERT__", "city_tree.vert.glsl"),
        ("__TREE_FRAG__", "city_tree.frag.glsl"),
    ]:
        script = script.replace(key, json.dumps(Path(__file__).with_name(name).read_text("utf8")))
    return script


def web_shell(template: str, folder: Path) -> str:
    """Cache the WebGL renderer and styles once for the whole atlas.

    The standalone CLI does not call this function. It retains all scripts,
    styles, shaders and flight data in a single HTML file.
    """
    import hashlib

    front, style = template.split("<style>", 1)
    css, rest = style.split("</style>", 1)
    markup, script = rest.split("<script>", 1)
    js, tail = script.split("startReplay(__FLIGHT_DATA__)", 1)
    refs = []
    for name, data in [("player.css", css), ("player.js", js)]:
        raw = data.encode("utf8")
        asset = folder / name
        if not asset.exists() or asset.read_bytes() != raw:
            asset.write_bytes(raw)
        refs.append(name + "?v=" + hashlib.sha256(raw).hexdigest()[:12])
    return (
        front
        + f'<link rel="stylesheet" href="{refs[0]}">'
        + markup
        + f'<script src="{refs[1]}"></script>\n<script>\nstartReplay(__FLIGHT_DATA__)'
        + tail
    )


def write_player(
    path: Path,
    replay_runs: list[dict],
    language: str = "en",
    *,
    share_city: bool | str = False,
    library: bool = False,
):
    """Pack flight data. The gallery can share a local display asset across routes.

    The default CLI export remains a single, offline HTML file. Display assets
    never replace the flight's own measured, cropped layers or feed times.
    """
    if library and share_city != "atlas":
        raise ValueError("a shared player needs a web atlas")
    if not replay_runs or language not in {"en", "zh"}:
        raise ValueError("provide at least one run and language en or zh")
    # Comparisons share the same display image and relief. Avoid embedding
    # several megabytes twice. Neither input dictionary is mutated.
    packed_runs = [replay_runs[0]]
    for r in replay_runs[1:]:
        truth = r["truth"]
        first = replay_runs[0]["truth"]
        if (
            truth.get("photo")
            and truth["photo"] == first.get("photo")
            and truth.get("mesh") == first.get("mesh")
            and truth.get("city") == first.get("city")
        ):
            truth = dict(truth, photo=None, mesh=None, city=None, shared_display=True)
        packed_runs.append(dict(r, truth=truth))
    data = dict(language=language, kinds=[c.name.lower() for c in Land], runs=packed_runs)
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf8")
    template = template.replace("__CITY_JS__", city_js())
    template = template.replace(
        "__MAPS_JS__", Path(__file__).with_name("maps.js").read_text("utf8")
    )
    template = template.replace(
        "__VIEWS_JS__", Path(__file__).with_name("views.js").read_text(encoding="utf8")
    )
    template = template.replace(
        "__TRACES_JS__", Path(__file__).with_name("traces.js").read_text(encoding="utf8")
    )
    template = template.replace(
        "__SCENE_JS__", Path(__file__).with_name("scene3d.js").read_text(encoding="utf8")
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    if share_city == "atlas":
        from .replay_codec import pack_layers, pack_maps

        # One compressed telemetry file per page. Keep the web shell small
        # and permit the browser to reuse tiles between different flights.
        city = packed_runs[0]["truth"]["city"]
        data["atlas"] = [dict(key=city["tile"], dx=0, dy=0), *city.get("adjacent", ())]
        for i, r in enumerate(packed_runs):
            packed_runs[i] = pack_maps(
                dict(
                    r,
                    truth=dict(
                        r["truth"], city=None, mesh=None, photo=None, shared_display=bool(i)
                    ),
                )
            )
        data["runs"] = [pack_layers(r) for r in packed_runs]
        blob = path.with_suffix(".bev")
        blob.write_bytes(
            gzip.compress(dumps(data, compact=True).encode("utf8"), compresslevel=6, mtime=0)
        )
        body = dumps({"file": blob.name}, compact=True)
        if library:
            # The query selects a flat, safe filename in the same directory.
            # One player, including shaders, is shared across the catalogue.
            import re

            if not re.fullmatch(r"trial-[a-z0-9_-]+", path.stem):
                raise ValueError("invalid catalogue key")
            path = path.parent / "district.html"
            body = """{catalogue:new URLSearchParams(location.search).get("trial")}"""
        html = web_shell(template, path.parent).replace("__FLIGHT_DATA__", body)
        if not path.is_file() or path.read_text(encoding="utf8") != html:
            path.write_text(html, encoding="utf8")
        return
    if share_city:
        import re

        main = packed_runs[0]
        truth = main["truth"]
        tile = (truth.get("city") or {}).get("tile", "")
        if not re.fullmatch(r"[0-9]{4}-[0-9]{4}", tile):
            raise ValueError("a shared display needs a valid tile")
        group = "quad-" if truth["city"].get("adjacent") else ""
        asset = f"shared/{group}{tile}.js"
        destination = path.parent / asset
        destination.parent.mkdir(exist_ok=True)
        display = {k: truth[k] for k in ("city", "photo", "mesh")}
        raw = ("window.BEV_DISPLAY=" + dumps(display, compact=True) + ";\n").encode()
        if not destination.is_file() or destination.read_bytes() != raw:
            destination.write_bytes(raw)
        template = template.replace("<script>", f'<script src="{asset}"></script>\n<script>', 1)
        data["display_tile"] = tile
        packed_runs[0] = dict(main, truth=dict(truth, photo=None, mesh=None, city=None))
    body = dumps(data, compact=True)
    if len(body) > 2**20:
        # All browsers with DecompressionStream can open this from file://.
        # Compress once before armouring to keep the entire replay portable.
        packed = gzip.compress(body.encode("utf8"), compresslevel=5, mtime=0)
        body = '"' + base64.b64encode(packed).decode("ascii") + '"'
    path.write_text(template.replace("__FLIGHT_DATA__", body), encoding="utf8")


def write_tables(folder: Path, run: Run):
    folder.mkdir(exist_ok=True, parents=True)
    metrics = {**run.metrics(), "rules": task_metrics(run), "detail": run.detail}
    (folder / "metrics.json").write_text(dumps(metrics) + "\n", encoding="utf8")
    if run.search:
        (folder / "search.json").write_text(
            dumps(dict(prompt=run.search.prompt, events=run.search.events)) + "\n", encoding="utf8"
        )
    events = [event(r) for r in run.revisions]
    (folder / "events.json").write_text(dumps(events) + "\n", encoding="utf8")
    config = dict(
        policy=asdict(run.policy),
        grid=asdict(run.scene.grid),
        initial=asdict(run.scene.initial),
        goal=run.search.goal if run.search else run.scene.goal,
        limits=asdict(run.scene.limits),
        mission=asdict(run.scene.mission),
        classes=[land.name.lower() for land in Land],
    )
    if run.corridor_guide is not None:
        config["guide"] = dict(
            source=getattr(
                run.corridor_guide, "source_label", "aerial RGB" if run.chart_digest else "onboard"
            ),
            manifest_sha256=run.chart_digest,
        )
    (folder / "settings.json").write_text(dumps(config) + "\n", encoding="utf8")
    with (folder / "flight.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "time_s",
                "x",
                "y",
                "z",
                "vx",
                "vy",
                "vz",
                "ax",
                "ay",
                "az",
                "yaw_rad",
                "pitch_rad",
                "roll_rad",
                "ref_x",
                "ref_y",
                "ref_z",
                "agl_est_m",
                "gap_truth_m",
                "cmd_vx",
                "cmd_vy",
                "cmd_vz",
                "cmd_yaw_rate",
            ]
        )
        for tick in run.ticks:
            st = tick.state
            writer.writerow(
                [
                    tick.time,
                    *st.position,
                    *st.velocity,
                    *tick.acceleration,
                    st.yaw,
                    st.pitch,
                    st.roll,
                    *tick.reference,
                    tick.agl,
                    tick.clearance if isfinite(tick.clearance) else None,
                    *tick.command,
                    tick.yaw_rate,
                ]
            )
    with (folder / "comfort.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "time_s",
                "v_forward",
                "v_left",
                "v_up",
                "a_forward",
                "a_left",
                "a_up",
                "j_forward",
                "j_left",
                "j_up",
                "comfort_index",
            ]
        )
        for tick, signals_row in zip(run.ticks, np.column_stack(kinematics(run)), strict=True):
            writer.writerow([tick.time, *signals_row])
    with (folder / "references.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            ["revision", "time_s", "local_s", "x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az"]
        )
        references = [(r.time, r.reference) for r in run.revisions]
        if run.stop_reference is not None:
            references.append((run.stop_time, run.stop_reference))
        for idx, (start, ref) in enumerate(references):
            for i, (p, v, a) in enumerate(
                zip(ref.position, ref.velocity, ref.acceleration, strict=True)
            ):
                writer.writerow([idx, start + i * ref.dt, i * ref.dt, *p, *v, *a])
