"""Fly a structured Zürich mission with an optional prior mapping flight.

The local arm has no earlier patrol. Survey-enabled modes read separate
survey returns. On a follow mission only, the context variant also uses
survey probabilities conditioned on public land cover. An intent is a
proposal. Execution always requires new observations. Simulation only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .airframe import vehicle_limits
from .departure import forced_entry
from .governor import launch_scene
from .report import dumps, payload, write_player, write_tables
from .route_io import encode_route, parse_route, read_route
from .route_loop import test_route as simulate
from .zurich_cli import panorama

MODES = (
    "local",
    "passage",
    "brake",
    "repair",
    "renewal",
    "elastic",
    "sightline",
    "link",
    "connected",
    "arrival",
)


def speed_cap(route):
    return min(vehicle_limits(route.band, route.speed).cruise, route.speed + 1.0)


def model(data):
    from .vision.deployment import Pack
    from .vision.fusion import Fusion

    return Fusion(
        Pack(data / "deploy/portable-fp8fit-r1", "portable", reuse_scan=True),
        data / "fusion/fp8fit.onnx",
        fast_texture=True,
    )


def source(data, maps, route):
    from .vision.mosaic import datum, slices
    from .vision.shore import ShoreMap
    from .vision.terrain_route import read_surface

    folder = data / "returns"
    catalog = json.loads((folder / "tiles.json").read_bytes())
    base = route.tile.removesuffix("+2")
    keys = {base}
    if route.tile.endswith("+2"):
        keys.update(k for k, _, _ in slices(route.tile, route.crop))
    if not keys <= set(catalog):
        raise ValueError("no prior survey for " + ", ".join(sorted(keys - set(catalog))))
    vertical = {k: datum(maps, k) for k in keys}
    heights = read_surface(folder, catalog, route.tile, route.crop, vertical)
    posterior = None
    if any(r.effect == "follow" and r.weight > 0 for r in route.rules):
        bank = {"transfer": "transfer24/context", "review": "alignment/context/maps"}
        areas = {catalog[k]["split"] for k in keys}
        if len(areas) != 1:
            raise ValueError("one semantic atlas must cover the whole patrol")
        posterior = ShoreMap(data / bank[areas.pop()])
    return heights, posterior


def clock_notes(orders):
    return [dict(time=o["time"], **o["retime"]) for o in orders if o.get("retime")]


def fly(data, maps, net, name, route, launch, method, *, seed, perturb, viewer):
    from .glide import Glide
    from .vision.arrival import Arrival
    from .vision.chart import link_costs
    from .vision.connected import Connected
    from .vision.detour import Detour
    from .vision.elastic import ElasticCourse
    from .vision.launch_guard import GuardedPassage
    from .vision.link_review import LinkReview
    from .vision.occlusion import Sightline
    from .vision.passages import Passage
    from .vision.renewal import Renewal

    calls = []
    sizes = []
    releases = []
    info = {"policy": method, "survey": False, "prior": None, "orders": calls}
    info["releases"] = releases
    navigator = Glide
    chart = None
    if method != "local":
        heights, chart = source(data, maps, route)
        base = {
            "passage": Passage,
            "brake": GuardedPassage,
            "repair": Detour,
            "renewal": Renewal,
            "elastic": ElasticCourse,
            "sightline": Sightline,
            "link": LinkReview,
            "connected": Connected,
            "arrival": Arrival,
        }[method]
        info.update(
            survey=True,
            prior=chart.source_label if chart else None,
            height_bytes=heights.nbytes,
            observed=int((heights.count > 0).sum()),
        )

        class Guided(base):
            def __init__(self, *args):
                super().__init__(*args, readings=heights)
                self.orders = calls

            def decide(self, *args):
                sizes.append(self.guide_bytes)
                revision = super().decide(*args)
                if self.allow is not None and self.published == args[1]:
                    motion = self.allow.motion
                    n = round(self.allow.shared / motion.dt)
                    if n < 0 or n >= len(motion.position):
                        raise RuntimeError("inconsistent grant")
                    releases.append(
                        dict(
                            time=float(args[1]),
                            dt=motion.dt,
                            through=n,
                            terminal=self.allow.terminal,
                            path=motion.position.round(4).tolist(),
                        )
                    )
                trial = getattr(self, "launch_trial", None)
                if trial is not None and "screen" not in info:
                    info["screen"] = dict(
                        duration=trial.trajectory.duration,
                        pad_m=trial.pad,
                        peak_error_m=trial.peak_error,
                    )
                return revision

        navigator = Guided
    with link_costs(Passage.gap, 0.0):
        run = simulate(
            maps,
            net,
            name,
            route,
            launch,
            ceiling=speed_cap(route),
            seed=seed,
            perturb=perturb,
            chart=chart,
            priced=True,
            viewer=viewer,
            navigator=navigator,
            interval=True,
        )
    if method != "local":
        for m, n in zip(run.maps, sizes, strict=True):
            m.stored_bytes += n
    return run, info


def registered(root, selector):
    """Return only the mission, sensor seed and perturbation flag to the pilot."""
    family, sep, key = selector.partition("/")
    paths = {"review": "extended", "transfer": "transfer24"}
    if family not in paths or not sep or not key:
        raise ValueError("choose review/<id> or transfer/<id>")
    archive = root / paths[family] / "tasks.json"
    record = json.loads(archive.read_bytes())["tasks"].get(key)
    if record is None:
        raise ValueError("unknown mission " + selector)
    route, launch = parse_route(record["task"])
    return key, route, launch, record["seed"], record["perturb"]


def main(argv=None):
    p = argparse.ArgumentParser(prog="bevflight course", description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--map-root", type=Path, help="directory of the simulator's mesh tiles")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--mission", type=Path, default=Path("examples/missions/bend-glare.json"))
    which.add_argument("--case", help="replay a recorded mission, e.g. transfer/low-16")
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--method", choices=MODES, default="arrival")
    p.add_argument("--compare", choices=MODES)
    p.add_argument("--seed", type=int, help="image noise seed for custom missions (default 409)")
    p.add_argument(
        "--perturb", action="store_true", help="apply paired exposure and noise changes"
    )
    p.add_argument("--out", type=Path, default=Path("runs/course"))
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--tables-only", action="store_true")
    a = p.parse_args(argv)
    if a.compare == a.method or (a.seed is not None and a.seed < 0):
        p.error("choose distinct policies and a nonnegative seed")
    if a.case:
        if a.perturb or a.seed is not None:
            p.error("the selected case already fixes a seed and capture conditions")
        key, route, launch, a.seed, a.perturb = registered(a.reports, a.case)
    else:
        key = a.mission.stem
        route, launch = read_route(a.mission)
        if a.seed is None:
            a.seed = 409
    if route.search:
        p.error("use the rig command for visual queries")
    maps = a.map_root or a.root
    scene = launch_scene(maps, key, route, launch, False, "main", speed_cap(route))
    proof = forced_entry(
        scene.grid, scene.mission.geofences(scene.grid), scene.initial, scene.limits
    )
    a.out.mkdir(exist_ok=True, parents=True)
    request = dict(
        case=a.case,
        task=encode_route(route, launch),
        seed=a.seed,
        perturb=a.perturb,
        ceiling_mps=speed_cap(route),
        policy=a.method,
        comparison=a.compare,
        declined=asdict(proof) if proof else None,
    )
    (a.out / "request.json").write_text(dumps(request) + "\n")
    if proof:
        print("Declined before launch. The initial state forces entry into a declared exclusion.")
        return 2
    net = model(a.root)
    shown = []
    ok = False
    for i, method in enumerate(filter(None, (a.method, a.compare))):
        run, info = fly(
            a.root,
            maps,
            net,
            key,
            route,
            launch,
            method,
            seed=a.seed,
            perturb=a.perturb,
            viewer=not a.tables_only,
        )
        directory = a.out if i == 0 else a.out / method
        write_tables(directory, run)
        (directory / "permissions.json").write_text(dumps(info) + "\n")
        metrics = run.metrics()
        total = sum(len(order.get("checks", ())) for order in info["orders"])
        if total != len(info["releases"]):
            raise RuntimeError("missing stop check")
        print(
            f"{method} {run.status}, {metrics['time_s']:.1f} s, "
            f"{metrics['distance_m']:.1f} m, {metrics['replans']} replans, "
            f"{total} short releases"
        )
        if i == 0:
            ok = run.status == "arrived"
        if not a.tables_only:
            item = payload(run, method)
            item["releases"] = info["releases"]
            if method in ("sightline", "link", "connected", "arrival"):
                item["clock_notes"] = clock_notes(info["orders"])
            if a.case == "transfer/terraces-05":
                item["display_title"] = ["Leaving the upper waypoint", "从最高航点出发"]
            if a.case == "review/low-18":
                item["display_title"] = ["On the other side of the trees", "终点在树墙另一侧"]
            if a.case == "review/road-24":
                item["display_title"] = [
                    "Where the road breaks up",
                    "道路断开时从哪里穿过",
                ]
            if a.case == "transfer/low_gate-03":
                item["display_title"] = [
                    "One bend with a speed adjustment",
                    "弯道前的一次调速",
                ]
            if key == "bend-glare":
                item["display_title"] = ["River bend in changing light", "光照变化下的沿河弯道"]
            if a.case == "transfer/low-16":
                item["display_title"] = [
                    "Fixed altitude through a narrow gap",
                    "固定高度穿越狭窄通道",
                ]
            shown.append(item)
        del run
    if shown:
        output = a.out / "replay.html"
        write_player(output, panorama(maps, route.tile, shown), a.lang)
        print(output.resolve().as_uri())
    return 0 if ok else 2
