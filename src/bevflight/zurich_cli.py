"""Run reproducible demonstration flights on public Zürich terrain."""

from __future__ import annotations

import argparse
from pathlib import Path

from .gallery import GALLERY, expected_status
from .report import payload, write_player, write_tables
from .route_io import read_route, write_route
from .vision.context import ContextNetworks
from .vision.urban import Networks
from .zurich_flights import fly

VARIANTS = {
    "handoff": ("smooth", "raw"),
    "mission": ("rules", "plain"),
    "corridor": ("follow", "no_follow"),
    "comfort": ("steady", "fast"),
    "sensor": ("five", "one"),
    "guide": ("connected", "cells"),
    "speed-cap": ("capped", "headroom"),
}


def options(cli):
    cli.add_argument(
        "--root",
        type=Path,
        default=Path("examples/zurich"),
        help="directory with the geodata and local model heads",
    )
    cli.add_argument(
        "--profile",
        choices=("lite", "portable", "small", "base", "large"),
        default="portable",
        help="lite uses two cameras, the other profiles use five. The last three need an external encoder",
    )
    cli.add_argument(
        "--fusion",
        type=Path,
        help="optional ONNX temporal texture head after the semantic and depth stages",
    )
    cli.add_argument(
        "--deploy",
        type=Path,
        help="folder containing a prepacked ONNX manifest, e.g. runs/deploy/portable-fp16",
    )
    cli.add_argument(
        "--fast-texture",
        action="store_true",
        help="native 5×5 statistics for --fusion, requires ./accelerators/rays",
    )
    cli.add_argument(
        "--reuse-scan",
        action="store_true",
        help="project once and reuse compact visible IDs for a Portable ONNX pack",
    )
    cli.add_argument(
        "--coreml",
        action="store_true",
        help="try the CoreML execution provider for a pack, with CPU fallback",
    )
    cli.add_argument(
        "--ort-threads",
        type=int,
        choices=range(1, 9),
        default=1,
        help="intra-op threads for a deployment pack",
    )
    cli.add_argument(
        "--half",
        action="store_true",
        help="float16 torch weights, activations and inputs, float32 post-processing",
    )
    cli.add_argument("--encoder", type=Path, help="local Depth Anything V2 safetensors file")
    cli.add_argument("--refine", type=Path, help="override the range refinement directory")
    cli.add_argument(
        "--device",
        choices=("onnx", "auto", "cpu", "mps", "cuda"),
        help="defaults to ONNX for portable or lite, PyTorch auto for external encoders",
    )
    cli.add_argument("--memory-gib", type=float, default=3.0, help="MPS allocator budget")


def load_profile(a):
    if getattr(a, "fast_texture", False) and not getattr(a, "fusion", None):
        raise ValueError("--fast-texture requires --fusion")
    base = _load_base(a)
    if getattr(a, "fusion", None) is not None:
        from .vision.fusion import Fusion

        return Fusion(
            base,
            a.fusion,
            fast_texture=getattr(a, "fast_texture", False),
            coreml=getattr(a, "coreml", False),
            threads=getattr(a, "ort_threads", 1),
        )
    return base


def _load_base(a):
    adapted = a.profile not in ("lite", "portable")
    device = a.device or ("auto" if adapted else "onnx")
    folder_pack = getattr(a, "deploy", None)
    if folder_pack is not None:
        if adapted or device != "onnx" or a.encoder or a.refine or getattr(a, "half", False):
            raise ValueError(
                "use a matching lite or portable pack with ONNX and no external heads"
            )
        from .vision.deployment import Pack

        return Pack(
            folder_pack,
            a.profile,
            coreml=getattr(a, "coreml", False),
            threads=getattr(a, "ort_threads", 1),
            reuse_scan=getattr(a, "reuse_scan", False),
        )
    if getattr(a, "reuse_scan", False):
        raise ValueError("use --reuse-scan with --deploy and --profile portable")
    if getattr(a, "coreml", False) or getattr(a, "ort_threads", 1) != 1:
        raise ValueError("CoreML and ORT thread settings require --deploy")
    if getattr(a, "half", False) and device == "onnx":
        raise ValueError(
            "choose a PyTorch device for --half or pass the FP16 ONNX folder via --deploy"
        )
    if device != "onnx":
        from .vision.runtime import setup

        device = setup(device, memory_gib=a.memory_gib)
    if not adapted and a.encoder:
        raise ValueError("select small, base or large to use an encoder")
    if a.profile == "lite" and a.refine:
        raise ValueError("the lite profile omits the extra range heads")
    folder = a.root / (
        {"small": "adapted", "base": "base", "large": "large"}.get(a.profile, "compact")
    )
    encoder = (a.encoder or Path("runs/base") / f"{a.profile}.safetensors") if adapted else None
    if encoder and not encoder.is_file():
        raise FileNotFoundError(
            f"no {encoder}. Run python tools/fetch_encoder.py --size {a.profile}"
        )
    refine = None if a.profile == "lite" else a.refine or a.root / "mesh"
    kind = Networks if a.profile == "lite" else ContextNetworks
    return kind(
        folder,
        device,
        encoder,
        refine,
        surround=a.profile != "lite",
        half=getattr(a, "half", False),
    )


def backdrop(root, tile):
    """A cropped aerial panorama for offline display outside the active tile."""
    import base64
    import gzip
    import json
    from io import BytesIO

    import numpy as np
    from PIL import Image

    folder = root if (root / "horizon.json").is_file() else root / "horizon"
    if not (folder / "horizon.json").exists():
        return None
    info = json.loads((folder / "horizon.json").read_text())
    x, y = map(int, tile.split("-"))
    size = info["size"]
    span = min(7, size)
    left = max(0, min(size - span, x - info["west"] - span // 2))
    south = max(0, min(size - span, y - info["south"] - span // 2))
    step = info["step"]
    cells = 1000 // step
    z = np.frombuffer(gzip.decompress((folder / "elevation.gz").read_bytes()), "<u2").reshape(
        size * cells + 1, -1
    )
    sub = z[south * cells : (south + span) * cells + 1, left * cells : (left + span) * cells + 1]
    with Image.open(folder / "horizon.jpg") as image:
        sc = image.width // size
        top = size - (south + span)
        crop = image.crop((left * sc, top * sc, (left + span) * sc, (top + span) * sc))
        buf = BytesIO()
        crop.resize((1280, 1280), Image.Resampling.LANCZOS).save(buf, format="JPEG", quality=82)
    return dict(
        west=left + info["west"],
        south=south + info["south"],
        size=span,
        step=step,
        photo=base64.b64encode(buf.getvalue()).decode("ascii"),
        z=base64.b64encode(gzip.compress(sub.tobytes(), mtime=0)).decode("ascii"),
    )


def display_tiles(tile):
    if tile.endswith("+2"):
        from .vision.mosaic import parts

        return parts(tile)
    return ((tile, 0, 0),)


def atlas_replay(tile, runs):
    """Reference atlas tiles by ID only. Do not duplicate the display survey."""
    base, *neighbors = display_tiles(tile)
    city = dict(tile=base[0], adjacent=[dict(key=key, dx=x, dy=y) for key, x, y in neighbors])
    for data in runs:
        data["truth"].update(photo=True, mesh=None, city=city)
    return runs


def panorama(root, tile, runs):
    """Attach the uncropped display mesh after flight, never to a sensor or planner.

    The five-metre simulation grid and the metre-resolution display mesh may
    have different footprints. Leave the actual sensor thumbnails untouched.
    """
    import base64
    import json

    from .zurich import TARGET

    base, *neighbors = display_tiles(tile)
    tile = base[0]
    folder = root / tile
    photo_folder = root if tile == TARGET and (root / "ortho.jpg").is_file() else folder
    city = json.loads((folder / "geometry.json").read_text())
    city.update(
        geometry=base64.b64encode((folder / "geometry.gz").read_bytes()).decode("ascii"),
        shadow=base64.b64encode((folder / "shadow.png").read_bytes()).decode("ascii"),
        foliage=base64.b64encode((folder / "trees.bin").read_bytes()).decode("ascii"),
        detail=True,
        region=backdrop(root, tile),
    )
    image = photo_folder / "ortho.avif"
    if not image.is_file():
        image = photo_folder / "ortho.jpg"
    city["photo_mime"] = "image/avif" if image.suffix == ".avif" else "image/jpeg"
    photo = base64.b64encode(image.read_bytes()).decode("ascii")
    if neighbors:
        city["adjacent"] = []
        for key, x, y in neighbors:
            item = panorama(root, key, [{"truth": {}}])[0]["truth"]
            item["city"].pop("region", None)
            city["adjacent"].append(
                dict(key=key, dx=x, dy=y, data=item["city"], photo=item["photo"])
            )
    for data in runs:
        data["truth"].update(photo=photo, mesh=None, city=city)
    return runs


def main(argv=None):
    cli = argparse.ArgumentParser(prog="bevflight zurich", description=__doc__)
    options(cli)
    task = cli.add_mutually_exclusive_group()
    task.add_argument("--scene", choices=tuple(GALLERY), default="zurich")
    task.add_argument("--mission", type=Path, help="a structured Zürich task file")
    cli.add_argument(
        "--export-mission", type=Path, help="save the task as JSON and exit before inference"
    )
    cli.add_argument(
        "--map-root", type=Path, help="use a separate folder for tiles, e.g. runs/urban"
    )
    cli.add_argument("--lang", choices=("en", "zh"), default="en")
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--perturb", action="store_true")
    cli.add_argument(
        "--chart",
        type=Path,
        help="optional precomputed aerial RGB forecasts for corridor guidance",
    )
    cli.add_argument(
        "--sweep-map",
        type=Path,
        help="probabilities estimated from a previous simulated mapping flight",
    )
    cli.add_argument(
        "--corridor-guide",
        action="store_true",
        help="soft route prior from onboard observations alone if no --chart",
    )
    cli.add_argument(
        "--oblique-guide",
        action="store_true",
        help="onboard-only guidance using the additional oblique RGB verifier on follow missions",
    )
    cli.add_argument(
        "--wide-guide",
        action="store_true",
        help="three stabilised wide RGB verification cameras on a single corridor",
    )
    cli.add_argument(
        "--continuation",
        choices=("steer", "lines", "carry"),
        help="experiment with short local corridor forecasts, uses oblique RGB by default",
    )
    cli.add_argument("--tables-only", action="store_true")
    cli.add_argument("--compare", choices=tuple(VARIANTS))
    cli.add_argument(
        "--speed-cap",
        type=float,
        metavar="M/S",
        help="tighter horizontal limit, from the cruise target through the airframe limit",
    )
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--link-price",
        type=float,
        default=19.0,
        help="maximum 2-D gap surcharge per metre (try 5 for a softer guide)",
    )
    cli.add_argument(
        "--link-turn",
        type=float,
        default=0.0,
        help="optional 2-D intent turn cost in metres per squared 45-degree turn",
    )
    a = cli.parse_args(argv)
    if a.oblique_guide and a.chart:
        cli.error("--oblique-guide is an onboard-only comparison, omit --chart")
    alternate = bool(a.wide_guide or a.continuation)
    a.corridor_guide |= a.oblique_guide or alternate
    route, launch = read_route(a.mission) if a.mission else (GALLERY[a.scene], (0.0, 2.0, 0.0))
    if a.sweep_map:
        from .airframe import vehicle_limits
        from .vision.swath_map import SurveyMap

        if a.chart or a.oblique_guide or alternate or a.compare not in (None, "corridor"):
            cli.error("a sweep forecast can be used alone or with --compare corridor")
        if (
            sum(r.effect == "follow" and r.weight > 0 for r in route.rules) != 1
            or route.via
            or route.search
        ):
            cli.error("a sweep forecast requires one corridor and a single destination")
        a.chart = SurveyMap(a.sweep_map)
        if a.speed_cap is None:
            a.speed_cap = vehicle_limits(route.band, route.speed).cruise
    if a.compare == "guide":
        if a.chart or a.oblique_guide or alternate:
            cli.error("the guide comparison uses only the onboard cell probabilities")
        follow = [r for r in route.rules if r.effect == "follow" and r.weight > 0]
        if len(follow) != 1 or route.search or route.via:
            cli.error("the guide comparison needs one follow rule and a single destination")
        a.corridor_guide = True
    if alternate:
        if a.wide_guide and a.oblique_guide:
            cli.error("select the oblique or the wide inspection camera")
        if a.chart or a.compare or (a.link_price, a.link_turn) != (19.0, 0.0):
            cli.error(
                "the onboard camera experiment uses its own guide without a chart or comparison"
            )
        follow = [r for r in route.rules if r.effect == "follow" and r.weight > 0]
        if len(follow) != 1 or route.search or route.via:
            cli.error("the experiment needs one positive follow rule and a single destination")
    if (a.link_price, a.link_turn) != (19.0, 0.0) and not (a.chart or a.corridor_guide):
        cli.error("link costs require --chart or --corridor-guide")
    if a.compare == "speed-cap" and a.speed_cap is None:
        cli.error("specify --speed-cap for this comparison")
    if a.speed_cap is not None:
        from .airframe import vehicle_limits
        from .governor import governed

        if a.compare not in (None, "speed-cap", "corridor", "guide"):
            cli.error("a horizontal ceiling can be compared with speed-cap, guide or corridor")
        try:
            governed(vehicle_limits(route.band, route.speed), a.speed_cap, launch[1])
        except ValueError as exc:
            cli.error(str(exc))
    if a.export_mission:
        write_route(a.export_mission, route, launch)
        print(a.export_mission)
        return 0
    if a.mission:
        a.scene = next((k for k, r in GALLERY.items() if r == route), "custom")
    maps = a.map_root or a.root
    for tile, _, _ in display_tiles(route.tile):
        if not (maps / tile / "geometry.json").is_file():
            cli.error(f"missing 3D tile {tile} under {maps}. See DATA.md for --map-root")
    folder = a.out or Path("runs") / ("zurich-" + a.scene)
    net = load_profile(a)
    verify = None
    if a.wide_guide:
        from .vision.wide import WideInspector

        verify = WideInspector(a.root / "inspection-wide/surface.onnx")
    elif a.oblique_guide or a.continuation:
        from .vision.inspection import Inspector

        verify = Inspector(a.root / "inspection-context/surface.onnx")
    write_route(folder / "mission.json", route, launch)
    runs = {}
    primary, control = VARIANTS.get(a.compare, ("main", None))
    for name, variant in [(primary, "main"), (control, control)]:
        if name is None:
            continue
        from .vision.chart import link_costs

        with link_costs(a.link_price, a.link_turn, oblique=a.oblique_guide):
            settings = dict(
                route=route,
                launch=launch,
                seed=a.seed,
                perturb=a.perturb,
                viewer=not a.tables_only,
            )
            if alternate:
                from .vision.revisit import repeat_flight

                continuation = None
                if a.continuation:
                    continuation = dict(
                        extrapolate=a.continuation != "steer", inertia=a.continuation == "carry"
                    )
                run = repeat_flight(
                    maps,
                    net,
                    a.scene,
                    verify,
                    route,
                    launch,
                    a.seed,
                    a.perturb,
                    None,
                    keep=not a.tables_only,
                    continuation=continuation,
                    ceiling=a.speed_cap,
                )
            elif a.speed_cap is not None and variant != "headroom":
                from .governor import fly_limited

                run = fly_limited(
                    maps,
                    net,
                    a.scene,
                    "main" if variant == "cells" else variant,
                    ceiling=a.speed_cap,
                    chart=a.chart,
                    corridor_guide=a.corridor_guide and variant != "cells",
                    inspector=verify,
                    **settings,
                )
            else:
                run = fly(
                    maps,
                    net,
                    a.scene,
                    "main" if variant in ("headroom", "cells") else variant,
                    chart=a.chart,
                    inspector=verify,
                    corridor_guide=a.corridor_guide and variant != "cells",
                    **settings,
                )
        write_tables(folder if variant == "main" else folder / name, run)
        runs[name] = run
        print(a.scene, a.profile, net.device, name, run.status, round(run.ticks[-1].time, 1), "s")
    if not a.tables_only:
        traces = [payload(run, key) for key, run in runs.items()]
        write_player(folder / "replay.html", panorama(maps, route.tile, traces), a.lang)
    print(folder)
    expected = expected_status(a.scene)
    return 0 if runs[primary].status == expected else 2


if __name__ == "__main__":
    raise SystemExit(main())
