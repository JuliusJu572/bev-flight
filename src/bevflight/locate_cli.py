"""Run a rigid-camera flight from a launch pose and relative commands.

The default reader uses local ONNX graphs only. --weights adds open-vocabulary
proposals on each live RGB pair. --small supplies a separate Depth Anything V2
Small RGB encoder. --prior explicitly opts into earlier survey predictions.
Every accepted pose has its own original pixel and calibrated range estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .command import Request, readout
from .optical_record import Recorded, export
from .paired import fly, launch, pilot_args
from .report import dumps, payload, write_player, write_tables
from .rig_cli import example, paired_replay
from .surface_cli import example as pond
from .vision.alignment import AlignedMap
from .vision.pair_provider import Provider
from .vision.reobserve import Reobserved
from .vision.shore import ShoreMap
from .vision.square_head import load
from .vision.surface_fix import SurfaceEyes, SurfacePilot
from .vision.temporal_grounding import RegisteredPilot
from .vision.urban import Networks
from .vision.water_level import LayerEyes, LayerPilot
from .vision.wet_regions import RegionPilot
from .water import WaterOrder
from .zurich_cli import panorama


class LiveSurface(Recorded, SurfacePilot):
    pass


class LiveRegions(Recorded, RegionPilot):
    pass


class LiveLevel(Recorded, LayerPilot):
    pass


class LiveRegistered(Recorded, RegisteredPilot):
    pass


class LiveReobserved(Recorded, Reobserved):
    pass


class Small:
    """Live equivalent of the four 24x24 tapped feature maps used in training."""

    def __init__(self, checkpoint, device, memory_gib):
        import torch
        from safetensors import safe_open
        from torch.nn import functional as F

        from .vision.runtime import setup
        from .vision.transfer import DIGEST, DepthEncoder, verify

        verify(checkpoint, DIGEST)
        self.device = setup(device, memory_gib=memory_gib, threads=1)
        self.net = DepthEncoder(checkpoint, 12).eval()
        with safe_open(checkpoint, framework="pt") as f:
            table = f.get_tensor("backbone.embeddings.position_embeddings")
        patches = table[:, 1:].reshape(1, 37, 37, self.net.dim).permute(0, 3, 1, 2)
        square = F.interpolate(patches, size=(24, 24), mode="bicubic", align_corners=False)
        self.net.h = self.net.w = 24
        self.net.pos = torch.cat([table[:, :1], square.flatten(2).transpose(1, 2)], 1)
        if self.device != "cpu":
            self.net.half()
        self.net.to(self.device)

    def __call__(self, x):
        import torch

        if x.shape != (2, 3, 480, 480) or x.dtype != np.float32:
            raise ValueError("expected two normalized RGB frames")
        values = x.transpose(0, 2, 3, 1)
        pixels = np.ascontiguousarray(np.rint((values + 1) * 127.5), np.uint8)
        if not np.array_equal(values, pixels.astype(np.float32) / 127.5 - 1):
            raise ValueError("mismatched camera input")
        with torch.inference_mode():
            batch = torch.as_tensor(pixels).permute(0, 3, 1, 2)
            source = batch.to(device=self.device, dtype=self.net.cls.dtype) / 127.5 - 1
            y = torch.cat(self.net(source), 1).cpu().float().numpy()
        if y.shape != (2, 1536, 24, 24) or not np.isfinite(y).all():
            raise ValueError("invalid RGB descriptors")
        return np.clip(np.rint(y * 32), -127, 127) / 32


def earlier(args, request):
    if args.prior is None:
        return None, None, None
    area = "transfer24" if args.region == "transfer" else "alignment"
    folder = args.root / area / args.prior
    survey = (ShoreMap if args.prior == "context" else AlignedMap)(
        folder if area == "transfer24" else folder / "maps"
    )
    p, n, seen = survey.read(request.tile)
    x0, y0, x1, y1 = (int(v // 5) for v in request.route().crop)
    cut = np.s_[y0:y1, x0:x1]
    data = [np.where(seen[cut][..., None], v[cut], 0.0) for v in (p, n)]
    return (*data, survey.digest)


def mission(args):
    raw = (
        json.loads(args.request.read_text())
        if args.request
        else (pond() if args.named else example())
    )
    if args.prompt:
        raw["prompt"] = args.prompt
    name = WaterOrder.from_json(raw) if args.named else None
    req = name.request if name else Request.from_json(raw)
    return raw, req, name


def make(args, scene, model, req, detector, name):
    prior, subtypes, signature = earlier(args, req)
    small = args.small is not None
    variant = "small" if small else "pupil"
    encoder = Small(args.small, args.device, args.memory_gib) if small else None
    path = args.root / "paired" / ("square-" + variant) / "head.onnx"
    if args.reader in ("surface", "regions", "level"):
        path = (
            args.root / "surfaces" / (variant + ("-frames" if args.frames else "")) / "head.onnx"
        )
        head = (LayerEyes if args.reader == "level" else SurfaceEyes)(path, encoder)
    else:
        head = load(path, encoder=encoder)
    options = dict(
        model=model,
        head=head,
        detector=detector,
        mode=args.mode,
        folder=args.out / "rgb" if args.save_rgb else None,
        columns=args.root / "paired/columns-five/columns.onnx",
        adaptive=True,
        native=args.native,
    )
    kwargs = dict(previous=prior, label=args.prior, noun=name.kind if name else None)
    ingredients = pilot_args(scene, req)
    if args.reader in ("surface", "regions", "level"):
        reader = {"surface": LiveSurface, "regions": LiveRegions, "level": LiveLevel}[args.reader]
        pilot = reader(*ingredients, **options, **kwargs, subtypes=subtypes if name else None)
    elif args.reader == "registered":
        pilot = LiveRegistered(*ingredients, **options, prior=prior)
    else:
        pilot = LiveReobserved(*ingredients, **options, **kwargs, types=subtypes if name else None)
    pilot.keep_shutters = not args.tables_only
    provenance = dict(
        reader=args.reader,
        head=path.parent.name,
        graph=hashlib.sha256(path.read_bytes()).hexdigest(),
        previous=args.prior,
        chart_sha256=signature,
        external_encoder=None if not encoder else encoder.net.digest,
        small_device=None if not encoder else encoder.device,
        source="simulated body-fixed cameras",
    )
    if args.registration:
        from .vision.semantic_bank import enable

        graph = args.root / "registration" / args.registration / "columns.onnx"
        metadata = json.loads(graph.with_name("model.json").read_text())
        fingerprint = hashlib.sha256(graph.read_bytes()).hexdigest()
        if metadata["mode"] != args.registration or metadata["export"]["sha256"] != fingerprint:
            raise ValueError("inconsistent temporal column head")
        enable(pilot, graph, native=args.native)
        provenance.update(registration=args.registration, columns=fingerprint)
    return pilot, provenance


def parser():
    p = argparse.ArgumentParser(prog="bevflight locate", description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--map-root", type=Path, help="mesh directory for rendering and scoring")
    p.add_argument("--request", type=Path, help="launch and relative instruction JSON")
    p.add_argument("--named", action="store_true", help="distinguish river, lake and pool nouns")
    p.add_argument("--prompt", help="replace the relative instruction")
    p.add_argument(
        "--reader",
        choices=("surface", "registered", "reobserve", "regions", "level"),
        default="surface",
    )
    p.add_argument(
        "--registration",
        choices=("geometry", "current", "temporal"),
        help="matched variants for the additional image posterior in each observed 5 m column",
    )
    p.add_argument(
        "--prior",
        choices=("patrol", "context"),
        help="optional survey. Context also uses canton coverage",
    )
    p.add_argument(
        "--region", choices=("review", "transfer"), default="review", help="which prior catalogue"
    )
    p.add_argument(
        "--mode",
        choices=("dense", "pair", "hybrid"),
        help="pair requires detector support, hybrid permits visual fallback",
    )
    p.add_argument("--small", type=Path, help="verified Depth Anything V2 Small safetensors")
    calibration = p.add_mutually_exclusive_group()
    calibration.add_argument(
        "--frames",
        action="store_true",
        default=None,
        help="use full-frame BatchNorm statistics (default on the compact surface head)",
    )
    calibration.add_argument(
        "--crops",
        dest="frames",
        action="store_false",
        default=None,
        help="use training crop statistics (default with --small)",
    )
    p.add_argument("--weights", type=Path, help="verified YOLO-Worldv2 parameters")
    p.add_argument("--detector-interpreter", type=Path)
    p.add_argument("--detector", type=Path, default=Path("tools/rig_worker.py"))
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument(
        "--memory-gib",
        type=float,
        default=1.8,
        help="per PyTorch process MPS budget, not a system-wide limit",
    )
    p.add_argument("--native", action="store_true", help="use optional native column reducer")
    p.add_argument("--tables-only", action="store_true")
    p.add_argument(
        "--save-rgb",
        action="store_true",
        help="write exact paired sensor bytes and an offline pixel viewer",
    )
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--out", type=Path, default=Path("runs/locate"))
    return p


def parse(parser, argv):
    a = parser.parse_args(argv)
    a.mode = a.mode or ("hybrid" if a.weights else "dense")
    if (a.mode == "dense") == bool(a.weights):
        parser.error("provide --weights for pair or hybrid only")
    if a.reader == "registered" and (a.named or a.prior == "context"):
        parser.error("registered uses broad nouns and optionally --prior patrol")
    if a.reader == "reobserve" and (not a.prior or a.small):
        parser.error("reobserve uses --prior and the pupil")
    if a.reader in ("regions", "level") and not a.named:
        parser.error(f"{a.reader} requires --named for river, lake or pool")
    if a.registration and (
        a.reader not in ("surface", "regions", "level") or a.small or a.frames is False
    ):
        parser.error("registered column heads require the compact full-frame surface reader")
    if a.frames is not None and a.reader not in ("surface", "regions", "level"):
        parser.error("only the surface reader supports calibration overrides")
    if a.frames is None:
        a.frames = a.reader in ("surface", "regions", "level") and a.small is None
    return a


def main(argv=None):
    p = parser()
    args = parse(p, argv)
    raw, request, name = mission(args)
    root = args.map_root or args.root
    viewer = not args.tables_only
    scene = launch(root, "locate", request, viewer)
    model = Networks(args.root / "compact")
    manager = (
        Provider(
            args.detector,
            args.weights,
            python=args.detector_interpreter,
            device=args.device,
            memory_gib=args.memory_gib,
        )
        if args.weights
        else nullcontext(None)
    )
    with manager as detector:
        if detector and request.order.cue not in detector.classes:
            p.error("cue missing from the detector vocabulary")
        pilot, source = make(args, scene, model, request, detector, name)
        result = fly(scene, request, model, pilot, viewer=viewer)
    if result.chart_digest is not None:
        raise ValueError("recognition evidence entered the motion chart")
    write_tables(args.out, result)
    report = readout(result, request)
    report.update(
        camera_pairs_checked=pilot.checked, box_frames=len(detector.log) if detector else 0
    )
    proof = pilot.confirmation if pilot.triggers else []
    history = dict(
        mode=args.mode,
        quality_ranking=True,
        columns="adaptive",
        detector_device=args.device if detector else None,
        pixel_head=source["head"],
        external_prior=args.prior is not None,
        provenance=source,
        inputs=pilot.inputs,
        noun=name.kind if name else None,
        launch=raw,
        history=pilot.trace,
        proof=proof,
        engine=detector.details if detector else None,
        boxes=detector.log if detector else [],
        world_axes="east, north, up (tile-relative metres)",
        body_axes="forward, right, down (metres)",
    )
    command = name or request.order
    if name:
        report["noun"] = name.kind
        report["prompt"] = raw["prompt"]
        report["broad_water_followed"] = report.pop("followed")
    for file, body in (("localization", history), ("command", report)):
        (args.out / (file + ".json")).write_text(dumps(body) + "\n")
    if args.save_rgb:
        export(args.out, args.lang)
    hit = report["legs"][0]["landmark"] if report["legs"] else None
    if viewer:
        data = payload(result)
        data["display_title"] = [command.describe("en"), command.describe("zh")]
        data["rig"] = paired_replay(pilot, proof, hit, detector)
        write_player(args.out / "replay.html", panorama(root, request.tile, [data]), args.lang)
    print(
        command.describe(args.lang),
        result.status,
        "turns",
        len(report["legs"]),
        args.mode,
        args.prior or "live",
    )
    if hit:
        print("Body F/R/D", *(round(float(v), 2) for v in hit["body"]), "m", hit["source"])
    return (
        0
        if report.get("followed", report.get("broad_water_followed"))
        or result.status == "search_exhausted"
        else 2
    )
