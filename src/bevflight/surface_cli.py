"""Identify river, lake and pool landmarks on live front and nadir images.

The default uses the bundled small networks with no survey chart or
external detector. Add --weights for optional YOLO proposals. Supply
--prior explicitly to corroborate a pixel using an earlier mapping flight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

from .paired import launch
from .report import dumps, payload, write_player, write_tables
from .rig_cli import paired_replay
from .surface_flight import run
from .survey_cli import assess
from .vision.pair_provider import Provider
from .vision.shore import ShoreMap
from .vision.square_head import load
from .vision.typed_cues import TypeGuide
from .vision.urban import Networks
from .water import WaterOrder
from .zurich_cli import panorama


def example():
    # A launch and relative turns only. No centre, footprint or answer is stored.
    return dict(
        tile="2681-1245",
        start=[452.5, 807.5, 85.0],
        yaw_deg=270,
        scan_m=205.0,
        prompt="看到湖面后右转飞行150米，再左转飞行120米",
        speed=8.0,
        boxes=[],
        seed=409150,
        perturb=False,
    )


def select(root, names=True):
    folder = root / "paired"
    selection = json.loads((folder / "surface.json").read_text())
    outputs = []
    for key, allowed, file in (
        ("depth", ("square-native", "square-pupil"), "head.onnx"),
        ("names", ("names-natural", "names-balanced", "names-targeted"), "names.onnx"),
    ):
        if key == "names" and not names:
            outputs.append(None)
            continue
        design = selection[key]
        if design not in allowed:
            raise ValueError("unexpected model choice")
        asset = folder / design / file
        if selection["sha256"][key] != hashlib.sha256(asset.read_bytes()).hexdigest():
            raise ValueError("different model file: " + file)
        outputs.append(asset)
    return outputs


def main(argv=None):
    p = argparse.ArgumentParser(prog="bevflight rig-water", description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--map-root", type=Path, help="simulator scenery")
    p.add_argument("--request", type=Path, help="JSON launch, named cue and relative turns")
    p.add_argument("--prompt", help="replace just the instruction")
    p.add_argument(
        "--prior", type=Path, help="optional type posterior folder from a separate survey"
    )
    p.add_argument(
        "--word-only",
        action="store_true",
        help="require an exact external detector noun and disable the water subtype head",
    )
    p.add_argument(
        "--temporal",
        action="store_true",
        help="also read the learned five-frame water type posterior at the measured pixel",
    )
    p.add_argument("--detector-interpreter", type=Path)
    p.add_argument("--detector", type=Path, default=Path("tools/rig_worker.py"))
    p.add_argument("--weights", type=Path, help="user-supplied trusted detector checkpoint")
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--memory-gib", type=float, default=1.8)
    p.add_argument("--out", type=Path, default=Path("runs/rig-water"))
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--tables-only", action="store_true")
    a = p.parse_args(argv)
    if a.word_only and a.temporal:
        p.error("choose either exact-word or temporal semantics")
    if a.word_only and (not a.weights or a.prior):
        p.error("--word-only requires --weights and forbids --prior")
    raw = json.loads(a.request.read_text()) if a.request else example()
    if a.prompt:
        raw["prompt"] = a.prompt
    command = WaterOrder.from_json(raw)
    req = command.request
    depth, names = select(a.root, not a.word_only)
    prior = TypeGuide(ShoreMap(a.prior), command.kind) if a.prior else None
    provider = (
        Provider(
            a.detector,
            a.weights,
            python=a.detector_interpreter,
            device=a.device,
            memory_gib=a.memory_gib,
        )
        if a.weights
        else nullcontext(None)
    )
    root = a.map_root or a.root
    scene = launch(root, "rig-water", req, not a.tables_only)
    with provider as detector:
        sim = run(
            scene,
            req,
            Networks(a.root / "compact"),
            detector,
            head=load(depth),
            noun=command.kind,
            names=names,
            prior=prior,
            columns=(a.root / "paired/columns-five/columns.onnx") if a.temporal else None,
            viewer=not a.tables_only,
        )
    pilot = sim.search
    write_tables(a.out, sim)
    result = assess(sim, req)
    result.update(prompt=command.prompt, noun=command.kind)
    proof = pilot.confirmation if pilot.triggers else []
    # The shared historical readout called every checked pose a box frame.
    # A dense-only reader invokes no detector at all.
    if detector is None:
        result["camera_pairs_checked"] = int(result["box_frames"])
        result["box_frames"] = 0
    method = "word" if a.word_only else "assisted" if prior else "visual"
    if a.temporal:
        method = "aligned" if prior else "temporal"
    details = dict(
        method=method,
        noun=command.kind,
        mode=pilot.mode,
        depth=depth.parent.name,
        water_model=names.parent.name if names else None,
        external_prior=prior is not None,
        prior_sha256=prior.digest if prior else None,
        detector_device=a.device if detector else None,
        engine=detector.details if detector else None,
        boxes=detector.log if detector else [],
        proof=proof,
        history=pilot.trace,
        surface_order=["other", "river", "lake", "pool"],
        world_axes="east, north, up (tile-relative metres)",
        body_axes="forward, right, down (metres)",
    )
    (a.out / "localization.json").write_text(dumps(details) + "\n")
    (a.out / "command.json").write_text(dumps(result) + "\n")
    if not a.tables_only:
        data = payload(sim)
        data["display_title"] = [command.describe("en"), command.describe("zh")]
        if pilot.shutters:
            hit = result["legs"][0]["landmark"] if result["legs"] else None
            data["rig"] = paired_replay(pilot, proof, hit, detector)
        write_player(a.out / "replay.html", panorama(root, req.tile, [data]), a.lang)
    print(command.describe(a.lang), sim.status, method, pilot.mode, a.out)
    if result["legs"]:
        mark = result["legs"][0]["landmark"]
        print("Body F/R/D", *(round(float(v), 2) for v in mark["body"]), "m", mark["source"])
    # The public command has no reference subtype map. Success here means
    # the simulation ran safely. Only the independent evaluation can
    # attribute a true subtype and judge the requested noun.
    return 0 if result["safe"] and sim.status in ("arrived", "search_exhausted") else 2
