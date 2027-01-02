"""Run a new flight from live simulated front/down RGB, without a semantic chart."""

from __future__ import annotations

import argparse
import base64
import io
import json
from contextlib import nullcontext
from pathlib import Path

from .command import Request, readout
from .paired import fly, launch, pilot_args
from .report import dumps, payload, write_player, write_tables
from .vision.pair_provider import Provider
from .vision.paired_cues import MODES, PairedPilot
from .vision.square_head import load
from .vision.urban import Networks
from .zurich_cli import panorama


def thumbnail(t, packet):
    """Encode a copy only after the online controller has processed the exposure."""
    from PIL import Image

    stream = io.BytesIO()
    rgb = packet.rgb
    Image.fromarray(rgb.reshape(-1, rgb.shape[2], 3)).save(
        stream, format="JPEG", quality=92, subsampling=0
    )
    return dict(time=t, rgb=base64.b64encode(stream.getvalue()).decode())


class RecordedPilot(PairedPilot):
    """Attach compressed views solely to the replay, after the policy has run."""

    def paired(self, state, t, packet, common):
        super().paired(state, t, packet, common)
        self.shutters.append(thumbnail(t, packet))


def paired_replay(pilot, proof, detection, detector):
    """The player may show the accepted pixels retrospectively, never as live decisions."""
    by_time = {tick["time"]: tick["observations"] for tick in proof}
    for i, frame in enumerate(pilot.shutters):
        frame["hits"] = pilot.trace[i]["count"]
        frame["rays"] = by_time.get(frame["time"], [])
        frame["boxes"] = [[], []]
        if detector:
            for c, boxes in enumerate(detector.log[i]["boxes"]):
                if c in pilot.enabled:
                    frame["boxes"][c] = [
                        [detector.names[k], score, x0, y0, x1, y1]
                        for k, score, x0, y0, x1, y1 in boxes
                        if detector.classes[k] == pilot.order.cue
                    ]
    return dict(
        frames=pilot.shutters, mode=pilot.mode, detector=bool(detector), confirmed=detection
    )


def example():
    return dict(
        tile="2680-1248",
        start=[467.5, 267.5, 60.0],
        yaw_deg=165.0,
        scan_m=235.0,
        speed=8.0,
        seed=527213,
        prompt="看到建筑物后右转飞行140米，再左转飞行140米",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="bevflight rig")
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument(
        "--map-root", type=Path, help="Zürich mesh directory used by the simulator only"
    )
    p.add_argument("--request", type=Path, help="launch and relative instructions in JSON")
    p.add_argument("--prompt", help="override just the cue and relative turns")
    p.add_argument(
        "--mode",
        choices=MODES,
        help="pair needs a box, hybrid also permits dense votes, dense needs no external detector",
    )
    p.add_argument("--head", type=Path, help="optional ONNX depth and semantic residual")
    p.add_argument(
        "--columns",
        choices=("one", "five", "adaptive"),
        help="add a learned local semantic map. Adaptive also checks ground-ray consistency",
    )
    p.add_argument(
        "--detector-interpreter", type=Path, help="Python with your local detector installed"
    )
    p.add_argument(
        "--rank-depth", action="store_true", help="weight 3-D vote candidates by model uncertainty"
    )
    p.add_argument("--detector", type=Path, default=Path("tools/rig_worker.py"))
    p.add_argument("--weights", type=Path, help="user-supplied trusted detector checkpoint")
    p.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    p.add_argument("--memory-gib", type=float, default=1.8)
    p.add_argument("--out", type=Path, default=Path("runs/rig"))
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--tables-only", action="store_true")
    a = p.parse_args(argv)
    mode = a.mode or ("pair" if a.weights else "dense")
    if (mode == "dense") == bool(a.weights):
        p.error("supply --weights for a box mode, omit it for --mode dense")
    if a.columns and mode not in ("dense", "hybrid", "pair"):
        p.error("--columns needs both cameras, choose --mode pair, hybrid or dense")
    if a.columns and a.head is None:
        from .surface_cli import select

        a.head = select(a.root, names=False)[0]
    if a.rank_depth and not a.head:
        p.error("--rank-depth requires --head")
    raw = json.loads(a.request.read_text()) if a.request else example()
    if a.prompt:
        raw["prompt"] = a.prompt
    req = Request.from_json(raw)
    model = Networks(a.root / "compact")
    head = load(a.head)
    root = a.map_root or a.root
    scene = launch(root, "rig", req, not a.tables_only)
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
    with provider as detector:
        if detector and req.order.cue not in detector.classes:
            p.error("the detector has no matching word in this vocabulary")
        args = pilot_args(scene, req)
        kw = dict(model=model, detector=detector, mode=mode, head=head)
        if a.columns:
            from .vision.rig_fusion import ColumnPilot

            tag = "one" if a.columns == "one" else "five"
            pilot = ColumnPilot(
                *args,
                **kw,
                columns=a.root / "paired" / ("columns-" + tag) / "columns.onnx",
                frames=1 if tag == "one" else 5,
                adaptive=a.columns == "adaptive",
            )
            pilot.keep_shutters = not a.tables_only
        else:
            pilot = (PairedPilot if a.tables_only else RecordedPilot)(*args, **kw)
        if a.rank_depth and not a.columns:
            from .vision.precision import configure

            configure(pilot)
        pilot.shutters = []
        sim = fly(scene, req, model, pilot, viewer=not a.tables_only)
    write_tables(a.out, sim)
    result = readout(sim, req)
    proof = pilot.confirmation if pilot.triggers else []
    # The shared historical readout called every checked pose a box frame.
    # A dense-only reader invokes no detector at all.
    if detector is None:
        result["camera_pairs_checked"] = int(result["box_frames"])
        result["box_frames"] = 0
    row = dict(
        mode=mode,
        quality_ranking=bool(a.columns or a.rank_depth),
        columns=a.columns,
        detector_device=a.device if detector else None,
        pixel_head=a.head.parent.name if a.head else "compact",
        external_prior=False,
        history=pilot.trace,
        proof=proof,
        engine=detector.details if detector else None,
        boxes=detector.log if detector else [],
        world_axes="east, north, up (tile-relative metres)",
        body_axes="forward, right, down (metres)",
    )
    (a.out / "localization.json").write_text(dumps(row) + "\n")
    (a.out / "command.json").write_text(dumps(result) + "\n")
    if not a.tables_only:
        data = payload(sim)
        data["display_title"] = [req.order.describe("en"), req.order.describe("zh")]
        if pilot.shutters:
            hit = result["legs"][0]["landmark"] if result["legs"] else None
            data["rig"] = paired_replay(pilot, proof, hit, detector)
        write_player(a.out / "replay.html", panorama(root, req.tile, [data]), a.lang)
    print(req.order.describe(a.lang), sim.status, len(result["legs"]), "turns", mode, a.out)
    if result["legs"]:
        hit = result["legs"][0]["landmark"]
        print("Body F/R/D", *(round(float(v), 2) for v in hit["body"]), "m", hit["source"])
    return 0 if result["followed"] or sim.status == "search_exhausted" else 2
