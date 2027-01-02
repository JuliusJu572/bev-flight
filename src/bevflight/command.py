"""Turn on a recognised landmark and follow relative instructions in simulation."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from math import cos, isfinite, pi, sin
from pathlib import Path

import numpy as np

from .instructions import BOX_WORDS, offset, parse
from .model import XYZ, Land
from .report import dumps, payload, write_player, write_tables
from .zurich_cli import load_profile, options, panorama
from .zurich_flights import CANOPY, ROAD, SETBACK, WATER, Route, fly


@dataclass(frozen=True)
class Request:
    tile: str
    start: XYZ
    yaw_deg: float
    scan_m: float
    prompt: str
    speed: float = 8.0
    boxes: tuple = ()
    seed: int = 7
    perturb: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"\d{4}-\d{4}", self.tile):
            raise ValueError("use a Zürich tile identifier")
        if (
            len(self.start) != 3
            or not all(map(isfinite, (*self.start, self.yaw_deg, self.scan_m)))
            or not 75 <= self.scan_m <= 850
            or not 1 <= self.start[2] <= 180
            or self.speed not in (8.0, 12.0, 20.0)
            or type(self.seed) is not int
            or self.seed < 0
            or type(self.perturb) is not bool
        ):
            raise ValueError("use a valid launch, heading, scan limit and cruise speed")
        parse(self.prompt)

    @classmethod
    def from_json(cls, obj):
        if set(obj) - set(cls.__dataclass_fields__):
            raise ValueError("unknown command field, destination coordinates are not accepted")
        return cls(
            **{
                **obj,
                "start": tuple(obj["start"]),
                "boxes": tuple(tuple(b) for b in obj.get("boxes", ())),
            }
        )

    @property
    def order(self):
        return parse(self.prompt)

    def route(self):
        # Preflight only the bounded search area and possible relative legs.
        # The actual trigger time, target cell and exit position are unknown.
        heading = self.yaw_deg * pi / 180
        end = offset(self.start, heading, self.scan_m)
        z = self.start[2]
        limits = [self.start, end]
        frontier = limits.copy()
        for leg in self.order.legs:
            shoulder = 0.24 * leg.metres
            turn = heading + leg.turn * pi / 2
            frontier = [
                offset(offset(p, heading, s), turn, leg.metres)
                for p in frontier
                for s in (0.0, shoulder)
            ]
            limits += frontier
            heading = turn
        x, y, _ = np.asarray(limits).T
        if min(x.min(), y.min(), 1000.0 - x.max(), 1000.0 - y.max()) < 25.0:
            raise ValueError("nominal scan or leg falls outside the tile")
        # Crop to a generous operating region around all possible turns.
        x0, y0 = np.maximum(0, np.floor((np.array([min(x), min(y)]) - 230) / 5) * 5).astype(int)
        x1, y1 = np.minimum(1000, np.ceil((np.array([max(x), max(y)]) + 230) / 5) * 5).astype(int)
        rules = (SETBACK, CANOPY)
        if self.order.prefer is not None:
            corridor = ROAD if self.order.prefer == Land.ROAD else WATER
            rules = (corridor, *rules)
        return Route(
            self.tile,
            tuple(map(int, (x0, y0, x1, y1))),
            self.start,
            end,
            (z, z),
            rules,
            boxes=self.boxes,
            speed=self.speed,
            timeout=240.0,
        )

    def fly(
        self,
        root,
        net,
        *,
        name="command",
        detector=None,
        require_box=False,
        viewer=True,
        inspector=None,
        chart=None,
        consensus=False,
        cue_geometry=False,
        turn_preview=False,
        pan=False,
        pan_min_support=0.40,
        terminal_view=True,
    ):
        return fly(
            root,
            net,
            name,
            route=self.route(),
            seed=self.seed,
            perturb=self.perturb,
            instruction=self.order,
            box_detector=detector,
            require_box=require_box,
            viewer=viewer,
            inspector=inspector,
            chart=chart,
            consensus=consensus,
            cue_geometry=cue_geometry,
            turn_preview=turn_preview,
            pan=pan,
            pan_min_support=pan_min_support,
            terminal_view=terminal_view,
        )


def readout(run, request):
    """Audit the actual flown displacement, after the run. Never feed truth back."""
    pilot = run.search
    g = run.scene.grid
    first = pilot.triggers[0] if pilot.triggers else None
    gap = None
    if first:
        x, y = first["landmark"]["point"][:2]
        j, i = np.nonzero(run.scene.semantic == request.order.cue)
        if len(j):
            xs, ys = g.axes()
            gap = float(
                np.hypot(
                    np.maximum(0.0, abs(xs[i] - x) - g.cell / 2),
                    np.maximum(0.0, abs(ys[j] - y) - g.cell / 2),
                ).min()
            )
    legs = []
    for i, trigger in enumerate(pilot.triggers):
        next_event = i + 1 < len(pilot.triggers)
        finish = pilot.triggers[i + 1]["origin"] if next_event else run.ticks[-1].state.position
        x, y = np.subtract(finish, trigger["origin"])[:2]
        a = trigger["command_rad"]
        along = cos(a) * x + sin(a) * y
        across = abs(sin(a) * x - cos(a) * y)
        error = float(np.rad2deg(np.arctan2(across, along)))
        # Also verify that the actual velocity reached the requested direction.
        end = pilot.triggers[i + 1]["time"] if next_event else run.ticks[-1].time
        aligned = 0.0
        for tick in run.ticks:
            if trigger["time"] <= tick.time < end:
                vx, vy, _ = tick.state.velocity
                if np.hypot(vx, vy) > 2 and (vx * cos(a) + vy * sin(a)) >= np.hypot(vx, vy) * cos(
                    pi / 9
                ):
                    aligned += 0.1
        valid = bool(0.8 <= along / trigger["metres"] <= 1.2 and error <= 20.0 and aligned >= 1.0)
        legs.append(
            dict(
                **trigger,
                end=finish,
                along_m=float(along),
                cross_m=float(across),
                error_deg=error,
                aligned_s=round(aligned, 2),
                valid=valid,
            )
        )
    return dict(
        request=asdict(request),
        order=request.order.as_dict(),
        status=run.status,
        recognized=bool(first),
        reference_distance_m=gap,
        box_frames=pilot.checked,
        cells_reweighted=pilot.updated,
        inspection_frames=pilot.inspection.checked if pilot.inspection else 0,
        inspection_cells=pilot.inspection.supported if pilot.inspection else 0,
        legs=legs,
        followed=bool(
            run.status == "arrived"
            and gap is not None
            and gap <= 10
            and len(legs) == len(request.order.legs)
            and all(e["valid"] for e in legs)
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="bevflight command")
    options(parser)
    parser.set_defaults(profile="lite")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--prompt", help="override only the cue and relative turns")
    parser.add_argument("--map-root", type=Path)
    parser.add_argument(
        "--box-server", type=Path, help="optional JSONL detector service Python script"
    )
    parser.add_argument("--detector-interpreter", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--require-box", action="store_true")
    parser.add_argument(
        "--turn-preview",
        action="store_true",
        help="leave room during acquisition for an unexpected 90 degree turn",
    )
    parser.add_argument(
        "--pan-min-support",
        type=float,
        default=0.40,
        help="minimum RGB chart posterior for an actively inspected road or water cell",
    )
    parser.add_argument(
        "--pan",
        action="store_true",
        help="aim the inspection camera from the surface prior during the search",
    )
    parser.add_argument(
        "--chart", type=Path, help="optional precomputed aerial RGB posterior folder"
    )
    parser.add_argument(
        "--cue-geometry",
        action="store_true",
        help="spatial and measured-height checks for onboard landmark cues",
    )
    parser.add_argument(
        "--consensus",
        action="store_true",
        help="class-aware spatial support for the onboard cue detector",
    )
    parser.add_argument(
        "--inspect", type=Path, help="ONNX inspection head for an extra oblique RGB view"
    )
    parser.add_argument("--lang", choices=("en", "zh"), default="zh")
    parser.add_argument("--out", type=Path, default=Path("runs/command"))
    parser.add_argument("--tables-only", action="store_true")
    a = parser.parse_args(argv)
    obj = (
        json.loads(a.request.read_text())
        if a.request
        else dict(
            tile="2680-1248",
            start=[307.5, 557.5, 65.0],
            yaw_deg=0.0,
            scan_m=245.0,
            prompt="看到建筑后右转飞行150米，再左转飞行160米",
        )
    )
    if a.prompt:
        obj["prompt"] = a.prompt
    q = Request.from_json(obj)
    maps = a.map_root or a.root
    if not (maps / q.tile / "geometry.json").exists():
        parser.error("provide the expanded Zürich tiles via --map-root")
    model = load_profile(a)
    from .vision.inspection import Inspector

    inspector = Inspector(a.inspect) if a.inspect else None
    if a.box_server:
        from .vision.box_client import BoxClient

        if not a.weights:
            parser.error("supply trusted local detector weights")
        with BoxClient(
            a.box_server, a.weights, BOX_WORDS[q.order.cue], a.detector_interpreter
        ) as boxes:
            run = q.fly(
                maps,
                model,
                viewer=not a.tables_only,
                detector=boxes,
                require_box=a.require_box,
                inspector=inspector,
                chart=a.chart,
                consensus=a.consensus,
                cue_geometry=a.cue_geometry,
                turn_preview=a.turn_preview,
                pan=a.pan,
                pan_min_support=a.pan_min_support,
            )
    else:
        run = q.fly(
            maps,
            model,
            viewer=not a.tables_only,
            require_box=a.require_box,
            inspector=inspector,
            chart=a.chart,
            consensus=a.consensus,
            cue_geometry=a.cue_geometry,
            turn_preview=a.turn_preview,
            pan=a.pan,
            pan_min_support=a.pan_min_support,
        )
    write_tables(a.out, run)
    record = readout(run, q)
    (a.out / "command.json").write_text(dumps(record) + "\n")
    if not a.tables_only:
        data = payload(run)
        data["display_title"] = [q.order.describe("en"), q.order.describe("zh")]
        write_player(a.out / "replay.html", panorama(maps, q.tile, [data]), a.lang)
    print(q.order.describe(a.lang), run.status, len(record["legs"]), "turns", a.out)
    return 0 if record["followed"] or run.status == "search_exhausted" else 2
