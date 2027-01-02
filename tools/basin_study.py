"""Fixed paired experiments with survey context and a basin expert ensemble.

The first panel was inspected during development. The second uses a different
random draw and a minimum separation from every earlier launch. It shares the
same tiles and physical objects. Scores for the two panels are never pooled.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from hydrography import OUT, ROOT, digest, grids, locations, read
from score_zurich import score
from water_followup import FROZEN as PRIOR
from water_followup import design
from water_pairs import DESIGN, paths
from water_study import LOCK, MODELS, evaluate, inspect, trace
from water_transfer import NEW, review

from bevflight.active_survey import fly_active
from bevflight.basin import BasinInspector, RegionGuide
from bevflight.report import dumps, payload, write_player, write_tables
from bevflight.survey_cli import assess
from bevflight.vision.registration import Registration
from bevflight.vision.urban import Networks
from bevflight.water import WaterOrder
from bevflight.water_cli import charts, reader
from bevflight.zurich_cli import panorama

ARMS = ("neighbourhood", "ensemble")
FROZEN = OUT / "basin-protocol.json"
COLUMNS = (
    "distance_m",
    "time_s",
    "observations",
    "replans",
    "risk_updates",
    "peak_jerk_mps3",
    "seam_max_jump",
    "horizontal_peak_mps",
    "final_speed_mps",
    "yaw_travel_deg",
    "min_gap_m",
    "safe",
    "collision_free",
)


def specification():
    if read(PRIOR) != design():
        raise ValueError("previous arm changed")
    files = [
        PRIOR,
        NEW,
        Path(__file__).resolve(),
        ROOT / "src/bevflight/basin.py",
        ROOT / "tools/water_transfer.py",
        MODELS / "inspection/surface.onnx",
        MODELS / "inspection/training.json",
    ]
    return dict(
        parent=digest(LOCK),
        methods=list(ARMS),
        arms=dict(
            neighbourhood="Same single focused camera. Re-rank unmapped features by neighbourhood.",
            ensemble="Same guide, maximum water expert confidence on pool prompts only. Three networks give at most one vote per pose.",
        ),
        first="After inspection of the first 72 pairs. Diagnostic on reused areas.",
        second="Both methods preselected for a second draw of 72 pairs. New poses, same geography. Same thresholds as before.",
        repeat=review(),
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )


class Equipment:
    def __init__(self, mode):
        self.mode = mode
        self.flight = Networks(MODELS / "compact")
        self.focus = reader(MODELS, "focused")
        self.ensemble = BasinInspector(MODELS) if mode == "ensemble" else None
        self.mapping = Registration(MODELS / "registration/registration.onnx")

    def fly(self, raw, root, area):
        prompt = WaterOrder.from_json(raw)
        guide = RegionGuide(prompt.kind, *charts(MODELS, area), self.mapping)
        camera = (
            self.ensemble if prompt.kind == "pool" and self.ensemble is not None else self.focus
        )
        return fly_active(
            root, self.flight, prompt.request, camera, guide, name="water", viewer=True
        )


def record(raw, root, area, kit, archive, settings, a):
    order = WaterOrder.from_json(raw)
    q = order.request
    run = kit.fly(raw, root, area)
    result = assess(run, q)
    film = trace(run)
    archive.write_bytes(
        gzip.compress(dumps(film, compact=True).encode(), compresslevel=3, mtime=0)
    )
    measure = score(run, "fixed", q.route())
    if result["safe"] != bool(measure["safe"]) or result["collision_free"] != bool(
        measure["collision_free"]
    ):
        raise ValueError("safety report mismatch")
    result.update(
        original=raw,
        kind=order.kind,
        method=kit.mode,
        protocol=digest(LOCK),
        experiment=settings,
        archive=digest(archive),
        confirmation=[{k: v for k, v in f.items() if k != "photo"} for f in film["proof"]],
        metrics={k: measure[k] for k in COLUMNS},
    )
    if a.case:
        write_tables(a.out, run)
        data = payload(run)
        data.update(
            survey_prior=True, display_title=[order.describe(lang) for lang in ("en", "zh")]
        )
        write_player(a.out / "replay.html", panorama(root, q.tile, [data]), a.lang)
    return result


def execute(a, arm, repeat):
    tasks = read(NEW if repeat else DESIGN)
    name = ("new-" if repeat else "") + arm
    file = OUT / (name + ".json")
    storage = a.out if a.case else a.cache / name
    data = read(file)["pairs"] if a.check else {}
    settings = dict(new_launch=repeat, version=digest(FROZEN))
    kit = None if a.check else Equipment(arm)
    if not a.check:
        storage.mkdir(exist_ok=True, parents=True)
    maps = grids()
    areas = locations()
    output = {}
    for key, cmds in tasks.items():
        if a.case and a.case != key:
            continue
        row = {}
        for side, raw in cmds.items():
            if a.case and (side == "foil") != a.foil:
                continue
            clip = storage / (key + "-" + side + ".json.gz")
            item = clip.with_suffix("")
            if not a.check and (a.case or not a.resume or not clip.exists() or not item.exists()):
                area = areas[raw["tile"]][0]
                record_data = record(
                    raw, a.map_root or getattr(a, area), area, kit, clip, settings, a
                )
                item.write_text(dumps(record_data) + "\n")
            trial = data[key][side] if a.check else read(item)
            if trial["experiment"] != settings:
                raise ValueError("changed experiment")
            verdict = inspect(
                trial, raw, arm, side, maps, clip if not a.check or a.verify else None
            )
            if a.check and any(trial[k] != v for k, v in verdict.items()):
                raise ValueError("grade changed")
            trial.update(verdict)
            row[side] = trial
            if a.case:
                (a.out / "command.json").write_text(dumps(trial) + "\n")
                print(name, key, side, raw["prompt"], trial["status"], trial["outcome"])
        output[key] = row
        if not a.check and not a.case:
            print(
                name,
                key,
                *(v["outcome"] for v in row.values()),
                *(v["typed_gap_m"] for v in row.values()),
                flush=True,
            )
    if a.case:
        return
    result = dict(
        method=arm,
        protocol=digest(LOCK),
        experiment=settings,
        summary=evaluate(output),
        pairs=output,
    )
    if not a.check:
        file.write_text(dumps(result) + "\n")
    if read(file) != result:
        raise ValueError("trial summary changed")
    print(name, result["summary"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    paths(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/water-pairs")
    p.add_argument("--method", choices=ARMS, default="ensemble")
    p.add_argument("--repeat", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--freeze", action="store_true")
    g.add_argument("--case", choices=list(read(DESIGN)))
    p.add_argument("--map-root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    p.add_argument("--foil", action="store_true")
    a = p.parse_args()
    if not a.case and (a.out or a.map_root or a.foil):
        p.error("--out, --map-root and --foil require an individual request")
    if a.case and not a.out:
        a.out = ROOT / "runs/water-basin"
    if a.freeze:
        if FROZEN.exists() or any((OUT / (k + ".json")).exists() for k in ARMS):
            p.error("the study has been started")
        FROZEN.write_text(dumps(specification()) + "\n")
        print(digest(FROZEN))
        return
    if specification() != read(FROZEN):
        raise ValueError("different panel or method")
    execute(a, a.method, a.repeat)


if __name__ == "__main__":
    main()
