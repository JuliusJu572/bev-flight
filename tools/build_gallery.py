"""Recreate the bilingual interactive replays and paired task scores."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from bevflight.mission import Mission
from bevflight.navigation import Policy
from bevflight.report import dumps, task_metrics, write_replay
from bevflight.simulation import simulate
from bevflight.world import load_scene

RECIPES = [
    ("river", "river", "visible", "mission"),
    ("comfort", "canal", "visible", "comfort"),
    ("canal", "canal", "two-stage", "mission"),
    ("crossing", "crossing", "two-stage", "handoff"),
    ("campus", "campus", "visible", "mission"),
    ("grove", "grove", "two-stage", "sensor"),
    ("estuary", "estuary", "visible", "mission"),
    ("skyline", "skyline", "onnx", "sensor"),
]


def gallery(out, report):
    cases = {}
    for name, scene_name, mode, kind in RECIPES:
        scene = load_scene(scene_name)
        policy = Policy()
        flight = simulate(scene, mode, policy=policy)
        if kind == "mission":
            alt = simulate(replace(scene, mission=Mission()), mode)
            runs = {"rules": flight, "plain": alt}
        elif kind == "handoff":
            runs = {
                "smooth": flight,
                "raw": simulate(scene, mode, policy=replace(policy, smooth_handoff=False)),
            }
        elif kind == "comfort":
            old = replace(policy, steady_speed=False, weights=replace(policy.weights, comfort=0))
            runs = {"steady": flight, "fast": simulate(scene, mode, policy=old)}
        else:
            runs = {mode: flight, "visible": simulate(scene, "visible")}
        print(name, [(key, r.status) for key, r in runs.items()], flush=True)
        write_replay(out / (name + ".html"), runs, "zh")
        cases[name] = {
            key: dict(metrics=r.metrics(), scored_rules=task_metrics(replace(r, scene=scene)))
            for key, r in runs.items()
        }
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(dumps(cases) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/gallery"))
    parser.add_argument("--report", type=Path, default=Path("runs/gallery.json"))
    args = parser.parse_args()
    gallery(args.out, args.report)
