"""Run a coordinate-free visual search in the public Zürich simulation."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from bevflight.city import CitySensor, prompt_words, zurich
from bevflight.exploration import Search, sweep
from bevflight.report import write_replay, write_tables
from bevflight.simulation import simulate


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("examples/zurich"))
    cli.add_argument("--query", default="找到足球场")
    cli.add_argument("--lang", default="zh", choices=["zh", "en"])
    cli.add_argument("--detector", choices=["city", "world", "hybrid"], default="city")
    cli.add_argument("--weights", type=Path, help="Optional, user-provided YOLO-World weights")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--out", type=Path, default=Path("runs/zurich"))
    cli.add_argument(
        "--region",
        type=float,
        nargs=4,
        metavar=("X1", "X2", "Y1", "Y2"),
        default=[412.5, 912.5, 302.5, 402.5],
    )
    cli.add_argument("--z", type=float, default=90.0)
    cli.add_argument("--tables-only", action="store_true")
    a = cli.parse_args()
    cv2.setNumThreads(1)
    x1, x2, y1, y2 = a.region
    points = sweep(x1, x2, y1, y2, 100.0, a.z)
    search = Search(a.query, points)
    scene = zurich(a.data, start=(x1, y1, a.z), waypoint=points[0])
    if not all(scene.grid.contains(*scene.grid.index(*pt[:2])) for pt in points):
        raise ValueError("scan region outside tile")
    boxes = None
    if a.detector != "city":
        from world_boxes import world_boxes

        boxes = world_boxes(prompt_words(a.query), a.weights, a.device)
    sensor = CitySensor(scene, a.data / "city.onnx", a.query, boxes, a.detector == "hybrid")
    result = simulate(
        scene,
        mode="city" if a.detector == "city" else "city-" + a.detector,
        search=search,
        sensor=sensor,
        keep_maps=not a.tables_only,
    )
    write_tables(a.out, result)
    print(
        result.status,
        result.metrics()["time_s"],
        len(result.revisions),
        search.locked,
        search.goal,
        flush=True,
    )
    if not a.tables_only:
        write_replay(a.out / "replay.html", {"main": result}, a.lang)
    if result.status not in ("arrived", "search_exhausted"):
        print(result.detail)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
