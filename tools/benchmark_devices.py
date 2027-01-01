"""Compare packaged two-stage inference backends inside identical closed loops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import onnxruntime
import torch

from bevflight.simulation import make_sensor, simulate
from bevflight.vision.runtime import setup, used_mib
from bevflight.world import load_scene, names


def measure(scene, mode, device):
    camera = make_sensor(scene, mode, device=device)
    timings = {"image": [], "bev": []}
    samples = []

    def timed(name, predict):
        def inference(*args):
            start = perf_counter()
            result = predict(*args)  # Both adapters return host arrays, including GPU readback.
            timings[name].append((perf_counter() - start) * 1000)
            if device != "cpu":
                samples.append(used_mib(device))
            return result

        return inference

    camera.temporal = timed("image", camera.temporal)
    camera.refine = timed("bev", camera.refine)
    start = perf_counter()
    flight = simulate(scene, mode, sensor=camera, keep_maps=False)
    duration = perf_counter() - start
    times = np.array(timings["image"]) + timings["bev"]
    return dict(
        backend=mode,
        device=device,
        status=flight.status,
        simulated_s=flight.metrics()["time_s"],
        replans=len(flight.revisions) - 1,
        updates=len(times),
        wall_s=round(duration, 4),
        inference_p50_ms=round(float(np.median(times)), 3),
        inference_p95_ms=round(float(np.percentile(times, 95)), 3),
        max_sample_mib=max(samples, default=None),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", choices=names(), default="canal")
    cli.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    cli.add_argument("--memory-gib", type=float, default=3)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--out", type=Path, default=Path("runs/devices.json"))
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("use at least one repeat")
    device = setup(args.device, memory_gib=args.memory_gib, threads=2)
    variants = [("two-stage", "cpu"), ("torch-bev", "cpu")]
    if device != "cpu":
        variants.append(("torch-bev", device))
    scene = load_scene(args.scene)
    results = []
    # Discard one whole flight per backend to warm compilation caches.
    for i in range(-1, args.repeats):
        shift = i % len(variants)
        for mode, place in variants[shift:] + variants[:shift]:
            result = measure(scene, mode, place)
            print(i, result, flush=True)
            if i >= 0:
                results.append(result)
    summary = []
    for mode, place in variants:
        rows = [r for r in results if (r["backend"], r["device"]) == (mode, place)]
        summary.append(
            dict(
                backend=mode,
                device=place,
                **{
                    k: median(row[k] for row in rows)
                    for k in ("wall_s", "inference_p50_ms", "inference_p95_ms")
                },
                max_sample_mib=max(
                    (r["max_sample_mib"] for r in rows if r["max_sample_mib"] is not None),
                    default=None,
                ),
            )
        )
    report = dict(
        scene=args.scene,
        torch=torch.__version__,
        onnxruntime=onnxruntime.__version__,
        torch_threads=2,
        onnx_threads=1,
        repeats=args.repeats,
        warmup_flights_per_backend=1,
        summary=summary,
        flights=results,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
