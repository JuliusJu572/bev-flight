"""Measure a warm Zürich sensor from camera rendering through BEV fusion.

Run one profile per process. Each uses the same poses on the five core
evaluation tiles. This benchmark excludes A* and control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from evaluate_urban import class_iou

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.urban import UrbanSensor
from bevflight.zurich import HELD, INDEX, pose
from bevflight.zurich_cli import load_profile, options


def footprint(a, net):
    """Count active heads separately from weights read but bypassed in this path."""
    folder = a.root / {"small": "adapted", "base": "base", "large": "large"}.get(
        a.profile, "compact"
    )
    suffix = ".onnx" if net.device == "onnx" else ".safetensors"
    train = json.loads((folder / "training.json").read_text())
    files = {key: (folder / (key + suffix)).stat().st_size for key in ("view", "columns")}
    params = {k: train[k]["parameters"] for k in files}
    if net.refine:
        refine = a.refine or a.root / "mesh"
        obj = json.loads((refine / "training.json").read_text())
        for k in ("scan", "refined"):
            files[k] = (refine / (k + suffix)).stat().st_size
            params[k] = obj[k]["parameters"]
    if net.temporal:
        raise ValueError("profile the release heads without the experimental residual")
    active = [k for k in files if k != "columns" or not net.refine]
    if hasattr(net, "meta"):
        files = {k: f["bytes"] for k, f in net.meta["files"].items()}
    elif net.device != "onnx" and net.refine:
        files.pop("columns", None)
    if a.fusion:
        # Count tensors in the adapter exactly once. The manifest describes
        # storage precision, while training.json describes fitted elements.
        source = a.fusion.parent
        rec = json.loads((source / "manifest.json").read_text())["files"][a.fusion.name]
        if hashlib.sha256(a.fusion.read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError("unmatched temporal readout")
        params["fusion"] = json.loads((source / "training.json").read_text())["parameters"]
        files["fusion"] = rec["bytes"]
        active.append("fusion")
    encoder = 0
    if a.profile in ("small", "base", "large"):
        path = a.encoder or Path("runs/base") / (a.profile + ".safetensors")
        encoder = path.stat().st_size
    return dict(
        active=active,
        trained_active=sum(params[k] for k in active),
        task_files_bytes=files,
        frozen_elements=train.get("frozen_buffer_elements", 0),
        encoder_file_bytes=encoder,
        loaded_files_bytes=encoder + sum(files.values()),
    )


def stats(values):
    data = np.asarray(values, dtype=float)
    return dict(
        median_ms=round(float(np.median(data)), 3),
        p95_ms=round(float(np.percentile(data, 95)), 3),
        max_ms=round(float(data.max()), 3),
    )


def run(a):
    if a.clips < 1 or a.seed < 0:
        raise ValueError("need positive samples and a non-negative seed")
    timings = []
    network = []
    sampled = []
    rows = []
    rng = np.random.default_rng(a.seed)
    h = hashlib.sha256()
    coverage = hashlib.sha256()
    predictions = hashlib.sha256()
    cm = np.zeros((6, 6), np.int64)
    absolute = 0.0
    init = perf_counter_ns()
    net = load_profile(a)
    load_s = round((perf_counter_ns() - init) * 1e-9, 3)
    if net.device == "onnx":
        import onnxruntime

        runtime = "onnxruntime " + onnxruntime.__version__
    else:
        import torch

        from bevflight.vision.runtime import used_mib

        runtime = "torch " + torch.__version__
    base = net.base if a.fusion else net
    predict = net.infer
    correct = net.correct
    post = []

    def adjusted(*args, **kwargs):
        start = perf_counter_ns()
        result = correct(*args, **kwargs)
        post.append((perf_counter_ns() - start) * 1e-6)
        return result

    net.correct = adjusted

    def measured(*args, **kwargs):
        start = perf_counter_ns()
        result = predict(*args, **kwargs)
        # All network outputs have already returned to CPU arrays.
        network.append((perf_counter_ns() - start) * 1e-6)
        return result

    net.infer = measured
    for tile in HELD:
        scene = load_mesh_tile(a.root, tile)
        # Pay setup and the initial OpenGL upload outside the sample.
        warm = UrbanSensor(scene, net, frames=5, seed=a.seed)
        for t, s in enumerate(pose(scene, rng, frames=5)):
            warm(s, float(t))
        network.clear()
        post.clear()
        for k in range(a.clips):
            sensor = UrbanSensor(scene, net, frames=5, seed=a.seed + 11 * k)
            for t, s in enumerate(pose(scene, rng, frames=5)):
                h.update(np.asarray((*s.position, s.yaw, s.pitch, s.roll), dtype="<f8").tobytes())
                start = perf_counter_ns()
                obs = sensor(s, float(t))
                duration = (perf_counter_ns() - start) * 1e-6
                if net.device != "onnx":
                    sampled.append(used_mib(net.device))
                timings.append(duration)
                rows.append(
                    dict(
                        tile=tile,
                        clip=k,
                        t=t,
                        range_cells=len(sensor.single.cells),
                        stage_ms=round(network[-1], 5),
                        posterior_ms=round(post[-1], 5),
                        model_ms=round(network[-1] + post[-1], 5),
                        history_bytes=int(sensor.history.nbytes),
                        sensor_ms=round(duration, 5),
                    )
                )
                # Outside the timing interval. Evaluate exactly the measured
                # forward pass and retain a digest rather than full tensors.
                result = sensor.latest
                ids = result.cells
                truth = INDEX[scene.semantic.ravel()[ids]]
                actual = scene.top.ravel()[ids]
                if not np.isfinite(result.probs).all() or not np.isfinite(result.mean).all():
                    raise ValueError("non-finite sensor result")
                cm += np.bincount(6 * truth + result.probs.argmax(-1), minlength=36).reshape(6, 6)
                absolute += float(np.abs(result.mean - actual).sum(dtype=float))
                coverage.update(np.asarray(ids, dtype="<i4").tobytes())
                coverage.update(np.asarray(sensor.single.returns, dtype="<f4").tobytes())
                for values in (result.probs, result.mean, result.ceiling):
                    predictions.update(values.tobytes())
                del result, obs
        print(tile, len(timings), stats(timings), flush=True)
    peak_kib = None
    if sys.platform in ("darwin", "linux"):
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_kib = value // 1024 if sys.platform == "darwin" else value
    return dict(
        profile=a.profile,
        device=net.device,
        runtime=runtime,
        pack=a.deploy.name if a.deploy else None,
        precision=getattr(base, "meta", {}).get(
            "precision", "fp16" if getattr(base, "half", False) else "fp32"
        ),
        coreml=bool(a.coreml),
        reuse_scan=bool(getattr(base, "reuse_scan", False)),
        fast_texture=bool(getattr(net, "fast_texture", False)),
        fusion=f"{a.fusion.parent.name}/{a.fusion.name}" if a.fusion else None,
        fusion_providers=net.head.get_providers() if a.fusion else [],
        threads=getattr(a, "ort_threads", 1) if net.device == "onnx" else None,
        execution_providers=base.models[0].get_providers() if net.device == "onnx" else [],
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        model=footprint(a, base),
        seed=a.seed,
        tiles=list(HELD),
        cameras=5 if net.surround else 2,
        poses_sha256=h.hexdigest(),
        returns_sha256=coverage.hexdigest(),
        outputs_sha256=predictions.hexdigest(),
        quality=dict(
            cell_updates=int(cm.sum()),
            confusion=cm.tolist(),
            miou=float(np.nanmean(class_iou(cm))),
            mae_m=absolute / int(cm.sum()),
        ),
        clips_per_tile=a.clips,
        warmup_per_tile=5,
        updates=len(rows),
        model_load_s=load_s,
        sensor=stats(timings),
        inference_and_projection=stats([r["stage_ms"] for r in rows]),
        post_correction=stats([r["posterior_ms"] for r in rows]),
        model_time=stats([r["model_ms"] for r in rows]),
        peak_history_bytes=max(r["history_bytes"] for r in rows),
        sampled_driver_mib=max(sampled, default=None),
        process_peak_rss_kib=peak_kib,
        samples=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--clips", type=int, default=3)
    p.add_argument("--seed", type=int, default=4952)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = run(a)
    out = a.out or Path("runs/profiles") / f"{a.profile}-{result['device']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(out, result["updates"], result["sensor"], result["sampled_driver_mib"])


if __name__ == "__main__":
    main()
