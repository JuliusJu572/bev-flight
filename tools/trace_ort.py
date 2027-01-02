"""Record which ONNX Runtime provider actually schedules the sensor kernels.

Uses real photographs, measured ranges and a complete sensor call. An op's
boundary tensor types do not disclose the provider's internal arithmetic.
In particular a Core ML graph node is opaque. No hardware inference from
filenames, elapsed time or a provider appearing in the available list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.deployment import SLOTS, Pack
from bevflight.vision.urban import UrbanSensor
from bevflight.zurich import HELD, pose


def summarize(events):
    nodes = [
        (q["args"], q.get("dur", 0))
        for q in events
        if q.get("cat") == "Node" and q.get("args", {}).get("provider")
    ]
    if not nodes:
        raise ValueError("empty kernel trace")
    counts = Counter()
    durations = Counter()
    summary = Counter()
    for rec, elapsed in nodes:
        provider = rec["provider"]
        counts[provider] += 1
        durations[provider] += elapsed
        dtypes = [",".join(sorted(t)) or "unknown" for t in rec.get("input_type_shape", ())]
        summary[provider, rec.get("op_name", "unknown"), tuple(dtypes)] += 1
    rows = [
        dict(provider=p, op=op, input_tensor_types=list(t), calls=count)
        for (p, op, t), count in sorted(summary.items())
    ]
    return dict(calls=dict(counts), kernel_trace_us=dict(durations), operators=rows)


def measure(path, scene, coreml, fusion=None, reuse_scan=False):
    with tempfile.TemporaryDirectory() as folder:
        spec = json.loads((path / "manifest.json").read_text())
        pack = Pack(
            path, spec["profile"], coreml=coreml, trace_dir=Path(folder), reuse_scan=reuse_scan
        )
        sessions = {k: pack.models[v] for k, v in SLOTS.items() if v in pack.models}
        network = pack
        if fusion is not None:
            from bevflight.vision.fusion import Fusion

            head = fusion / (spec["precision"] + ".onnx")
            network = Fusion(pack, head, coreml=coreml, trace_dir=Path(folder))
            sessions["fusion"] = network.head
        sensor = UrbanSensor(scene, network, frames=5, seed=71)
        marks = []
        for t, state in enumerate(pose(scene, np.random.default_rng(71), frames=3)):
            frame = sensor(state, t)
            if not frame.visible.any() or not np.isfinite(frame.top[frame.visible]).all():
                raise ValueError("sensor trace missing")
            marks.append(int(frame.visible.sum()))
        stages = {}
        for name, session in sessions.items():
            raw = Path(session.end_profiling())
            stages[name] = summarize(json.loads(raw.read_text()))
        total = sum((Counter(k["calls"]) for k in stages.values()), Counter())
        return dict(
            requested="CoreML" if coreml else "CPU",
            reuse_scan=bool(reuse_scan),
            manifest_sha256=hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest(),
            fusion_sha256=hashlib.sha256(head.read_bytes()).hexdigest() if fusion else None,
            visible=marks,
            calls=dict(total),
            coreml_kernels=total["CoreMLExecutionProvider"],
            stages=stages,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("examples/zurich"))
    cli.add_argument("--coreml", action="store_true")
    cli.add_argument("--only", nargs="+")
    cli.add_argument(
        "--fusion", type=Path, help="directory of fusion heads named after pack precision"
    )
    cli.add_argument("--reuse-scan", action="store_true", help="Portable packs only")
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    data = dict(
        runtime=ort.__version__,
        available=ort.get_available_providers(),
        tile=HELD[0],
        seed=71,
        packs={},
    )
    scene = load_mesh_tile(a.root, HELD[0])
    for path in sorted((a.root / "deploy").glob("*")):
        if not path.is_dir() or (a.only and path.name not in a.only):
            continue
        result = measure(path, scene, a.coreml, a.fusion, a.reuse_scan)
        print(path.name, result["calls"], flush=True)
        data["packs"][path.name] = result
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if a.only and set(a.only) != set(data["packs"]):
        raise ValueError("missing requested pack")
    if not data["packs"]:
        raise ValueError("no packs found")


if __name__ == "__main__":
    main()
