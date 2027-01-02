"""A/B test the dense and compact Portable paths on identical sensor inputs.

Exact output checks, timings and Python-visible allocation peaks are obtained
in separate calls. No absolute timing numbers here include external rendering.
Use profile_sensor.py for rendering, RSS, runtime and full-sensor timings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from score_release import inputs

from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.deployment import Pack
from bevflight.vision.fusion import Fusion
from bevflight.vision.urban import History
from bevflight.vision.urban_features import anchors
from bevflight.zurich import HELD, capture, pose

SEED = 951055
RELEASE = ("fp32", "fp16", "fp8", "fp8fit")
MODES = ("dense", "reuse", "texture", "both")


def select(net, mode):
    net.base.reuse_scan = mode in ("reuse", "both")
    net.fast_texture = mode in ("texture", "both")


def result(net, h, samples):
    start = perf_counter_ns()
    arrays = []
    for t, (g, st, rgb, sparse, x, y, z) in enumerate(samples):
        packet, p, d = net.infer(g, st, rgb, sparse, x, y, z)
        estimate = net.correct(g, st, h.add(t, packet), h)
        arrays.append((p, d, *vars(packet).values(), *vars(estimate).values()))
    return (perf_counter_ns() - start) * 1e-6, arrays


def fingerprint(rows):
    h = hashlib.sha256()
    for row in rows:
        for arr in row:
            if arr is not None:
                h.update(arr.dtype.str.encode() + repr(arr.shape).encode())
                h.update(arr.tobytes())
    return h.hexdigest()


def clips(root):
    rng = np.random.default_rng(SEED)
    for j, key in enumerate(HELD):
        scene = load_mesh_tile(root, key)
        for k, alt in enumerate(((22, 35, 45), (65, 85, 105))):
            records = []
            for t, s in enumerate(pose(scene, rng, frames=5, heights=alt)):
                rgb, depth, _, x, y, z = capture(
                    scene, s, SEED + j * 10 + t + k * 5, surround=True
                )
                if k:
                    rgb = np.clip(
                        rgb * rng.uniform(0.75, 1.25, (5, 1, 1, 1)) + rng.normal(0, 6, rgb.shape),
                        0,
                        255,
                    ).astype(np.uint8)
                records.append((scene.grid, s, rgb, anchors(depth), x, y, z))
            yield key, k, records


def benchmark(a):
    reports = {}
    for key in RELEASE:
        folder, head, meta = inputs(a.root, key)
        pack = Pack(folder, "portable")
        net = Fusion(pack, head)
        rows = []
        for tile, k, data in clips(a.root):
            hashes = {}
            elapsed = {mode: [] for mode in MODES}
            peak = {}
            for mode in MODES:
                select(net, mode)
                _, outputs = result(net, History(), data)
                hashes[mode] = fingerprint(outputs)
                del outputs
            if len(set(hashes.values())) != 1:
                raise ValueError("prediction changed at " + tile)
            for rep in range(a.rounds):
                # Rotate which implementation goes first and reverse on the noisy clips.
                n = rep % len(MODES)
                order = MODES[n:] + MODES[:n]
                for mode in order if not k else order[::-1]:
                    select(net, mode)
                    dt, outputs = result(net, History(), data)
                    elapsed[mode].append(round(dt / len(data), 5))
                    if fingerprint(outputs) != hashes[mode]:
                        raise ValueError("nondeterministic output")
                    del outputs
            for mode in MODES:
                select(net, mode)
                tracemalloc.start()
                _, outputs = result(net, History(), data)
                peak[mode] = int(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
                del outputs
            rows.append(
                dict(
                    tile=tile,
                    perturbed=bool(k),
                    cells=[len(s[-1]) for s in data],
                    sha256=hashes,
                    milliseconds=elapsed,
                    peak_bytes=peak,
                )
            )
            print(key, tile, k, "identical", peak, flush=True)
        reports[key] = dict(inputs=meta, rows=rows)
    return dict(seed=SEED, rounds=a.rounds, precision=reports)


def audit(report):
    if report["seed"] != SEED or set(report["precision"]) != set(RELEASE) or report["rounds"] < 1:
        raise ValueError("incomplete study")
    summary = {}
    signature = None
    for key, record in report["precision"].items():
        rows = record["rows"]
        if [(r["tile"], r["perturbed"]) for r in rows] != [
            (t, v) for t in HELD for v in (False, True)
        ]:
            raise ValueError("different flight strips")
        for r in rows:
            if (
                set(r["sha256"]) != set(MODES)
                or len(set(r["sha256"].values())) != 1
                or set(r["milliseconds"]) != set(MODES)
                or set(r["peak_bytes"]) != set(MODES)
                or min(r["peak_bytes"].values()) <= 0
                or len(r["cells"]) != 5
                or not min(r["cells"]) > 0
                or any(
                    len(v) != report["rounds"] or min(v) <= 0 for v in r["milliseconds"].values()
                )
            ):
                raise ValueError("invalid paired result")
        cells = [q for r in rows for q in r["cells"]]
        if signature is not None and cells != signature:
            raise ValueError("unmatched sensor returns")
        signature = cells
        total = {mode: sum(np.median(r["milliseconds"][mode]) for r in rows) for mode in MODES}
        summary[key] = dict(
            frames=len(cells),
            visible_updates=sum(cells),
            identical=True,
            peak_bytes={mode: max(r["peak_bytes"][mode] for r in rows) for mode in MODES},
            mean_ms={mode: round(float(x) / len(rows), 5) for mode, x in total.items()},
            speedup=round(float(total["dense"] / total["both"]), 5),
            reuse_speedup=round(float(total["dense"] / total["reuse"]), 5),
            texture_speedup=round(float(total["dense"] / total["texture"]), 5),
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/zurich"))
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("reports/deploy/scan-reuse.json"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        data = json.loads(a.out.read_text())
        if audit(data) != data["summary"] or any(
            v["inputs"] != inputs(a.root, key)[2] for key, v in data["precision"].items()
        ):
            raise ValueError("mismatched summary or model files")
    else:
        data = benchmark(a)
        data["summary"] = audit(data)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["summary"])


if __name__ == "__main__":
    main()
