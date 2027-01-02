"""Publish and verify transfer traces against the actual reported SHA-256s.

Use --storage only when packaging the original runs. Zip verification requires
the released checkout and Python 3.10+, with no GIS or training environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from check_panel import ROOT, check, digest, read

NOTE = """BEV Flight v0.2.0   /   Zürich transfer traces   /   苏黎世新区记录
Maps and imagery ©swisstopo. Additional land cover GIS-ZH, Kanton Zürich.
See LICENSE, DATA.md and THIRD_PARTY.md in the corresponding source distribution.
https://github.com/JuliusJu572/bev-flight/tree/v0.2.0

Simulated flights only. Do not use for real aircraft.
仅用于仿真研究。请勿用于真实飞行。
From the matching checkout use Python 3.10+ to verify this ZIP without extraction.
在相同版本仓库根目录直接校验，无需解压。
python3 tools/panel_archive.py --zip bev-flight-transfer-traces.zip

transfer/tracks    10 Hz motion and replans in NPZ. Preflight refusals have no file.
paired/transfer    Time-ordered logs in gzip JSON, input hashes and detector proposals.
paired/water-transfer    Same recordings for the noun swap experiment.
transfer/survey    Prior autonomous survey imagery and height measurements.

The rendered RGB tensors for the full benchmark are omitted. The camera indices
store input fingerprints. Exact RGB for selected examples is in the separate
onboard archive. Reports, outcomes, measurement definitions and input hashes
are in reports/transfer24 of the source release.
完整试验仅保留曝光索引和摘要。逐像素样例在独立的 onboard 包中。
完整分母和任务判定见源码 reports/transfer24，预检拒飞没有飞行轨迹。
"""


def inventory():
    files = {}
    for mode in ("local", "survey"):
        rows = read("routes/" + mode)["cases"]
        for k, r in rows.items():
            files[f"transfer/tracks/{mode}/{k}.npz"] = r["trace_sha256"]
    onboard = "paired/transfer"
    methods = set()
    for table in ("comparison", "columns/comparison", "optics/comparison"):
        methods.update(read("onboard/" + table)["sources"])
    for mode in sorted(methods):
        rows = read("onboard/" + mode)["rows"]
        for k, r in rows.items():
            files[f"{onboard}/flights/{mode}/{k}.gz"] = r["track"]
    for prior in ("patrol", "context"):
        book = read("reobserve/transfer-" + prior)
        for k, pair in book["rows"].items():
            files[f"{onboard}/reobserve/{book['mode']}/{k}.gz"] = pair["flight"]["track"]
    typed = "paired/water-transfer"
    pairs = read("water/transfer-temporal")["pairs"]
    for k, pair in pairs.items():
        for side, row in pair.items():
            files[f"{typed}/flights/temporal/{k}-{side}.gz"] = row["track"]
    extra = set()
    for base, keys in ((onboard, ("new_" + x for x in read("requests"))), (typed, pairs)):
        extra.add(base + "/boxes-mps/engine.json")
        for k in keys:
            for focus in ("index", "boxes-mps"):
                extra.add(f"{base}/{focus}/{k}.json")
    for tiles in read("protocol")["rules"]["geography"].values():
        for tile in tiles:
            for name in ("first.npz", "log.json", "mosaic.jpg", "returns.npz"):
                extra.add(f"transfer/survey/{tile}/{name}")
    return files, sorted(extra)


def put(z, k, body):
    meta = ZipInfo(k, (2027, 1, 1, 0, 0, 0))
    meta.external_attr = 0o100644 << 16
    if k.endswith((".txt", ".json")):
        check(not any(x in body for x in (b"/Users/", b"/home/", b"/private/tmp/")), k)
    z.writestr(meta, body, compress_type=ZIP_DEFLATED if k.endswith(".json") else ZIP_STORED)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(storage, target):
    files, auxiliary = inventory()
    with ZipFile(target, "w") as z:
        for k, v in sorted(files.items()):
            p = storage / k
            if not p.is_file() and k.startswith("paired/transfer/flights/"):
                nearby = [
                    storage / k.replace("/flights/", "/" + part + "/")
                    for part in ("optics", "reobserve")
                ]
                p = next((x for x in nearby if x.is_file()), p)
            blob = p.read_bytes()
            check(sha(blob) == v, k)
            put(z, k, blob)
        hashes = {}
        for k in auxiliary:
            blob = (storage / k).read_bytes()
            hashes[k] = sha(blob)
            put(z, k, blob)
        put(z, "auxiliary.json", (json.dumps(hashes, indent=2) + "\n").encode())
        put(z, "START.txt", NOTE.encode())
        for k in ("LICENSE", "DATA.md", "THIRD_PARTY.md"):
            put(z, k, (ROOT / k).read_bytes())


def verify(target):
    files, auxiliary = inventory()
    with ZipFile(target) as z:
        index = json.loads(z.read("auxiliary.json"))
        check(set(index) == set(auxiliary), "wrong auxiliary file list")
        needed = (
            set(files)
            | set(auxiliary)
            | {"auxiliary.json", "START.txt", "LICENSE", "DATA.md", "THIRD_PARTY.md"}
        )
        check(
            set(z.namelist()) == needed and len(z.namelist()) == len(needed),
            "wrong trace inventory",
        )
        for k, v in (files | index).items():
            check(sha(z.read(k)) == v, k)
        for name in ("START.txt", "LICENSE", "DATA.md", "THIRD_PARTY.md"):
            check(z.read(name), name)
    print(len(files), "trace hashes verified", len(auxiliary), "auxiliary files", digest(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path)
    parser.add_argument("--zip", type=Path, required=True)
    a = parser.parse_args()
    if a.storage:
        write(a.storage, a.zip)
    verify(a.zip)
