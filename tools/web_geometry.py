"""Lossless transport codec for the browser atlas, never for model input.

A vertex consists of three 16-bit positions plus six bytes of attributes.
Share positions and attributes independently. A reference of zero emits the
next dictionary entry, positive numbers are backwards distances in the table
of previously introduced entries. This preserves triangle and patch order.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from build_atlas import install
from outer_panel import OUTER

from bevflight.zurich_splits import FIELD


def stream(x, delta=False):
    n = len(x)
    keys = np.ascontiguousarray(x).view("V6")
    _, offsets, reverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(offsets)
    sequential = np.empty(len(order), np.uint32)
    sequential[order] = np.arange(len(order), dtype=np.uint32)
    labels = sequential[reverse.reshape(-1)]
    gaps = np.maximum.accumulate(labels + 1) - labels
    gaps[offsets] = 0
    if gaps.max(initial=0) >= 2**24:
        raise ValueError("dictionary exceeds 24-bit address range")
    table = np.ascontiguousarray(x[offsets[order]])
    if delta:
        table = np.diff(table.view("<u2"), axis=0, prepend=np.zeros((1, 3), "<u2")).view("u1")
    gap_bytes = gaps.astype("<u4").view("u1").reshape(n, 4)[:, :3]
    return len(table), table.T.tobytes() + gap_bytes.T.tobytes()


def encode(raw):
    if not raw or len(raw) % 36:
        raise ValueError("invalid triangle count")
    vertices = np.frombuffer(raw, "u1").reshape(-1, 12)
    np0, pos = stream(vertices[:, :6], True)
    np1, attributes = stream(vertices[:, 6:])
    return struct.pack("<4sIII", b"BFV2", len(vertices), np0, np1) + pos + attributes


def decode(blob):
    magic, n, n0, n1 = struct.unpack("<4sIII", blob[:16])
    if magic != b"BFV2" or n % 3 or len(blob) != 16 + (n + n0 + n1) * 6:
        raise ValueError("invalid atlas payload")
    out = np.empty((n, 12), np.uint8)
    offset = 16
    for k, count in enumerate((n0, n1)):
        table = np.frombuffer(blob, "u1", 6 * count, offset).reshape(6, count).T.copy()
        if k == 0:
            table = np.cumsum(table.view("<u2"), axis=0, dtype="<u2").view("u1")
        offset += 6 * count
        a = np.frombuffer(blob, "u1", 3 * n, offset).reshape(3, n).astype(np.int32)
        offset += 3 * n
        gap = a[0] + 256 * a[1] + 65536 * a[2]
        start = np.cumsum(gap == 0)
        index = start - np.maximum(gap, 1)
        if start[-1] != count or (index < 0).any():
            raise ValueError("bad vertex index")
        out[:, 6 * k : 6 * k + 6] = table[index]
    return out.tobytes()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def transform(root, tile):
    folder = root / tile
    path = folder / "geometry.gz"
    info = folder / "geometry.json"
    meta = json.loads(info.read_text())
    compressed = path.read_bytes()
    if sha(compressed) != meta["sha256"]:
        raise ValueError("input damaged for " + tile)
    original = gzip.decompress(compressed)
    if meta.get("web_codec") == "BFV2":
        original = decode(original)
        if sha(original) != meta["vertices_sha256"]:
            raise ValueError("decoded coordinates changed")
    else:
        block = encode(original)
        if decode(block) != original:
            raise ValueError("failed lossless check for " + tile)
        encoded = gzip.compress(block, compresslevel=7, mtime=0)
        meta.update(
            source_sha256=meta["sha256"],
            source_bytes=len(compressed),
            vertices_sha256=sha(original),
            web_codec="BFV2",
            geometry_bytes=len(encoded),
            sha256=sha(encoded),
        )
        path.write_bytes(encoded)
        info.write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n")
    if len(original) != 36 * meta["triangles"]:
        raise ValueError("wrong triangle count")
    return dict(
        source=meta["source_bytes"],
        web=meta["geometry_bytes"],
        triangles=meta["triangles"],
        vertices_sha256=meta["vertices_sha256"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("docs/atlas"))
    cli.add_argument(
        "--field-root",
        type=Path,
        help="add the eight test tiles after building the standard atlas",
    )
    cli.add_argument("--outer-root", type=Path, help="add the outer eight evaluation tiles")
    cli.add_argument("--report", type=Path, default=Path("reports/atlas-codec.json"))
    a = cli.parse_args()
    index = a.root / "index.json"
    catalog = json.loads(index.read_text())
    for source, keys in ((a.field_root, FIELD), (a.outer_root, OUTER)):
        if source:
            for tile in keys:
                install(source, a.root, tile)
                if tile not in catalog["tiles"]:
                    catalog["tiles"].append(tile)
    result = {}
    for i, tile in enumerate(catalog["tiles"], 1):
        row = transform(a.root, tile)
        result[tile] = row
        print(i, tile, row["source"], row["web"], flush=True)
    index.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    report = dict(
        tiles=result,
        **{k: sum(r[k] for r in result.values()) for k in ("source", "web", "triangles")},
    )
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(len(result), report["triangles"], report["source"], report["web"])


if __name__ == "__main__":
    main()
