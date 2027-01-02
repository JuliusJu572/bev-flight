"""Audit the published traces against the scorecards, without rerunning flight.

The map and camera checks operate on decompressed, independent data. This
also covers failed runs, end-of-search stops and all three confirmation views.
Use --prefixes to check a subset before the complete website has been built.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from library_storage import files as library_files
from library_storage import location
from PIL import Image

from bevflight.replay_codec import restore_layers

ROOT = Path(__file__).resolve().parents[1]
SOURCES = dict(
    d="districts/view",
    c="commands/view",
    t="commands/transfer-view",
    f="commands/field-survey",
    n="active/north",
    s="active/south",
    w="active/west",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def photo(data, *, preview=False):
    with Image.open(io.BytesIO(data)) as img:
        if img.format not in (("AVIF", "WEBP") if preview else ("WEBP",)) or min(img.size) < 96:
            raise ValueError("missing camera or unexpected web encoding")
        img.load()
        return img.size


def unpack(blob):
    raw = json.loads(gzip.decompress(blob))
    if len(raw["runs"]) != 1:
        raise ValueError("one mission per trace")
    r = restore_layers(raw["runs"][0])
    tiles = [[x["key"], x["dx"], x["dy"]] for x in raw["atlas"]]
    return r, tiles


def audit_views(trace, count, decode):
    if len(trace["feeds"]) != count or len(trace["maps"]) != count or count <= 0:
        raise ValueError("camera and BEV must cover every observation")
    sizes = np.array([m["sizes"] for m in trace["maps"]], dtype=np.int64)
    extent = int(np.sum(sizes @ [4, 4, 10, 6, 12]))
    compressed = base64.b64decode(trace["map_columns"], validate=True)
    if len(zlib.decompress(compressed)) != extent:
        raise ValueError("map columns do not match observation widths")
    times = np.array([frame["time"] for frame in trace["maps"]])
    if not np.all(np.diff(times) > 0) or times[0] != 0 or times[-1] > trace["ticks"][-1][0]:
        raise ValueError("observation times outside of trajectory")
    selected = trace["feeds"] if decode else [trace["feeds"][0], trace["feeds"][-1]]
    for frame in selected:
        w, h = photo(base64.b64decode(frame, validate=True), preview=True)
        if (w, h) != (3 * 96, 2 * 64):
            raise ValueError(f"unexpected front and nadir strip {w}x{h}")


def mission(site, name, item, score, accepted, decode):
    blob = location(site, name).read_bytes()
    if len(blob) != item["bytes"] or hashlib.sha256(blob).hexdigest() != item["digest"]:
        raise ValueError("index digest mismatch")
    trace, tiles = unpack(blob)
    met = trace["metrics"]
    flight = score.get("flight", score)
    ticks = np.array(trace["ticks"], dtype=np.float64)
    steps = np.array(item["steps"])
    sample = steps[:, 0]
    labels = [ev["reason"] for ev in trace["events"] if ev["time"] < ticks[-1, 0]]
    summary = {
        "tile": flight["tile"],
        "status": flight["status"],
        "time": flight["time_s"],
        "plans": flight["replans"],
        "passed": accepted,
        "observations": flight["observations"],
        "end": score["end"],
        "distance": round(flight["distance_m"], 2),
        "gap": flight["min_gap_m"],
        "seam": flight["seam_max_jump"],
        "yaw": flight["yaw_travel_deg"],
        "rms": flight["comfort_rms"],
        "joins": flight["retained_joins"],
        "tiles": tiles,
        "case": trace["scene"],
    }
    wrong = [k for k, v in summary.items() if item[k] != v]
    if wrong:
        raise ValueError(f"index disagrees with scorecard on {wrong}")
    if (
        len(ticks) != len(trace["dynamics"])
        or not np.allclose(ticks[:, 0], np.arange(len(ticks)) / 10, rtol=0, atol=1e-6)
        or abs(ticks[-1, 0] - flight["time_s"]) > 1e-4
        or not np.allclose(ticks[0, 1:4], item["start"], rtol=0, atol=0.01)
        or not np.allclose(ticks[-1, 1:4], score["end"], rtol=0, atol=0.01)
        or labels != [e[1] for e in item["revisions"]]
        or not np.array_equal(steps, np.rint(ticks[sample, :6] * [10, 10, 10, 10, 1000, 10]))
        or sample[0] != 0
        or sample[-1] != len(ticks) - 1
        or not np.all((np.diff(sample) > 0) & (np.diff(sample) <= 5))
        or met["status"] != flight["status"]
        or met["observations"] != flight["observations"]
        or abs(met["distance_m"] - flight["distance_m"]) > 0.001
    ):
        raise ValueError("trace, mission or preview times disagree")
    audit_views(trace, flight["observations"], decode)
    proof = item.get("proof", [])
    if "flight" in score and (len(proof) != (3 if score["legs"] else 0)):
        raise ValueError("one three-view confirmation required per command trigger")
    for j, frame in enumerate(proof):
        if frame["asset"] != f"confirm/{name}-{j}.webp":
            raise ValueError("confirmation image mixup")
        photo((site / frame["asset"]).read_bytes())
        if not any(abs(x["time"] - frame["time"]) < 0.001 for x in trace["search"]):
            raise ValueError("unmatched confirmation timestamp")
    if len({r["time"] for r in proof}) != len(proof):
        raise ValueError("duplicate confirmation times")
    for key, *_ in tiles:
        folder = site / "atlas" / key
        if not ((folder / "geometry.gz").is_file() and any(folder.glob("ortho.*"))):
            raise ValueError("missing terrain for " + key)
    return Counter(
        flights=1,
        passed=int(accepted),
        observations=len(trace["maps"]),
        ticks=len(ticks),
        triggers=int(bool(proof)),
        confirmations=len(proof),
        bytes=len(blob),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", type=Path, default=ROOT / "docs")
    p.add_argument("--prefixes", default="".join(SOURCES))
    p.add_argument(
        "--all-images", action="store_true", help="also decode all intermediate camera strips"
    )
    a = p.parse_args()
    index = (a.site / "district-data.js").read_text(encoding="utf8")
    data = json.loads(index.removeprefix("window.DISTRICTS=").strip().removesuffix(";"))
    seen = set()
    totals = Counter()
    for prefix in a.prefixes:
        panel = read(ROOT / "reports" / (SOURCES[prefix] + ".json"))
        summary = panel["summary"]
        if summary != data["summary"][prefix]:
            raise ValueError("summary mismatch " + prefix)
        failed = set(summary.get("failed", []))
        for group in summary["groups"].values():
            failed.update(group.get("failed", []))
        group_totals = Counter()
        for key, score in panel["cases"].items():
            name = prefix + "-" + key
            if name in seen:
                raise ValueError("duplicate ID " + name)
            seen.add(name)
            try:
                group_totals.update(
                    mission(
                        a.site, name, data["items"][name], score, key not in failed, a.all_images
                    )
                )
            except Exception as exc:
                raise ValueError(name + " " + str(exc)) from exc
        totals.update(group_totals)
        print(prefix, dict(group_totals), flush=True)
    if set(a.prefixes) == set(SOURCES):
        files = library_files(a.site)
        if seen != files or seen != set(data["items"]):
            raise ValueError("unindexed missions or stale replays")
    print("verified", dict(totals))


if __name__ == "__main__":
    main()
