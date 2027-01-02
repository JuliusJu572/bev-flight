"""Design a new paired challenge before flying, on non-training Zürich tiles.

A pair changes just one noun. All other prompt words, pose, random numbers,
speed, crop and motion constraints must match. The alternate type is missing
from a generous scan window. It is possible to see another water type.
Use reference maps here for eligibility and later to score, never in inference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import combinations
from math import ceil, dist
from pathlib import Path

import numpy as np
from hydrography import NAMES, OUT, PANELS, ROOT, grids, locations, read
from topology_study import PANELS as ORIGINAL
from topology_study import requests
from water_audit import AXIS, coordinate_frame, strip

from bevflight.command import Request
from bevflight.instructions import Instruction, Leg
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.water import TYPES, WaterOrder

SEED = 399129
DESIGN = OUT / "pairs.json"
SPEEDS = (8.0, 12.0, 20.0, 8.0, 12.0, 20.0)
COUNT = 24
EXCLUDE = ROOT / "examples/zurich/training-cover/tiles.json"


def position(q):
    x, y = map(int, q.tile.split("-"))
    return (1000 * x + q.start[0], 1000 * y + q.start[1])


def prompt(q, kind, lang):
    return WaterOrder(q, kind, q.prompt).describe(lang)


def history():
    return [position(Request.from_json(x)) for p in ORIGINAL for x in requests(p).values()]


@lru_cache(maxsize=60)
def roof(root, k):
    with np.load(root / k / "collision.npz", allow_pickle=False) as d:
        return d["upper_dm"].astype(float) / 10


def available(p):
    # Include lateral gimbal motion. The check is more conservative than
    # the old absence window. There is no synthetic target on a negative.
    a, b = coordinate_frame(p)
    return (a >= -200) & (a <= p.scan_m + 210) & (b <= 200)


def search(key, m, kind, foil, index, seed, occupied, a):
    target = m == NAMES.index(kind)
    y, x = np.nonzero(target)
    if len(x) < 20:
        return None
    absent = m == NAMES.index(foil)
    yy, xx = np.nonzero(absent)
    gx, gy = (int(v) * 1000 for v in key.split("-"))
    close = occupied[
        (abs(occupied[:, 0] - gx - 500) < 570) & (abs(occupied[:, 1] - gy - 500) < 570)
    ] - np.array([gx, gy])
    rng = np.random.default_rng(seed)
    for _ in range(280):
        idx = rng.integers(len(x))
        yaw = int(rng.integers(24)) * 15
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        scan = float(rng.choice([180, 205, 235, 255]))
        length = float(rng.uniform(75.0, scan + 20.0))
        lateral = float(rng.uniform(-17.0, 17.0))
        u = x[idx] * 5.0 - length * c - lateral * s
        v = y[idx] * 5.0 - length * s + lateral * c
        start = (5.0 * round(float(u) / 5.0) + 2.5, 5.0 * round(float(v) / 5.0) + 2.5)
        if min(start) < 75.0 or max(start) > 925.0:
            continue
        if len(close) and np.min(np.linalg.norm(close - np.asarray(start), axis=1)) < 55.0:
            continue
        dx, dy = AXIS[x] - start[0], AXIS[y] - start[1]
        f, d = dx * c + dy * s, np.abs(dy * c - dx * s)
        hit = (f >= 55.0) & (f <= scan + 40.0) & (d < 24.0)
        if hit.sum() < 20:
            continue
        dx, dy = AXIS[xx] - start[0], AXIS[yy] - start[1]
        f, d = dx * c + dy * s, np.abs(dy * c - dx * s)
        if np.any((f >= -200) & (f <= scan + 210) & (d <= 200)):
            continue
        sign = (-1, 1)[(index // 2 + index) % 2]
        turns = (sign, -sign, sign) if index % 4 == 3 else (sign, -sign)
        legs = tuple(Leg(dir, float(rng.integers(12, 19) * 10)) for dir in turns)
        command = Instruction(Land.WATER, legs)
        q = Request(
            key,
            (*start, 75.0),
            yaw,
            scan,
            command.describe("zh"),
            SPEEDS[index % 6],
            seed=seed,
            perturb=bool((index // 2) % 2),
        )
        try:
            route = q.route()
        except ValueError:
            continue
        surface = roof(getattr(a, a.source[key]), key)
        u, v, w, h = (r // 5 for r in route.crop)
        i, j = int(start[0] // 5), int(start[1] // 5)
        z = (
            max(np.quantile(surface[v:h, u:w], 0.986), surface[j - 1 : j + 2, i - 1 : i + 2].max())
            + 8.0
        )
        level = float(5 * ceil(z / 5))
        if level > 180:
            continue
        q = replace(q, start=(*start, level))
        lang = "zh" if (index // 6 + index) % 2 == 0 else "en"
        # Each input is fully specified. The program must infer the type
        # from the prompt, never from the row ID, seed or foil flag.
        return {
            label: dict(asdict(q), prompt=prompt(q, t, lang))
            for label, t in (("asked", kind), ("foil", foil))
        }
    return None


def design(a):
    maps = grids()
    training = set(read(EXCLUDE)["tiles"])
    tiles = sorted(set(maps) - training)
    a.source = {k: v[0] for k, v in locations().items()}
    if len(tiles) != 55:
        raise ValueError("expected the complete geographic test set")
    occupied = history()
    pairs = {}
    # Stay clear of the original 576 launch positions too. Draw randomly
    # within each use count and prefer a new area to a repeat.
    rng = np.random.default_rng(SEED)
    for i, kind in enumerate(TYPES):
        ids = [key for key in tiles if np.count_nonzero(maps[key] == NAMES.index(kind)) >= 20]
        freq = Counter()
        others = [t for t in TYPES if t != kind]
        for j in range(COUNT):
            foil = others[j % 2]
            candidates = [str(k) for k in rng.permutation(ids)]
            for k in sorted(candidates, key=lambda v: freq[v]):
                seed = SEED + 10000 * i + 100 * j + tiles.index(k)
                rec = search(k, maps[k], kind, foil, j, seed, np.asarray(occupied), a)
                if rec is None:
                    continue
                pairs[f"{kind}-{j + 1:02d}"] = rec
                freq[k] += 1
                occupied.append(position(WaterOrder.from_json(rec["asked"]).request))
                break
            else:
                raise ValueError(f"no eligible pair for {kind} {j} vs {foil}")
        print(kind, len(freq), "areas", dict(freq), flush=True)
    return pairs


def validate(entries):
    original = history()
    expected = {f"{k}-{j:02d}" for k in TYPES for j in range(1, COUNT + 1)}
    maps = grids()
    training = set(read(EXCLUDE)["tiles"])
    if set(entries) != expected:
        raise ValueError("wrong inventory of pairs")
    new = []
    counts = Counter()
    settings = Counter()
    seen = Counter()
    for label, entry in entries.items():
        qa = WaterOrder.from_json(entry["asked"])
        qb = WaterOrder.from_json(entry["foil"])
        q = qa.request
        m = maps[q.tile]
        if (
            not label.startswith(qa.kind + "-")
            or qa.kind == qb.kind
            or q != qb.request
            or q.route() != qb.request.route()
            or q.tile in training
            or np.count_nonzero(strip(q) & (m == NAMES.index(qa.kind))) < 20
            or (available(q) & (m == NAMES.index(qb.kind))).any()
        ):
            raise ValueError("unmatched water cues " + label)
        new.append(position(q))
        counts[qa.kind + " to " + qb.kind] += 1
        settings[f"{q.speed:g}"] += 1
        seen[q.tile] += 1
    nearest = min(
        min(dist(x, y) for x, y in combinations(new, 2)),
        min(dist(x, y) for x in original for y in new),
    )
    if (
        nearest < 55.0
        or len(counts) != 6
        or set(counts.values()) != {12}
        or sorted(settings.values()) != [24, 24, 24]
    ):
        raise ValueError("imbalanced pairs or duplicate origins")
    return dict(
        pairs=len(new),
        minimum_start_separation_m=round(nearest, 3),
        speeds=dict(settings),
        changes=dict(counts),
        tiles=dict(seen),
        varied_light=sum(p["asked"]["perturb"] for p in entries.values()),
        chinese=sum("看到" in p["asked"]["prompt"] for p in entries.values()),
    )


def paths(p):
    for name in PANELS:
        p.add_argument("--" + name, type=Path, default=ROOT / "runs" / name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    paths(p)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        pairs = design(a)
        validate(pairs)
        DESIGN.write_text(dumps(pairs) + "\n")
    print(validate(read(DESIGN)))


if __name__ == "__main__":
    main()
