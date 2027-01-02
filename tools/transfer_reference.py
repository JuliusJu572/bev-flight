"""Prepare evaluation-only water references and one elevation per survey.

No learned model, route generation or trajectory is loaded here. Passive
imagery, map inference and command recognition cannot read subtypes.npz.
The route designer may use the reference to construct feasible test cases.
"""

from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path

import numpy as np
from hydrography import NAMES, digest, read, summary, tag
from transfer_area import KEYS, MANIFEST, REPORT, ROOT, verify

from bevflight.model import Land
from bevflight.report import dumps

DATA = REPORT / "subtypes.npz"
RECORD = REPORT / "reference.json"
HEIGHT = REPORT / "heights.json"


def heights(maps):
    # One DTM scalar per tile, rounded upwards to 5 m. Never inspect the
    # roof/surface layer in order to choose this altitude.
    legs = {}
    for k in KEYS:
        with np.load(maps / k / "surface.npz", allow_pickle=False) as d:
            peak = int(d["ground_dm"].max())
        legs[k] = max(180, 5 * ceil((peak + 500) / 50))
    return dict(
        rule="Local vertical datum. Constant per tile. Round 50 m above maximum DTM elevation up to 5 m, with a floor of 180 m. No roof, DSM or planned destination as input.",
        altitude_m=legs,
    )


def grids():
    rec = read(RECORD)
    if (
        rec["source"] != digest(MANIFEST)
        or rec["names"] != list(NAMES)
        or rec["archive"] != digest(DATA)
        or list(rec["tiles"]) != list(KEYS)
    ):
        raise ValueError("changed transfer reference")
    with np.load(DATA, allow_pickle=False) as f:
        if f.files != list(KEYS):
            raise ValueError("unexpected subtype inventory")
        out = {k: f[k] for k in KEYS}
    for k, g in out.items():
        if summary(k, g) != rec["tiles"][k] or g.max() > 3:
            raise ValueError("unsupported water type " + k)
    return out


def prepare(a):
    from prepare_city import SOURCES

    verify(a.maps)
    REPORT.mkdir(exist_ok=True, parents=True)
    elevation = heights(a.maps)
    if a.check and elevation != read(HEIGHT):
        raise ValueError("survey height policy differs")
    if not a.check:
        HEIGHT.write_text(dumps(elevation) + "\n")
    saved = grids() if a.check else {}
    data, source, mixed, roofs = {}, {}, {}, {}
    for key in KEYS:
        with np.load(a.maps / key / "reference.npz", allow_pickle=False) as p:
            m = p["land"]
        with np.load(a.maps / key / "collision.npz", allow_pickle=False) as mesh:
            cover = mesh["roofs"]
        if not a.check or a.raw:
            g, mixed[key] = tag(a.raw, key, m)
            roofs[key] = int(np.count_nonzero(cover & (g > 0)))
            g[cover] = 0
            if a.check and not np.array_equal(saved[key], g):
                raise ValueError("different original vectors " + key)
        else:
            g = saved[key]
        if not np.array_equal(g > 0, (m == Land.WATER) & ~cover) or g.max() > 3:
            raise ValueError("inconsistent water coverage")
        data[key] = g
        source[key] = summary(key, g)
        print(key, elevation["altitude_m"][key], *source[key]["counts"].values(), flush=True)
    if not a.check:
        np.savez_compressed(DATA, **data)
        record = dict(
            credit="©swisstopo · ch.swisstopo.base.vt · level 14 · water class",
            source=digest(MANIFEST),
            archive=digest(DATA),
            scope="Geometry-only draws and post-flight checks. Same rule as reports/hydro. This is a weak map label, not a measurement of visible water.",
            names=NAMES,
            tiles=source,
            mixed=mixed,
            removed_by_mesh=roofs,
            vectors={k: v for k, v in sorted(SOURCES.items()) if k.endswith(".pbf")},
        )
        RECORD.write_text(dumps(record) + "\n")
    grids()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/transfer24")
    p.add_argument("--raw", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and a.raw is None:
        p.error("--raw is needed to build the reference")
    prepare(a)
