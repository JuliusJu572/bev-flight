"""New paired launches for a held-back positional check of water cues.

Use the same geometric sampling protocol and six balanced substitutions.
Prefer untested areas for each noun, then prefer lower use counts. No
selection is made using predictions or outcomes. Some physical features
and all the broader geographical panels reappear in the second sample.
"""

from __future__ import annotations

import argparse
from collections import Counter
from math import dist

import numpy as np
from hydrography import NAMES, OUT, grids, locations, read
from water_pairs import COUNT, DESIGN, EXCLUDE, history, paths, position, search, validate

from bevflight.report import dumps
from bevflight.water import TYPES, WaterOrder

SEED = 953038
NEW = OUT / "new-launches.json"


def starts(entries):
    return [position(WaterOrder.from_json(p["asked"]).request) for p in entries.values()]


def design(a):
    source = locations()
    a.source = {k: s[0] for k, s in source.items()}
    previous = read(DESIGN)
    occupied = history() + starts(previous)
    tiles = sorted(set(source) - set(read(EXCLUDE)["tiles"]))
    maps = grids()
    rng = np.random.default_rng(SEED)
    result = {}
    for i, kind in enumerate(TYPES):
        candidates = [k for k in tiles if (maps[k] == NAMES.index(kind)).sum() >= 20]
        old = {v["asked"]["tile"] for k, v in previous.items() if k.startswith(kind + "-")}
        count = Counter()
        other = [z for z in TYPES if z != kind]
        for j in range(COUNT):
            alternate = other[1 - j % 2]
            keys = [str(k) for k in rng.permutation(candidates)]
            choices = sorted(keys, key=lambda x: (count[x], x in old))
            # Use independent seeds for successive attempts. Draws that
            # violate input geometry, altitude or separation are discarded.
            for attempt in range(4):
                for key in choices:
                    seed = SEED + 100000 * i + 1000 * j + 100 * attempt + tiles.index(key)
                    case = search(key, maps[key], kind, alternate, j, seed, np.array(occupied), a)
                    if case:
                        break
                if case:
                    break
            if not case:
                raise ValueError("no eligible pair for " + kind)
            result[f"{kind}-{j + 1:02d}"] = case
            occupied.append(position(WaterOrder.from_json(case["asked"]).request))
            count[key] += 1
    return result


def review():
    new = read(NEW)
    result = validate(new)
    old = read(DESIGN)
    gap = min(dist(a, b) for a in starts(new) for b in starts(old))
    if gap < 55 or set(z["asked"]["seed"] for z in new.values()) & set(
        z["asked"]["seed"] for z in old.values()
    ):
        raise ValueError("launch repeated")
    result["nearest_first_panel_m"] = round(gap, 3)
    result["areas_not_in_first_panel"] = sorted(set(result["tiles"]) - set(validate(old)["tiles"]))
    result["by_kind"] = {}
    for kind in TYPES:

        def areas(rows, kind=kind):
            return {z["asked"]["tile"] for n, z in rows.items() if n.startswith(kind + "-")}

        seen = areas(new)
        result["by_kind"][kind] = dict(tiles=len(seen), new=sorted(seen - areas(old)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    paths(p)
    p.add_argument("--check", action="store_true")
    p.add_argument("--redraw", action="store_true")
    a = p.parse_args()
    if not a.check:
        if NEW.exists():
            p.error("the paired launch inventory already exists")
        NEW.write_text(dumps(design(a)) + "\n")
    elif a.redraw and design(a) != read(NEW):
        raise ValueError("sample not reproducible")
    print(review())
