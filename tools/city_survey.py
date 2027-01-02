"""Complete the simulated survey coverage for all 74 released Zürich tiles.

Reuse the 20 m/s guarded flights from the two navigation experiments. Run
one identical patrol over each remaining tile, regardless of whether it has
a useful object. The 13 additions are evaluation data, never training data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from guard_study import Guard, review
from hydrography import PANELS, locations
from sweep_flights import BASE, MODELS, ROOT, acquire, read, verify

from bevflight.report import dumps
from bevflight.vision.urban import Networks

DEST = ROOT / "reports/coverage"
EXTRA = DEST / "additional.json"
GUARD = Guard(20)


def settings(p):
    p.add_argument("--storage", type=Path, default=ROOT / "runs")
    for key in PANELS:
        p.add_argument("--" + key, type=Path, default=ROOT / "runs" / key)


def existing():
    originals = [
        BASE / "guarded/20" / (part + ".json") for part in ("train", "district", "expansion")
    ]
    later = [ROOT / "reports/extended" / (city + "-patrol.json") for city in ("east", "valley")]
    records = {}
    for d, files in (("sweeps", originals), ("extended", later)):
        for f in files:
            for k, value in read(f).items():
                if k in records:
                    raise ValueError("duplicate capture")
                records[k] = (d + "/guarded/20", value)
    if len(records) != 61 or not records.keys() <= locations().keys():
        raise ValueError("wrong source inventory")
    return records


def all_records():
    current = existing()
    extra = read(EXTRA)
    if set(extra) != locations().keys() - current.keys():
        raise ValueError("missing additional measurements")
    current.update({k: ("coverage", v) for k, v in extra.items()})
    return current


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    coverage = existing()
    missing = sorted(locations().keys() - coverage.keys())
    if len(missing) != 13:
        raise ValueError("unexpected coverage")
    files = a.storage / "coverage"
    records = read(EXTRA) if a.check else {}
    net = None
    for key in missing:
        region = locations()[key][0]
        if not a.check:
            if not (a.resume and (files / key / "log.json").is_file()):
                if net is None:
                    net = Networks(MODELS)
                acquire(getattr(a, region), key, files, net, guard=GUARD)
            records[key] = verify(files, key, guard=GUARD)
        r = records[key]
        print(
            key,
            region,
            r["row"]["status"],
            r["observed"],
            r["row"]["replans"],
            len(r["fallbacks"]),
            round(r["elapsed_s"], 1),
            flush=True,
        )
        coverage[key] = ("coverage", r)
    if set(coverage) != set(locations()) or len(coverage) != 74 or list(records) != missing:
        raise ValueError("unexpected city coverage")
    for key, (folder, row) in coverage.items():
        review(row, key, GUARD)
        if a.verify and verify(a.storage / folder, key, guard=GUARD) != row:
            raise ValueError("record mismatch " + key)
    if not a.check:
        DEST.mkdir(exist_ok=True)
        EXTRA.write_text(dumps(records) + "\n")
    print(
        len(coverage),
        sum(v["observed"] for _, v in coverage.values()),
        [k for k, (_, v) in coverage.items() if v["row"]["status"] != "arrived"],
    )


if __name__ == "__main__":
    main()
