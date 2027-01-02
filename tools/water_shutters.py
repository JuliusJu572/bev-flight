"""One common image scan per matched water noun pair.

Only the cue word differs. Both prompts normalize to exactly the same
generic-water request before motion. This cache never contains an answer
to a cue, only the common neutral prefix and separate post-flight checks.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from air_pairs import KIT, OUT, digest, order_path, read, root_for, settings, verify
from shore_pairs import SAMPLES
from transfer_paired import record_one, write
from transfer_prompts import PAIRS

from bevflight.report import dumps
from bevflight.vision.urban import Networks
from bevflight.water import WaterOrder

PANELS = dict(SAMPLES, transfer=PAIRS)


def order(raw):
    a, b = (WaterOrder.from_json(raw[side]) for side in ("asked", "foil"))
    if a.request != b.request or a.kind == b.kind:
        raise ValueError("the control must differ in the water noun only")
    return json.loads(dumps(asdict(a.request)))


def plan(panel):
    task = {k: order(v) for k, v in read(PANELS[panel]).items()}
    if len(task) != 72:
        raise ValueError("unpaired exposures")
    return task


def main():
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--maps", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.panel == "transfer":
        from transfer_lock import frozen

        frozen()
        if a.maps is None:
            p.error("supply --maps for this panel")
    items = plan(a.panel)
    split = "water-" + a.panel
    folder = order_path(a.storage, split)
    index = folder / "index"
    index.mkdir(exist_ok=True, parents=True)
    write(folder / "requests.json", items, a.check)
    net = None if a.check else Networks(KIT / "compact")
    n = 0
    results = {}
    for i, (key, spec) in enumerate(items.items(), 1):
        path = index / (key + ".json")
        root = a.maps if a.panel == "transfer" else root_for(a, spec)
        if a.check or (a.resume and path.exists()):
            x = read(path)
        else:
            x = record_one(root, net, key, spec, folder, path, split)
        verify(x, key, spec, folder, a.verify)
        if x["split"] != split:
            raise ValueError("unexpected exposure set")
        count = len(x["frames"])
        n += count
        results[key] = dict(status=x["recorded_status"], frames=count, index=digest(path))
        print(split, i, key, count, n, x["recorded_status"], flush=True)
    write(
        OUT / "water" / (a.panel + "-captures.json"),
        dict(tasks=digest(PANELS[a.panel]), exposures=n, records=results),
        a.check,
    )


if __name__ == "__main__":
    main()
