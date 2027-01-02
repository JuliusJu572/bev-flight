"""Cache a neutral exploration leg for a paired, causal reflight study.

This script deals only with image generation. There is no object selection
or success threshold. Never reuse a recording beyond the first turn.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict

import numpy as np
from city_survey import settings
from fused_maps import KIT, ROOT, digest, read
from hydrography import locations
from survey_commands import FAMILIES, inventory

from bevflight.command import Request
from bevflight.model import FlightState
from bevflight.paired import acquire, fly, launch
from bevflight.report import dumps
from bevflight.vision.rig_pair import Packet
from bevflight.vision.urban import Networks

OUT = ROOT / "reports/paired"
PARTS = ("pilot", "review")


def plans(split):
    """Full 48-case pilot. Two balanced rotations across all other regions."""
    groups = inventory()
    if split == "pilot":
        return {"development_" + k: v for k, v in groups["development"].items()}
    if split != "review":
        raise ValueError("unknown split")
    others = [p for p in groups if p != "development"]
    chosen = {}
    for i in range(4):
        for j, group in enumerate(others):
            for m, family in enumerate(FAMILIES):
                if i >= 2 and j != (m + i - 2) % len(others):
                    continue
                k = family + "-" + format(1 + (j + 3 * m + 4 * (i % 2) + i // 2) % 8, "02d")
                chosen[group + "_" + k] = groups[group][k]
    if len(chosen) != 144:
        raise ValueError("unexpected launch count")
    return chosen


def root_for(a, spec):
    return getattr(a, locations()[spec["tile"]][0])


def order_path(storage, split):
    return storage / "paired" / split


def tag(packet):
    return hashlib.sha256(np.ascontiguousarray(packet.rgb)).hexdigest()


def unseal(packet_file):
    with np.load(packet_file, allow_pickle=False) as obs:
        return Packet(**{k: obs[k] for k in obs.files})


def unpack(p):
    return FlightState(tuple(p["position"]), tuple(p["velocity"]), p["yaw"], p["pitch"], p["roll"])


def freeze_case(a, net, split, key, spec, folder):
    req = Request.from_json(spec)
    scene = launch(root_for(a, spec), key, req)
    log = []
    raw = folder / "input" / key
    audit = folder / "reference" / key
    raw.mkdir(parents=True, exist_ok=True)
    audit.mkdir(parents=True, exist_ok=True)

    def capture(state, t):
        file = f"{len(log):04d}.npz"

        def save(z, kind):
            np.savez(audit / file, z=z, kind=kind)

        packet = acquire(scene, state, req.seed + round(t * 1000), req.perturb, audit=save)
        np.savez(raw / file, **vars(packet))
        log.append(
            dict(
                t=t,
                pose=asdict(state),
                shutter=file,
                rgb=tag(packet),
                input=digest(raw / file),
                audit=digest(audit / file),
            )
        )
        return packet

    run = fly(scene, req, net, source=capture)
    return dict(
        key=key,
        spec=spec,
        grid=asdict(scene.grid),
        split=split,
        recorded_status=run.status,
        frames=log,
    )


def verify(card, key, spec, folder, full):
    if card["spec"] != spec or card["key"] != key or not card["frames"]:
        raise ValueError("wrong flight cache")
    for i, row in enumerate(card["frames"]):
        if row["shutter"] != f"{i:04d}.npz" or row["t"] != i:
            raise ValueError("not a continuous 1 Hz scan")
        if full:
            path = folder / "input" / key / row["shutter"]
            if (
                digest(path) != row["input"]
                or digest(folder / "reference" / key / row["shutter"]) != row["audit"]
                or tag(unseal(path)) != row["rgb"]
            ):
                raise ValueError("changed camera observations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    settings(parser)
    parser.add_argument("--split", choices=PARTS, required=True)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    orders = plans(a.split)
    folder = order_path(a.storage, a.split)
    index = folder / "index"
    index.mkdir(exist_ok=True, parents=True)
    (folder / "requests.json").write_text(dumps(orders) + "\n")
    net = None
    total = 0
    for i, key in enumerate(a.only or orders, 1):
        spec = orders[key]
        file = index / (key + ".json")
        if a.check or (a.resume and file.exists()):
            record = read(file)
        else:
            if net is None:
                net = Networks(KIT / "compact")
            record = freeze_case(a, net, a.split, key, spec, folder)
            temp = file.with_suffix(".tmp")
            temp.write_text(dumps(record) + "\n")
            temp.replace(file)
        verify(record, key, spec, folder, a.verify)
        total += len(record["frames"])
        print(a.split, i, key, record["recorded_status"], len(record["frames"]), total, flush=True)


if __name__ == "__main__":
    main()
