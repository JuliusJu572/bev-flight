"""Development-only inspection of a command guard, before rolling the controller.

No mission is counted as completed by this script. Use pair_flights.py
for the independent reflight and motion checks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from air_io import Source
from air_pairs import KIT, Request, order_path, plans, unpack

from bevflight.model import Grid
from bevflight.report import dumps
from bevflight.vision.paired_cues import MODES, PairedPilot
from bevflight.vision.rig_pair import CausalRig, full_rig
from bevflight.vision.square_head import load


def evaluate_pixel(folder, key, evidence, source, kind):
    distances = []
    for row in evidence:
        t = int(row["time"])
        obs = source.index["frames"][t]
        state = unpack(obs["pose"])
        with np.load(folder / "reference" / key / obs["shutter"]) as ref:
            for o in row["observations"]:
                c = int(o["camera"] == "down")
                u, v = np.array(o["pixel"]) // 5
                if not ref["z"][c, v, u]:
                    distances.append((c, None, False))
                else:
                    p = full_rig(state)[c].unproject(o["pixel"], ref["z"][c, v, u])
                    distances.append(
                        (
                            c,
                            float(np.linalg.norm(p - o["world"])),
                            bool(ref["kind"][c, v, u] == kind),
                        )
                    )
    return distances


def trial(folder, key, spec, net, mode, head=None, record=None, finish=False, rank=False):
    req = Request.from_json(spec)
    source = Source(folder, key, spec)
    g = Grid(**source.index["grid"])
    observer = CausalRig(net, g)
    pilot = PairedPilot(
        req.order,
        g,
        unpack(source.index["frames"][0]["pose"]),
        req.scan_m,
        req.speed,
        model=net,
        detector=source.predict,
        mode=mode,
        head=head,
        record=record,
    )
    if rank:
        from bevflight.vision.precision import configure

        configure(pilot)
    agreed = None
    proof = []
    for row in source.index["frames"]:
        state = unpack(row["pose"])
        t = row["t"]
        packet = source(state, t)
        pred = observer.update(state, t, packet)
        pilot.paired(state, t, packet, pred)
        if agreed is None and pilot.update(state, t, None, False):
            agreed = pilot.candidate
            proof = pilot.confirmation
            if not finish:
                break
    errors = evaluate_pixel(folder, key, proof, source, req.order.cue)
    return dict(
        key=key,
        mode=mode,
        candidate=agreed,
        proof=proof,
        pixels=errors,
        history=pilot.trace,
        updates=source.offset,
    )


def main():
    from bevflight.vision.urban import Networks

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--mode", choices=MODES, nargs="+", required=True)
    p.add_argument("--head", type=Path)
    p.add_argument("--rank", action="store_true")
    p.add_argument("--label", default="compact")
    a = p.parse_args()
    net = Networks(KIT / "compact")
    head = load(a.head)
    folder = order_path(a.storage, "pilot")
    dest = folder / ("preview-" + a.label)
    dest.mkdir(parents=True, exist_ok=True)
    specs = plans("pilot")
    for key in a.only or specs:
        for m in a.mode:
            result = trial(folder, key, specs[key], net, m, head, rank=a.rank)
            c = result["candidate"]
            print(
                key,
                m,
                result["updates"],
                c["box_views"] if c else "-",
                sum(r[2] for r in result["pixels"]),
                len(result["pixels"]),
                round(np.mean([r[1] for r in result["pixels"] if r[1] is not None] or [-1]), 2),
                flush=True,
            )
            (dest / (key + "-" + m + ".json")).write_text(dumps(result) + "\n")


if __name__ == "__main__":
    main()
