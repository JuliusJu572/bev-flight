"""Reorder matched one-word camera replays with a bounded per-pair graph LRU.

Sensor frames, temporal buffers, BEV, requests and controls are recomputed
for both sides. No gimbal case goes through this scheduler. As with
grouped_flights.py use the original drivers for assembly and verification.
"""

from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import reobserve_study as prior
import transfer_lock as region
import transfer_water as series
from air_pairs import KIT, OUT, digest, order_path, read, root_for
from graph_memory import GraphMemory
from grouped_flights import Heads, check, make_network, parameters, store
from transfer_alignment import atlas
from water_shutters import PANELS, order

from bevflight.vision.named_water import Names
from bevflight.vision.pixel_head import Residual
from bevflight.vision.typed_cues import TypeGuide
from bevflight.water import WaterOrder


class Pairs:
    def __init__(self, a):
        self.a = a
        self.held = a.panel == "transfer"
        self.src = order_path(a.storage, "water-" + a.panel)
        self.cases = read(PANELS[a.panel])
        self.chosen = series.sealed()
        self.version = region.frozen() if self.held else digest(series.REG)
        self.supplement = prior.approve(False)
        self.capture = read(OUT / "water" / (a.panel + "-captures.json"))
        if self.capture["tasks"] != digest(PANELS[a.panel]):
            raise ValueError("wrong shutters")
        self.memory = GraphMemory(a.mib * 2**20, disk=a.spill_mib * 2**20, folder=a.storage)
        self.net = make_network(self.memory)
        self.heads = Heads(self.memory)
        self.names = KIT / "paired" / self.chosen["names"] / "names.onnx"
        if (
            self.names != prior.NAMES
            or KIT / "paired" / self.chosen["depth"] / "head.onnx" != prior.OPTICAL
        ):
            raise ValueError("models changed")
        self.surface = self.memory.session(Residual(self.names).sess, self.names)
        self.labels = series.unseen() if self.held else series.original()
        self.survey = None
        if set(a.arms).intersection((*series.ASSISTED, "reobserve")):
            self.survey = atlas("transfer" if self.held else "review", series.PRIOR)

    def trial(self, arm, key, pair, side, idx, detector, scratch):
        raw = pair[side]
        spec = order(pair)
        request = WaterOrder.from_json(raw)
        a = copy(self.a)
        a.arm = arm
        a.split = a.panel
        root = a.maps if self.held else root_for(a, spec)
        code = a.panel + ("_absent-" if side == "foil" else "_") + key
        labels = self.labels[spec["tile"]]
        special = arm == "reobserve"
        if special:
            a.design = "reobserve-context"
            a.prior = "context"
            a.mode = "hybrid"
            stamp = dict(
                version=self.supplement,
                record=idx,
                boxes=detector,
                prior=self.survey.digest,
                utterance=raw,
            )
            dest = self.src / "reobserve" / a.design / (code + ".gz")
        else:
            guide = TypeGuide(self.survey, request.kind) if arm in series.ASSISTED else None
            stamp = dict(
                version=self.version,
                panel=a.panel,
                arm=arm,
                selection=self.chosen,
                shutter=idx,
                detector=detector,
                guide=guide.digest if guide else None,
            )
            dest = self.src / "flights" / arm / (key + "-" + side + ".gz")
        file = dest.with_suffix(".json")
        if dest.is_file() and file.is_file():
            saved = read(file)
            if saved["stamp"] != stamp:
                raise ValueError("do not mix versions " + str(file))
            if scratch is None:
                return False
        elif scratch is not None:
            raise ValueError("proof requires complete launch")
        track = scratch if scratch is not None else dest
        track.parent.mkdir(parents=True, exist_ok=True)
        head = self.heads.get(self.chosen["depth"])
        if special:
            model = self.net, Names(head, self.surface)
            row = prior.run_trial(
                a,
                self.src,
                key,
                code,
                spec,
                stamp,
                model,
                self.survey,
                request,
                track,
                self.labels,
            )
            prior.validate(a, self.src, key, row, code, spec, stamp, track, request, self.labels)
        else:
            names = self.surface if arm != "word" else None
            row = series.flight(
                a,
                self.src,
                root,
                key,
                side,
                raw,
                spec,
                self.net,
                head,
                names,
                guide,
                track,
                stamp,
                labels,
            )
            series.audit(a, row, key, side, raw, spec, stamp, labels, track)
        if scratch is not None:
            if saved != row or digest(scratch) != digest(dest):
                raise ValueError("changed result " + str(dest))
            print("verified", arm, key, side, digest(dest), flush=True)
        else:
            store(file, row)
        return True

    def run(self):
        if self.a.proof and (
            self.held or self.a.panel != "first" or self.a.arms != ["word", "temporal"]
        ):
            raise ValueError("prove with two completed camera controls")
        order = list(enumerate(self.cases.items()))
        order.sort(key=lambda q: (q[0] % 24, (q[0] // 24 - self.a.index) % 3))
        for i, (key, pair) in order:
            if i % self.a.parts != self.a.index:
                continue
            index = digest(self.src / "index" / (key + ".json"))
            if index != self.capture["records"][key]["index"]:
                raise ValueError("shutter mismatch " + key)
            boxes = digest(self.src / "boxes-mps" / (key + ".json"))
            self.memory.clear()
            n = 0
            t0 = perf_counter()
            c0 = process_time()
            with TemporaryDirectory(dir=self.a.storage) as tmp:
                for side in series.SIDES:
                    for arm in self.a.arms:
                        scratch = Path(tmp) / (arm + "-" + side + ".gz") if self.a.proof else None
                        n += self.trial(arm, key, pair, side, index, boxes, scratch)
            m = self.memory
            print(
                i + 1,
                key,
                n,
                m.hits,
                m.calls,
                round(m.peak / 2**20, 2),
                round(process_time() - c0, 3),
                round(perf_counter() - t0, 3),
                m.disk_reads,
                round(m.bytes_written / 2**20, 2),
                flush=True,
            )
            if self.a.proof:
                if not m.hits:
                    raise ValueError("no graphs were reused")
                return


if __name__ == "__main__":
    p = parameters(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--proof", action="store_true")
    p.add_argument("--arms", choices=[*series.ARMS, "reobserve"], nargs="+", required=True)
    a = p.parse_args()
    check(a)
    runner = Pairs(a)
    try:
        runner.run()
    finally:
        runner.memory.close()
