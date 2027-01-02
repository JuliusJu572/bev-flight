"""Optional memory-limited scheduling of matched offline ablations.

Only the order of independent trials changes. Execute the original flight
functions in full. Store per-trial resume records in the original locations
and call each study's normal --resume and --check --verify afterwards to
assemble the signed denominators. Nothing here writes a published score.

The shared LRU holds only exact CPU graph outputs for a single launch.
Each arm still replays sensor data, builds its own temporal state, renders
the post-turn observations, runs the controller and checks the footprint.
Proof mode replays existing examples without touching any results.
"""

from __future__ import annotations

import argparse
import os
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import optical_study as optical
import pair_flights as first
import pair_protocol as broad
import paired_columns as column
import paired_extension as extra
import reobserve_study as prior
import transfer_lock as region
import transfer_paired as new
from air_pairs import KIT, Request, digest, order_path, plans, read, root_for, settings
from graph_memory import GraphMemory
from transfer_alignment import atlas

from bevflight.report import dumps
from bevflight.vision.square_head import load
from bevflight.vision.urban import Networks


def make_network(memory):
    root = KIT / "compact"
    net = Networks(root)
    for i, part in enumerate(("view", "columns")):
        net.models[i] = memory.session(net.models[i], root / (part + ".onnx"))
    return net


class Heads:
    def __init__(self, memory):
        self.memory = memory
        self.models = {}

    def get(self, name):
        if name == "compact":
            return None
        if name not in self.models:
            path = KIT / "paired" / name / "head.onnx"
            model = load(path, encoder=optical.missing_tokens if name == "square-small" else None)
            model.sess = self.memory.session(model.sess, path)
            self.models[name] = model
        # Mutable confidence and token state must be new for each flight.
        return copy(self.models[name])


def store(dst, obj):
    pending = dst.with_name(dst.name + "." + str(os.getpid()) + ".pending")
    try:
        pending.write_text(dumps(obj) + "\n")
        os.replace(pending, dst)
    finally:
        pending.unlink(missing_ok=True)


def protocols(a, cases):
    transfer = a.split == "transfer"
    arms = []

    def add(kind, methods, version):
        for d, m in methods:
            arms.append((kind, d, m, version))

    version = region.frozen()
    if transfer:
        add("transfer", new.arms(), version)
    else:
        for d, m in broad.arms(broad.frozen()):
            b = copy(a)
            b.mode, b.design = m, d
            sig = first.signature(b, cases)
            broad.frozen(b, cases, sig)
            add("old", [(d, m)], sig)
        for p in ("ranking", "square"):
            add("extra", extra.designs(p), extra.locked(p))
    columns = column.frozen()
    add("column", column.ARMS, version if transfer else columns)
    add("optics", [(d, "hybrid") for d in optical.ARMS if d != "adaptive"], optical.seal(False))
    add(
        "prior",
        [("reobserve-" + p, "hybrid") for p in ("patrol", "context")],
        prior.approve(False),
    )
    return arms


class Matches:
    def __init__(self, a):
        self.a = a
        self.held = a.split == "transfer"
        self.src = order_path(a.storage, a.split)
        self.cases = new.draw() if self.held else plans("review")
        self.arms = protocols(a, self.cases)
        self.capture = read(new.CAPTURE) if self.held else None
        self.ledger = read(optical.manifest(a.split))
        if self.ledger["encoder"] != optical.upstream() or set(self.ledger["cases"]) != set(
            self.cases
        ):
            raise ValueError("wrong transfer tokens")
        self.surveys = {}
        self.memory = GraphMemory(a.mib * 2**20, disk=a.spill_mib * 2**20, folder=a.storage)
        self.net = make_network(self.memory)
        self.heads = Heads(self.memory)

    def survey(self, name):
        if name not in self.surveys:
            self.surveys[name] = atlas(self.a.split, name)
        return self.surveys[name]

    def setup(self, arm, key, spec, index, boxes):
        kind, d, m, version = arm
        a = copy(self.a)
        a.mode, a.design = m, d
        a.maps = a.maps if self.held else root_for(a, spec)
        label = d + "-" + m
        folder = self.src / "flights" / label
        survey = ledger = None
        head = d.removeprefix("ranked-")
        stamp = dict(method=label, protocol=version, detector=boxes)
        if kind == "transfer":
            if version != self.capture["protocol"]:
                raise ValueError("wrong geographic registration")
            stamp.update(capture=digest(new.CAPTURE))
        elif kind == "old":
            stamp = version
        elif kind == "extra":
            stamp.update(images=index)
        elif kind == "column":
            stamp.update(camera=index)
            head = column.pick()[1]
        elif kind == "optics":
            camera, _, use = optical.ARMS[d]
            folder = self.src / "optics" / label
            head = "square-" + camera
            ledger = self.ledger if camera == "small" else None
            survey = self.survey("patrol") if use else None
            stamp = dict(
                method=label,
                version=version,
                image=index,
                detector=boxes,
                teacher=ledger["cases"][key] if ledger else None,
                patrol=survey.digest if survey else None,
            )
        elif kind == "prior":
            a.prior = d.removeprefix("reobserve-")
            survey = self.survey(a.prior)
            folder = self.src / "reobserve" / d
            stamp = dict(
                version=version, record=index, boxes=boxes, prior=survey.digest, utterance=spec
            )
            head = "square-pupil"
        else:
            raise ValueError(kind)
        return a, folder / (key + ".gz"), stamp, survey, ledger, head

    def trial(self, arm, key, spec, index, boxes, scratch):
        kind, d, m, _ = arm
        a, dest, stamp, survey, ledger, model = self.setup(arm, key, spec, index, boxes)
        path = dest.with_suffix(".json")
        if dest.is_file() and path.is_file():
            saved = read(path)
            if saved["method" if kind == "old" else "stamp"] != stamp:
                raise ValueError("do not mix experiments: " + str(path))
            if scratch is None:
                return False
        elif scratch is not None:
            raise ValueError("proof requires a completed baseline")
        track = scratch if scratch is not None else dest
        track.parent.mkdir(parents=True, exist_ok=True)
        req = Request.from_json(spec)
        head = self.heads.get(model)
        args = (self.src, key, spec)
        if kind == "old":
            row = first.run(a, self.net, head, key, spec, self.src, track)
        elif kind in ("transfer", "extra"):
            row = new.trial(a, *args, self.net, head, track)
        elif kind == "column":
            row = column.replay(a, self.net, head, *args, a.maps, track)
        elif kind == "optics":
            row = optical.run_one(
                a, self.net, head, survey, ledger, req, key, self.src, spec, track
            )
        else:
            row = prior.run_trial(
                a, self.src, key, key, spec, stamp, (self.net, head), survey, None, track, {}
            )
        if kind == "column":
            column.validate(row, key, spec, a, track)
        elif kind == "optics":
            optical.validate(a, key, spec, stamp, row, track, self.src)
        elif kind == "prior":
            prior.validate(a, self.src, key, row, key, spec, stamp, track, None, {})
        else:
            first.verify(row, key, spec, a, track)
        record = (
            row
            if kind == "prior"
            else dict(method=stamp, row=row)
            if kind == "old"
            else dict(stamp=stamp, row=row)
        )
        if scratch is not None:
            if digest(scratch) != digest(dest) or saved != record:
                raise ValueError("mismatch for " + d + "-" + m)
            print("verified", d, m, key, digest(dest), flush=True)
        else:
            store(path, record)
        return True

    def run(self):
        selected = self.arms
        if self.a.proof and not self.a.full_proof:
            trial2 = "range-hybrid" if self.held else "ranked-range-hybrid"
            selected = [
                v
                for v in self.arms
                if v[1] + "-" + v[2] in ("range-pair", trial2, "adaptive-hybrid")
            ]
            if len(selected) != 3:
                raise ValueError("wrong proof sample")
        order = list(enumerate(self.cases.items()))
        if self.held:
            # Interleave the seven request types without changing their identities or partitions.
            order.sort(key=lambda q: (q[0] % 24, (q[0] // 24 - 3 - self.a.index) % 7))
        for i, (key, spec) in order:
            if i % self.a.parts != self.a.index:
                continue
            src = self.src
            index = digest(src / "index" / (key + ".json"))
            boxes = digest(src / "boxes-mps" / (key + ".json"))
            if self.held and self.capture["tasks"][key]["index"] != index:
                raise ValueError("changed capture")
            self.memory.clear()
            n = 0
            t0 = perf_counter()
            c0 = process_time()
            with TemporaryDirectory(dir=self.a.storage) as tmp:
                for j, arm in enumerate(selected):
                    if self.a.exclude_adaptive and arm[1] == "adaptive" and arm[2] == "hybrid":
                        continue
                    scratch = Path(tmp) / (str(j) + ".gz") if self.a.proof else None
                    n += self.trial(arm, key, spec, index, boxes, scratch)
            mem = self.memory
            print(
                i + 1,
                key,
                n,
                mem.hits,
                mem.calls,
                round(mem.peak / 2**20, 2),
                round(process_time() - c0, 3),
                round(perf_counter() - t0, 3),
                mem.disk_reads,
                round(mem.bytes_written / 2**20, 2),
                flush=True,
            )
            if self.a.proof:
                if mem.hits == 0:
                    raise ValueError("no graph was reused")
                return


def parameters(p):
    settings(p)
    p.add_argument("--maps", type=Path)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--mib", type=int, default=112, help="Tensor budget for a single launch.")
    p.add_argument(
        "--spill-mib",
        type=int,
        default=0,
        help="Private per-launch file for evicted graph outputs, removed at reset.",
    )
    p.set_defaults(verify=True)
    return p


def check(a):
    if not 0 <= a.index < a.parts or not 0 <= a.mib <= 256 or not 0 <= a.spill_mib <= 384:
        raise ValueError("partition or cache outside supported range")


if __name__ == "__main__":
    p = parameters(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--split", choices=["review", "transfer"], required=True)
    p.add_argument("--proof", action="store_true")
    p.add_argument(
        "--full-proof",
        action="store_true",
        help="check all arms for one completed launch, including exact gzip bytes",
    )
    p.add_argument(
        "--exclude-adaptive",
        action="store_true",
        help="Only when the original adaptive-hybrid job is already running separately.",
    )
    a = p.parse_args()
    if a.full_proof:
        a.proof = True
    check(a)
    runner = Matches(a)
    try:
        runner.run()
    finally:
        runner.memory.close()
