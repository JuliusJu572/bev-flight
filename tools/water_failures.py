"""Replay every missed ensemble cue and locate the first insufficient check.

The original pilot runs without a changed threshold. A passive recorder
takes a copy of the eligibility masks after each pose accepted by the
voting clock. Only after the flight has been checked against the archived
trace are the reference labels loaded. A failed check is diagnostic and
does not by itself identify the underlying cause of a model error.
"""

from __future__ import annotations

import argparse
import gzip
import json
from math import cos, sin
from pathlib import Path
from unittest.mock import patch

import numpy as np
from basin_study import Equipment
from hydrography import OUT, ROOT, digest, grids, locations, read
from water_audit import nearest
from water_pairs import paths
from water_study import trace

from bevflight import active_survey
from bevflight.instructions import local_support
from bevflight.mission import footprint_distance
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.cue_geometry import surface_gate
from bevflight.water import TYPES, WaterOrder

LAYERS = ("in_frame", "prior", "water", "rank", "accepted")
PANEL = ("ensemble", "new-ensemble")
REPORT = OUT / "gate-audit.json"


class LogPilot(active_survey.ActivePilot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.flags = []

    def observe(self, state, time, frame, camera=None, rgb=None, *, optical=None):
        mixed = super().observe(state, time, frame, camera, rgb, optical=optical)
        if not self.votes or self.votes[-1][0] != time:
            return mixed
        theta = (optical or state).yaw
        x, y = self.grid.axes()
        u = x[None, :] - state.position[0]
        v = y[:, None] - state.position[1]
        fwd = cos(theta) * u + sin(theta) * v
        cross = np.abs(cos(theta) * v - sin(theta) * u)
        prob = np.where(mixed.visible, mixed.semantic[..., Land.WATER], 0.0)
        support = local_support(self.chart)
        live, score = surface_gate(Land.WATER, mixed, fwd, cross, prob, self.chart, support)
        raw = self.inspection.in_view & mixed.visible & (mixed.posterior.count >= 2)
        raw &= (fwd >= 16) & (fwd <= 175) & (cross <= 0.88 * fwd)
        prior = raw & (self.chart >= self.pan_min_support) & (support >= 0.12)
        wet = prior & (prob >= 0.05)
        ranked = wet & (score >= 0.36)
        voted = self.votes[-1][1]
        if not np.array_equal(ranked, voted) or not np.array_equal(
            live & self.inspection.in_view & (self.chart >= self.pan_min_support), voted
        ):
            raise ValueError("the diagnostic masks cannot reproduce this pilot")
        self.flags.append((time, np.stack([raw, prior, wet, ranked, voted]), prob.copy()))
        return mixed


def count(flags, match):
    peak = np.zeros((len(LAYERS), *match.shape), np.int16)
    evidence = 0.0
    for j, (now, masks, prob) in enumerate(flags):
        recent = [data for t, data, _ in flags[: j + 1] if now - t <= 5]
        peak = np.maximum(peak, np.sum(recent, axis=0))
        evidence = max(evidence, float(prob[match & masks[1]].max(initial=0)))
    return dict(
        max_water_on_prior=round(evidence, 6),
        max_votes={k: int(row[match].max(initial=0)) for k, row in zip(LAYERS, peak, strict=True)},
        three={
            k: int(np.count_nonzero((row >= 3) & match))
            for k, row in zip(LAYERS, peak, strict=True)
        },
    )


def classify(v):
    if v["outcome"] in {"false_turn", "wrong_cell"}:
        return "unexpected_cue" if v["outcome"] == "false_turn" else "wrong_location"
    return next((k for k in LAYERS if v["three"][k] == 0), "after_vote")


def one(a, kit, arm, key, side, r):
    raw = r["original"]
    spec = WaterOrder.from_json(raw)
    q = spec.request
    area = locations()[q.tile][0]
    path = a.cache / arm / (key + "-" + side + ".json.gz")
    if digest(path) != r["archive"]:
        raise ValueError("different raw data")
    # This changes only which subclass logs masks. The comparison below
    # covers the full track, every A* revision and the confirmation images.
    with patch.object(active_survey, "ActivePilot", LogPilot):
        run = kit.fly(raw, getattr(a, area), area)
    if run.status != r["status"] or json.loads(dumps(trace(run))) != json.loads(
        gzip.decompress(path.read_bytes())
    ):
        raise ValueError("instrumented flight differs from publication " + key)
    log = run.search
    ref = grids()[q.tile]
    x, y, u, v = [p // 5 for p in q.route().crop]
    target = ref[y:v, x:u] == (TYPES.index(spec.kind) + 1)
    accept = footprint_distance(target, 5.0) <= 10
    item = dict(
        tile=q.tile,
        area=area,
        kind=spec.kind,
        outcome=r["outcome"],
        trace_sha256=r["archive"],
        poses=len(log.flags),
        cells=int(target.sum()),
        near=int(accept.sum()),
        gap_m=r["typed_gap_m"],
        chosen=None,
        **count(log.flags, accept),
    )
    if r["legs"]:
        point = r["legs"][0]["landmark"]["point"]
        near, gap = nearest(q, ref, point)
        item["chosen"] = dict(
            xy=point[:2],
            nearest_type=near,
            nearest_m=gap,
            chart=r["legs"][0]["landmark"]["chart"],
            votes=[v["prob"] for v in r["confirmation"]],
        )
    item["diagnostic"] = classify(item)
    return item


def audit(rows):
    report = dict(
        layers=list(LAYERS),
        gates="Count cells within 10 m of a matching reference footprint with at least three pose-spaced votes in a five-second window. Reference labels are used only after the identical archive replay.",
        cases=rows,
    )
    expected = set()
    for arm in PANEL:
        data = read(OUT / (arm + ".json"))
        for key, pair in data["pairs"].items():
            for side, r in pair.items():
                if r["passed"]:
                    continue
                tag = f"{arm}/{key}/{side}"
                expected.add(tag)
                item = rows[tag]
                counts = [item["three"][k] for k in LAYERS]
                if (
                    item["outcome"] != r["outcome"]
                    or item["gap_m"] != r["typed_gap_m"]
                    or item["trace_sha256"] != r["archive"]
                    or item["diagnostic"] != classify(item)
                    or counts != sorted(counts, reverse=True)
                    or counts[-1] != counts[-2]
                    or (item["chosen"] is not None) != bool(r["legs"])
                ):
                    raise ValueError("misattributed diagnostic " + tag)
    if set(rows) != expected:
        raise ValueError("unexpected case list")
    report["sources"] = {p: digest(OUT / (p + ".json")) for p in PANEL}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    paths(p)
    p.add_argument("--cache", type=Path, default=ROOT / "runs/water-pairs")
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.check and not a.verify:
        rows = read(REPORT)["cases"]
    else:
        rows = {}
        kit = Equipment("ensemble")
        for arm in PANEL:
            for key, pair in read(OUT / (arm + ".json"))["pairs"].items():
                for side, r in pair.items():
                    if r["passed"]:
                        continue
                    tag = f"{arm}/{key}/{side}"
                    item = one(a, kit, arm, key, side, r)
                    rows[tag] = item
                    print(
                        tag,
                        item["diagnostic"],
                        item["three"],
                        item["max_water_on_prior"],
                        item["gap_m"],
                        flush=True,
                    )
    result = audit(rows)
    if a.check:
        if result != read(REPORT):
            raise ValueError("different failure audit")
    else:
        REPORT.write_text(dumps(result) + "\n")
    print(len(rows), "unsuccessful flights examined")


if __name__ == "__main__":
    main()
