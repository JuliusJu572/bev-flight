"""How much does the prior matter if the same camera has to confirm it?

A trial is a matched pair, never two independently credited classifications.
The 'ensemble' baseline uses an external aerial chart. The other four use a
mosaic assembled along a patrol route. All five use the steerable inspector.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
from fused_maps import ROOT, digest, read
from shore_pairs import ARMS, OUT, SAMPLES, STAMP
from transfer_alignment import record
from water_study import SIDES, evaluate

METHODS = (*ARMS, "ensemble")
SUMMARY = OUT / "comparison.json"


def collect(panel, arm, orders):
    path = OUT / (panel + "-" + arm + ".json")
    if arm == "ensemble":
        path = ROOT / "reports/hydro" / (("new-" if panel == "next" else "") + "ensemble.json")
    data = read(path)
    cases = data["pairs"]
    if data["method"] != arm or data["summary"] != evaluate(cases) or set(cases) != set(orders):
        raise ValueError("inconsistent result set")
    if arm != "ensemble" and (data["protocol"] != digest(STAMP) or data["panel"] != panel):
        raise ValueError("dictionary changed")
    for k, pair in cases.items():
        for side in SIDES:
            row = pair[side]
            if (
                row["original"] != orders[k][side]
                or row["passed"] != (row["outcome"] == "pass")
                or row["expected_absent"] != (side == "foil")
            ):
                raise ValueError("the two trials are not comparable")
            if bool(row["legs"]) != (len(row["confirmation"]) == 3):
                raise ValueError("inconsistent proof")
    return cases, digest(path)


def paired(left, right):
    if set(left) != set(right):
        raise ValueError("partial panel")
    delta = Counter()
    table = {}
    gain = []
    loss = []
    for k in sorted(left):
        a, b = left[k], right[k]
        index = a["asked"]["request"]["tile"]
        v = int(all(b[s]["passed"] for s in SIDES)) - int(all(a[s]["passed"] for s in SIDES))
        if v > 0:
            gain.append(k)
        if v < 0:
            loss.append(k)
        n = table.setdefault(index, [0, 0])
        n[0] += 1
        n[1] += v
        delta[v] += 1
    if not table:
        raise ValueError("empty panel")
    n = len(table)
    m = np.asarray(list(table.values()), int)
    draws = np.random.default_rng(904172).integers(n, size=(4000, n))
    counts = m[draws].sum(1)
    ci = np.quantile(counts[:, 1] / counts[:, 0], (0.025, 0.975))
    return dict(
        tiles=n,
        gained=gain,
        lost=loss,
        unchanged=delta[0],
        delta_pairs=len(gain) - len(loss),
        tile_bootstrap_95=np.round(ci, 5).tolist(),
    )


def main(check):
    groups = {}
    sources = {}
    all_cases = {k: {} for k in METHODS}
    launches = set()
    for panel, path in SAMPLES.items():
        trials = read(path)
        groups[panel] = {}
        sources[panel] = {}
        for arm in METHODS:
            cases, sha = collect(panel, arm, trials)
            groups[panel][arm] = evaluate(cases)
            sources[panel][arm] = sha
            for k, pair in cases.items():
                context = pair["asked"]["original"]
                launches.add((context["tile"], *context["start"][:2]))
                all_cases[arm][k + "-" + panel] = pair
    if len(launches) != 144:
        raise ValueError("duplicate launches")
    combined = {arm: evaluate(b) for arm, b in all_cases.items()}
    delta = {
        a + "_to_" + b: paired(all_cases[a], all_cases[b])
        for a, b in (
            ("joint", "canton"),
            ("joint", "specialist"),
            ("specialist", "unspread"),
            ("specialist", "ensemble"),
            ("canton", "ensemble"),
        )
    }
    res = dict(
        inputs=sources,
        strict_pairs=len(launches),
        confidence="Resample 1 km tiles with replacement 4000 times, keep both nouns and all paired policies together. Descriptive interval, repeated study area.",
        panels=groups,
        combined=combined,
        change=delta,
    )
    record(SUMMARY, res, check)
    for k, v in combined.items():
        print(
            k,
            v["overall"]["both"],
            [group["both"] for group in v["by_scene"].values()],
            v["safe"],
            v["contacts"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
