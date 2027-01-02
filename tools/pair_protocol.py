"""Seal the design before the historical command reflight.

Neither the 48 development missions nor the 144 historical reviews are a
new geographical test. That test is sealed by transfer_lock separately.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from air_pairs import KIT, OUT, ROOT, Request, digest, plans, read
from pair_flights import signature

from bevflight.report import dumps
from bevflight.vision.paired_cues import MODES

LOCK = OUT / "protocol.json"
STUDENTS = ("image", "range", "attention")
CORE = ("compact", *STUDENTS)
RADII = (2.5, 5.0, 10.0)
STANDARD = 5.0
VOTES = 3


def choose():
    """Same dev score for model and epoch. No command results enter this choice."""
    options = {}
    for name in STUDENTS:
        report = read(OUT / ("train-" + name + ".json"))
        model = report["model"]
        epoch = report["history"][model["chosen"] - 1]
        stats = epoch["scores"]["all"]
        score = stats["miou"] - 2 * stats["absrel"]
        if (
            model["design"] != name
            or model["source"] != digest(OUT / "training-source.json")
            or epoch["epoch"] != model["chosen"]
            or abs(epoch["score"] - score) > 1e-8
            or score != max(x["score"] for x in report["history"])
            or digest(KIT / "paired" / name / "head.onnx") != model["export"]["sha256"]
        ):
            raise ValueError("changed selection evidence")
        options[name] = score
    return max(options, key=options.get), options


def approved(rows, radius=STANDARD, *, exclude_anchors=False):
    """Test agreement on the target class and the fused 3-D location.

    Both cameras exposing the same target at once still count as one pose.
    One correct view suffices per pose. Require three supported poses and a
    two-thirds majority of all votes. This is an audit, never an online gate.
    """
    stamps = {r["time"] for r in rows}
    correct = {
        r["time"]
        for r in rows
        if (not exclude_anchors or not r["anchor"])
        and r["exact_class"]
        and r["estimate_error_m"] is not None
        and r["estimate_error_m"] <= radius
    }
    return len(correct) >= VOTES and 3 * len(correct) >= 2 * len(stamps)


def outcome(row, radius=STANDARD, *, exclude_anchors=False):
    if row["verdict"] != "pass" or row["absent"]:
        return row["verdict"]
    if not approved(row["checks"], float("inf"), exclude_anchors=exclude_anchors):
        return "class_or_support"
    if not approved(row["checks"], radius, exclude_anchors=exclude_anchors):
        return "depth_or_alignment"
    return "pass"


def arms(winner):
    return [(d, m) for d in CORE for m in ("pair", "hybrid")] + [
        (winner, m) for m in MODES if m not in ("pair", "hybrid")
    ]


def recipe():
    winner, table = choose()
    cases = plans("review")
    family = Counter(k.rsplit("_", 1)[1].rsplit("-", 1)[0] for k in cases)
    launches = [(r.tile, *r.start) for r in map(Request.from_json, cases.values())]
    if len(set(launches)) != 144 or sorted(family.values()) != [24] * 6:
        raise ValueError("balanced and unique launches required")
    files = [
        Path(__file__).resolve(),
        OUT / "training-source.json",
        *(OUT / ("train-" + d + ".json") for d in STUDENTS),
        ROOT / "tools/ray_benchmark.py",
        ROOT / "tools/pair_scores.py",
        ROOT / "tools/pair_dataset.py",
        ROOT / "tools/pair_features.py",
        ROOT / "tools/train_pair.py",
        ROOT / "tools/pair_model.py",
        ROOT / "src/bevflight/vision/cue_geometry.py",
        ROOT / "src/bevflight/vision/urban.py",
        ROOT / "src/bevflight/vision/urban_features.py",
        ROOT / "src/bevflight/vision/camera.py",
        ROOT / "src/bevflight/vision/city_renderer.py",
    ]
    return dict(
        split="144 archived launch conditions, no training-tile command outcomes",
        scope="Earlier test districts used during development. Independent geography comes later.",
        nominal="Correct class within 10 m in XY, safe motion, all commanded turns or correct stop.",
        stricter="Nominal plus >=3 poses and >=2/3 of poses with at least one exact-class first visible pixel within 5 m of fused XYZ.",
        grid_m=5,
        coincidence_m=STANDARD,
        sensitivity_m=list(RADII),
        includes_absent=True,
        never_treat_no_box_as_detector_success=True,
        selection="Highest development mIoU minus twice AbsRel, ignoring mission results.",
        scores=table,
        family=family,
        primary=winner,
        files={str(f.relative_to(ROOT)): digest(f) for f in files},
        arms={
            d + "-" + m: signature(SimpleNamespace(design=d, mode=m, split="review"), cases)
            for d, m in arms(winner)
        },
    )


def frozen(a=None, cases=None, sig=None):
    expected = read(LOCK)["recipe"]
    if expected != recipe():
        raise ValueError("changed paired protocol")
    if a is not None and (
        a.split != "review"
        or cases != plans("review")
        or expected["arms"].get(a.design + "-" + a.mode) != sig
    ):
        raise ValueError("unregistered method")
    return expected["primary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    if a.seal:
        body = dict(utc=datetime.now(timezone.utc).isoformat(), recipe=recipe())
        with LOCK.open("x") as stream:
            stream.write(dumps(body) + "\n")
    print(frozen(), digest(LOCK))
