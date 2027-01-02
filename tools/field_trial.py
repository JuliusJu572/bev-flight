"""Freeze the last geographic command panel before viewing its first scores.

The inventory is for reproducibility. Its digest identifies a policy and
dataset, not an external timestamp or an assertion of independent grading.
The two previous panels are explicitly development data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from bevflight.zurich_splits import FIELD

ROOT = Path(__file__).resolve().parents[1]
INSPECT = "examples/zurich/inspection-context/surface.onnx"
TASKS = "reports/commands-field.json"
CORE = [
    "airframe",
    "bezier",
    "comfort",
    "command",
    "continuity",
    "costs",
    "cruise",
    "geometry",
    "heading",
    "instructions",
    "mapping",
    "memory",
    "mission",
    "model",
    "navigation",
    "planner",
    "rays",
    "sightline",
    "stitch",
    "tracking",
    "trajectory",
    "zurich",
    "zurich_flights",
    "zurich_splits",
]
PERCEPTION = ["camera", "city_renderer", "cue_geometry", "inspection", "urban", "urban_features"]
USER_MODE = "bev+oblique-{oblique}+approach+anticipate+pan0.4+geometry+chart-{chart}"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def protocol():
    source = ROOT / "src" / "bevflight"
    paths = [source / (n + ".py") for n in CORE]
    paths.extend(source / "vision" / (n + ".py") for n in PERCEPTION)
    paths.extend(ROOT / "tools" / n for n in ["command_study.py", "score_zurich.py"])
    paths.extend((ROOT / "accelerators").rglob("*.cpp"))
    paths.extend(
        ROOT / q
        for q in [
            TASKS,
            "reports/field-tiles.json",
            INSPECT,
            "examples/zurich/compact/view.onnx",
            "examples/zurich/compact/columns.onnx",
            "examples/zurich/charts/decoder.safetensors",
            "examples/zurich/charts/model.json",
        ]
    )
    orders = load(ROOT / TASKS)
    panel = set(load(ROOT / "reports/field-tiles.json")["split"]["field"])
    used = set(sum(load(ROOT / "reports/urban-tiles.json")["split"].values(), []))
    if (
        len(orders) != 48
        or {o["tile"] for o in orders.values()} != panel
        or panel != set(FIELD)
        or used & panel
    ):
        raise ValueError("invalid geographic split")
    if any(set(q) & {"goal", "target", "destination", "end", "via"} for q in orders.values()):
        raise ValueError("coordinate supplied with conditional instruction")
    return dict(
        profile="lite",
        device="onnx",
        pan_min_support=0.40,
        prior="RGB: joint",
        options=[
            "--inspect",
            INSPECT,
            "--pan",
            "--pan-min-support",
            "0.4",
            "--turn-preview",
            "--cue-geometry",
        ],
        groups={k: 8 for k in ("tree", "building", "sequence", "road", "water", "absent")},
        min_each_exclusive=0.90,
        max_unsafe=0,
        tiles=list(FIELD),
        sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(paths))},
    )


def verify_results(chart, report):
    from command_study import audit

    info = load(chart / "tiles.json")
    if info["model_sha256"] != digest(ROOT / "examples/zurich/charts/decoder.safetensors") or set(
        info["tiles"]
    ) != set(FIELD):
        raise ValueError("unmatched field decoder or chart inventory")
    from bevflight.model import Land
    from bevflight.vision.chart import Chart

    prior = Chart(chart)
    for name in FIELD:
        prior.probability(name, (0, 0, 1000, 1000), Land.WATER)
    data = load(report)
    mode = USER_MODE.format(
        oblique=digest(ROOT / INSPECT)[:12], chart=digest(chart / "tiles.json")[:12]
    )
    expect = dict(profile="lite", pack=None, device="onnx", mode=mode)
    if any(data.get(k) != x for k, x in expect.items()) or any(
        r["runtime"] != expect for r in data["cases"].values()
    ):
        raise ValueError("policy mismatch")
    summary = audit(load(ROOT / TASKS), data["cases"])
    if summary != data["summary"]:
        raise ValueError("incorrect audit")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--lock", type=Path, default=ROOT / "reports/field-lock.json")
    p.add_argument("--chart", type=Path, default=ROOT / "examples/zurich/field")
    p.add_argument("--result", type=Path)
    a = p.parse_args()
    spec = protocol()
    if a.freeze:
        if (ROOT / "reports/commands/field-survey.json").exists() or a.result or a.lock.exists():
            p.error("the first record is immutable")
        a.lock.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf8")
    recorded = load(a.lock)
    if recorded != spec:
        altered = [k for k, h in recorded["sha256"].items() if spec["sha256"].get(k) != h]
        raise ValueError(f"policy or inputs changed {altered}")
    print(len(spec["sha256"]), "files · sha256", digest(a.lock))
    if a.result:
        print(verify_results(a.chart, a.result))


if __name__ == "__main__":
    main()
