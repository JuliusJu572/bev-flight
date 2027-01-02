"""Locate the source logs for verify_replays.mjs. Paths stay local to the build."""

import argparse
import json
from pathlib import Path

from build_changes import STORIES
from speed_study import GROUPS, SPEEDS


def index(a):
    files = {}
    for path in sorted(a.gallery.glob("*.json")):
        data = json.loads(path.read_text())
        variants = list(data["variants"])
        files[path.stem] = [path.parent / f"{path.stem}-{v}.json.gz" for v in variants]
    for name in GROUPS:
        files["speed-" + name] = [a.speeds / f"{name}-{int(v)}-main.json.gz" for v in SPEEDS]
    for name, key, kind, _ in STORIES:
        folder = {
            "connected": [a.bend_guide / "cells", a.bend_guide / "connected"],
            "approach": [a.previous_speed, a.speeds],
            "corridor": [a.onboard, a.district],
            "survey": [a.field, a.active / "field"],
        }[kind]
        files["pair-" + name] = [p / f"{key}.json.gz" for p in folder]
    sets = dict(
        d=a.district,
        c=a.development,
        t=a.transfer,
        f=a.field,
        n=a.active / "north",
        s=a.active / "south",
        w=a.active / "west",
    )
    for p, root in sets.items():
        for path in sorted(root.glob("*.json.gz")):
            files[f"trial-{p}-{path.name[:-8]}"] = [path]
    return {k + ".bev": [str(p) for p in v] for k, v in files.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "gallery",
        "bend-guide",
        "speeds",
        "previous-speed",
        "onboard",
        "district",
        "field",
        "active",
        "development",
        "transfer",
        "out",
    ):
        p.add_argument("--" + arg, required=True, type=Path)
    a = p.parse_args()
    files = index(a)
    if any(not Path(path).is_file() for variants in files.values() for path in variants):
        raise ValueError("incomplete cache")
    a.out.write_text(json.dumps(files) + "\n")
    print(len(files), "recordings")
