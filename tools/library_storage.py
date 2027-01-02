"""Keep optional historic replays next to the release textures.

GitHub Pages serves the article and the primary demos locally. Its secondary
raw data files are identical to the ones restored under docs/demos in the
offline viewer archive. Verify every byte against the existing digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
SECONDARY = re.compile(r"trial-(?:[ctfnsw]|d-across(?:_blocked)?)-[a-z0-9_-]+\.bev")


def location(site, name):
    leaf = "trial-" + name + ".bev"
    if not re.fullmatch(r"trial-[a-z0-9_-]+\.bev", leaf):
        raise ValueError("unexpected replay name")
    if SECONDARY.fullmatch(leaf) and site.resolve() == SITE:
        return ROOT / "recordings" / leaf
    return site / "demos" / leaf


def files(site):
    paths = [site / "demos"]
    if site.resolve() == SITE:
        paths.append(ROOT / "recordings")
    all_paths = [p for folder in paths for p in folder.glob("trial-*.bev")]
    index = {f.stem.removeprefix("trial-") for f in all_paths}
    if len(index) != len(all_paths):
        raise ValueError("duplicate binary")
    return index


def split(check=False):
    catalog = json.loads(
        (SITE / "district-data.js")
        .read_text()
        .removeprefix("window.DISTRICTS=")
        .strip()
        .removesuffix(";")
    )["items"]
    if not check:
        (ROOT / "recordings").mkdir(exist_ok=True)
    moved = {}
    for name, row in catalog.items():
        path = location(SITE, name)
        standard = SITE / "demos" / path.name
        if not check and path != standard and standard.is_file():
            if hashlib.sha256(standard.read_bytes()).hexdigest() != row["digest"] or path.exists():
                raise ValueError("refuse to replace existing file " + name)
            standard.rename(path)
        if (
            path.stat().st_size != row["bytes"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["digest"]
        ):
            raise ValueError("different playback data " + name)
        if path != standard:
            moved[path.name] = row["digest"]
    if set(catalog) != files(SITE) or len(moved) != 312:
        raise ValueError("unexpected roster")
    ledger = SITE / "demos/recordings.json"
    body = json.dumps(moved, sort_keys=True, indent=2) + "\n"
    if not check:
        ledger.write_text(body)
    if ledger.read_text() != body:
        raise ValueError("changed playback index")
    print(len(catalog), len(moved), sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    split(p.parse_args().check)
