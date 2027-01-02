"""Download or verify one published Zürich panel at a time, without a GIS stack.

Run from an unpacked BEV Flight checkout. A local ZIP directory also works,
including offline. The five core examples are already in examples/zurich.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REPORTS = Path(__file__).resolve().parents[1] / "reports"
BASE = "https://github.com/JuliusJu572/bev-flight/releases/download/v0.2.0/"
PANELS = dict(
    urban="42",
    field="8",
    outer="outer",
    valley="valley",
    east="east",
    transfer24="transfer24",
    basins8="basins8",
)
COUNTS = {"urban": 42, "transfer24": 24}
BLOCK = 1024 * 1024


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda: stream.read(BLOCK), b""):
            h.update(part)
    return h.hexdigest()


def inventory():
    known = set()
    result = {}
    for tag in PANELS:
        record = read(REPORTS / (tag + "-tiles.json"))
        keys = [v for entries in record["split"].values() for v in entries]
        if set(keys) & known or len(set(keys)) != len(keys) or len(keys) != COUNTS.get(tag, 8):
            raise ValueError("geographic panels overlap")
        known.update(keys)
        result[tag] = record
    return result


def verify(root, expected):
    if read(root / "manifest.json") != expected or not (root / "CREDITS.txt").is_file():
        raise ValueError("unrecognised directory " + str(root))
    for file, checksum in expected["sha256"].items():
        path = (root / file).resolve()
        if (
            not path.is_relative_to(root.resolve())
            or not path.is_file()
            or digest(path) != checksum
        ):
            raise ValueError("content mismatch: " + file)
    return len(expected["sha256"])


def inspect(z, tag, meta):
    expected = {tag + "/" + n for n in [*meta["sha256"], "manifest.json", "CREDITS.txt"]}
    if set(z.namelist()) != expected or len(z.namelist()) != len(expected):
        raise ValueError("different ZIP inventory")
    total = 0
    for item in z.infolist():
        k = PurePosixPath(item.filename)
        if k.is_absolute() or ".." in k.parts or "\\" in item.filename or item.is_dir():
            raise ValueError("invalid archive name")
        total += item.file_size
    if json.loads(z.read(tag + "/manifest.json")) != meta:
        raise ValueError("different release inventory")
    return total


def describe(folder, tag, meta):
    path = folder / f"bev-flight-zurich-{PANELS[tag]}.zip"
    with ZipFile(path) as z:
        uncompressed = inspect(z, tag, meta)
    return dict(
        name=path.name, bytes=path.stat().st_size, unpacked=uncompressed, sha256=digest(path)
    )


def fetch(path, entry):
    url = BASE + entry["name"]
    with urllib.request.urlopen(url, timeout=90) as src, path.open("xb") as out:
        seen = 0
        for piece in iter(lambda: src.read(BLOCK), b""):
            seen += len(piece)
            if seen > entry["bytes"]:
                raise ValueError("unexpectedly large response")
            out.write(piece)


def install(dst, tag, entry, meta, folder=None, *, check=False):
    target = dst / tag
    if target.exists() or target.is_symlink() or check:
        # Avoid overlaying a home-built map, even if it only has one tile.
        if target.is_symlink() or not target.is_dir():
            raise ValueError("need a real directory at " + str(target))
        return verify(target, meta)
    dst.mkdir(exist_ok=True, parents=True)
    size = entry["unpacked"] + (entry["bytes"] if folder is None else 0)
    if shutil.disk_usage(dst).free < size + 32 * BLOCK:
        raise OSError("insufficient space for " + tag)
    with tempfile.TemporaryDirectory(dir=dst, prefix=".zurich-") as cache:
        base = Path(cache)
        if entry["name"] != f"bev-flight-zurich-{PANELS[tag]}.zip":
            raise ValueError("archive name mismatch")
        path = (base if folder is None else folder) / entry["name"]
        if folder is None:
            fetch(path, entry)
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError("archive digest mismatch: " + str(path))
        with ZipFile(path) as z:
            if inspect(z, tag, meta) != entry["unpacked"]:
                raise ValueError("different extracted size")
            for item in z.infolist():
                to = base / item.filename
                to.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, to.open("xb") as out:
                    shutil.copyfileobj(src, out, BLOCK)
        count = verify(base / tag, meta)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        (base / tag).rename(target)
        return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--areas", choices=[*PANELS, "all"], nargs="+", default=["urban"])
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--archives", type=Path, help="directory of ZIPs instead of the network")
    p.add_argument(
        "--make-index", type=Path, help="release preparation only, write digests of local ZIPs"
    )
    flags = p.add_mutually_exclusive_group()
    flags.add_argument(
        "--check", action="store_true", help="verify already extracted files offline"
    )
    flags.add_argument("--list", action="store_true", help="show sizes without downloading")
    a = p.parse_args()
    panels = inventory()
    if a.make_index:
        if not a.archives:
            p.error("--make-index requires --archives")
        index = {k: describe(a.archives, k, v) for k, v in panels.items()}
        a.make_index.write_text(json.dumps(index, indent=2) + "\n", encoding="utf8")
        return
    index = read(REPORTS / "archives.json")
    keys = list(PANELS) if "all" in a.areas else list(dict.fromkeys(a.areas))
    for tag in keys:
        r = index[tag]
        print(
            tag,
            f"{r['bytes'] / 2**20:.1f} MiB zip, {r['unpacked'] / 2**20:.1f} MiB extracted",
            flush=True,
        )
        if not a.list:
            n = install(a.out, tag, r, panels[tag], a.archives, check=a.check)
            print(a.out / tag, n, "verified files · ©swisstopo", flush=True)


if __name__ == "__main__":
    main()
