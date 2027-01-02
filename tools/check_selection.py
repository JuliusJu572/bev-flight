"""Recreate the exact input tree used for the earlier model-selection check.

Only the five later extended sources are archived. Every archived file must
match the digest recorded at selection. Scores, splits, training data records,
winning weights and the original selector are read from the live checkout.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from freeze_mesh import digest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/selection-source"
PROTOCOL = ROOT / "reports/mesh-protocol.json"


def main():
    snapshot = json.loads(PROTOCOL.read_text(encoding="utf8"))
    recipes = snapshot["sha256"]
    old = {p.relative_to(ARCHIVE).as_posix() for p in ARCHIVE.rglob("*.py")}
    if len(old) != 5 or any(not k.startswith("src/bevflight/") or k not in recipes for k in old):
        raise ValueError("unexpected archive")
    with TemporaryDirectory() as temp:
        for name, h in recipes.items():
            root = ARCHIVE if name in old else ROOT
            p = (root / name).resolve()
            if not p.is_relative_to(root) or digest(p) != h:
                raise ValueError("wrong selection input " + name)
            f = Path(temp) / name
            f.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, f)
        print(
            len(recipes),
            "verified inputs including",
            len(old),
            "historical source files",
            flush=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/freeze_mesh.py"),
                "--verify",
                "--out",
                str(PROTOCOL),
            ],
            cwd=temp,
            check=True,
        )


if __name__ == "__main__":
    main()
