"""Select and fingerprint the deployment model before the second geographic check."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from check_zurich import perception

CANDIDATES = {"compact": "compact", "small": "adapted", "base": "base", "large": "large"}


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def select():
    protocol = Path("reports/urban-protocol-extended.json")
    spec = json.loads(protocol.read_text())
    candidates = {}
    files = [
        protocol,
        Path("reports/urban-tiles.json"),
        *[
            Path("src/bevflight") / name
            for name in ("zurich.py", "zurich_splits.py", "city_material.glsl")
        ],
        *[
            Path("src/bevflight/vision") / (name + ".py")
            for name in (
                "city_renderer",
                "context",
                "range_model",
                "scan",
                "temporal_columns",
                "transfer",
                "urban",
                "urban_features",
                "urban_model",
            )
        ],
        *[
            Path("tools") / (name + ".py")
            for name in (
                "check_zurich",
                "evaluate_context",
                "evaluate_urban",
                "freeze_mesh",
            )
        ],
    ]
    for key in CANDIDATES:
        path = Path(f"reports/urban-city-{key}.json")
        data = json.loads(path.read_text())
        if (
            data["seed"] != 6842
            or data["clips_per_tile"] != 16
            or data["pairs_per_condition"] != 400
            or data["cameras"] != 5
            or not data["mesh"]
            or not data["rotate"]
            or data["temporal_residual"]
            or list(data["by_tile"]) != spec["development"]
        ):
            raise ValueError(f"{key} development protocol differs")
        checks = perception(data)
        candidates[key] = {
            "qualifies": all(all(v.values()) for v in checks.values()),
            "min_five_miou": min(data[c]["five"]["miou"] for c in checks),
        }
        files.append(path)
    winner = max(
        (k for k, v in candidates.items() if v["qualifies"]),
        key=lambda k: candidates[k]["min_five_miou"],
    )
    for folder in ("mesh", CANDIDATES[winner]):
        files += sorted((Path("examples/zurich") / folder).glob("*.safetensors"))
    return dict(
        selection=spec["criteria"],
        candidates=candidates,
        selected=winner,
        development=spec["development"],
        second_holdout=spec["second_holdout"],
        rule=spec["rule"],
        renderer="surveyed LoD2 walls and roofs, 0.5 m photos, 4 m terrain mesh, clipped 5 m column bounds",
        sha256={str(k): digest(k) for k in files},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/mesh-protocol.json"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    snapshot = select()
    if a.verify:
        record = json.loads(a.out.read_text())
        record.pop("declared_utc")
        if snapshot != record:
            raise ValueError("changed input, model or development score")
    else:
        a.out.parent.mkdir(exist_ok=True, parents=True)
        with a.out.open("x") as f:
            json.dump(
                dict(declared_utc=datetime.now(timezone.utc).isoformat(), **snapshot), f, indent=2
            )
            print(file=f)
    print(snapshot["selected"])


if __name__ == "__main__":
    main()
