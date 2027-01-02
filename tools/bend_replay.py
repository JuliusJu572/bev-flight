"""Re-fly the common compact-model miss for a paired 3-D replay."""

from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path

from score_bends import chord_share
from score_release import inputs, inventory
from score_zurich import score
from strict_pack import CAP, ROOT, read

from bevflight.governor import fly_limited
from bevflight.report import dumps, payload
from bevflight.route_io import write_route
from bevflight.vision.deployment import Pack
from bevflight.vision.fusion import Fusion

KEY = "bend-1-glare"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("runs/bend-guide"))
    p.add_argument("--root", type=Path, default=ROOT / "examples/zurich")
    a = p.parse_args()
    log = read(ROOT / "reports/fusion/capped/fp8fit/paired.json")
    folder, head, files = inputs(a.root, "fp8fit")
    if files != log["settings"]["files"]:
        raise ValueError("unmatched compact weights")
    model = Fusion(Pack(folder, "portable", reuse_scan=True), head, fast_texture=True)
    name, group, route, launch, noise, seed, variant = inventory()[KEY]
    write_route(ROOT / "examples/missions/bend-glare.json", route, launch)
    start = None
    for title in ("cells", "connected"):
        local = title == "connected"
        expected = log["rows"][KEY + ("-guided" if local else "")]
        run = fly_limited(
            a.root,
            model,
            name,
            variant,
            route=route,
            launch=launch,
            seed=seed,
            perturb=noise,
            viewer=True,
            ceiling=CAP,
            corridor_guide=local,
        )
        measured = score(run, group, route)
        measured.update(variant="rules", chord_share=chord_share(a.root, route))
        for key, value in measured.items():
            if value != expected[key]:
                raise ValueError(f"rerun changed {key} for {title}")
        if run.chart_digest or not expected["safe"] or expected["local"] != local:
            raise ValueError("invalid comparison")
        z = payload(run, title)
        desc = dict(
            route=z["grid"],
            rules=z["rules"],
            limits=z["limits"],
            state=z["ticks"][0][:8],
            start=z["start"],
            goal=z["goal"],
            seed=seed,
            perturb=noise,
            files=files,
        )
        match = hashlib.sha256(dumps(desc, compact=True).encode()).hexdigest()
        if start and start != match:
            raise ValueError("launch or mission changed")
        start = match
        dest = a.cache / title
        dest.mkdir(exist_ok=True, parents=True)
        (dest / (KEY + ".json")).write_text(dumps(dict(expected, task_sha=match)) + "\n")
        blob = gzip.compress(dumps(z, compact=True).encode(), compresslevel=4, mtime=0)
        (dest / (KEY + ".json.gz")).write_bytes(blob)
        print(title, expected["within_20m_water"], expected["time_s"], match[:12], flush=True)


if __name__ == "__main__":
    main()
