"""An exploratory detector check on five development surveys, separate from the mission score."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from score_zurich import score

from bevflight.gallery import GALLERY
from bevflight.vision.grounding import KEYS, ClipRanker, TextGate, target
from bevflight.vision.runtime import setup, used_mib
from bevflight.zurich_cli import load_profile, options
from bevflight.zurich_flights import fly

REQUESTS = (
    ("zurich", "飞到红土网球场", True),
    ("stadium", "寻找带跑道的体育场", True),
    ("negative", "find clay tennis courts", False),
    ("missing", "红土网球场", False),
    ("empty", "athletics stadium", False),
    ("zurich", "环形跑道体育场", False),
    ("stadium", "red clay tennis courts", False),
)


def evaluate(a):
    net = load_profile(a)
    detector = setup(a.detector_device, memory_gib=a.memory_gib, threads=1)
    rank = ClipRanker(a.checkpoint, device=detector)
    report = []
    for name, request, present in REQUESTS:
        key = target(request)
        gate = TextGate(key, rank)
        route = replace(GALLERY[name], query=key)
        result = fly(a.root, net, name, route=route, grounder=gate, viewer=False)
        metrics = score(result, "search" if present else "absent", route)
        events = result.search.events
        votes = [r for r in events if r["det"]]
        first = next((r["time"] for r in events if r["locked"]), None)
        row = dict(
            request=request,
            requested_key=KEYS.index(key),
            present=present,
            frames=len(gate.records),
            accepted=sum(r["accepted"] for r in gate.records),
            localised=len(votes),
            locked=result.search.locked,
            lock_s=first,
            confirmed_goal=list(result.search.goal) if result.search.locked else None,
            **metrics,
        )
        report.append(row)
        print(
            name,
            request,
            row["status"],
            "lock",
            first,
            "pass",
            row["pass_mission"],
            row["target_error_m"],
            flush=True,
        )
    return dict(
        profile=a.profile,
        sensor=net.device,
        detector=detector,
        threshold=0.35,
        sampled_driver_mib=used_mib(detector),
        checks=report,
        passed=sum(r["pass_mission"] and r["safe"] for r in report),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--detector-device", default="cpu", choices=("cpu", "mps", "cuda", "auto"))
    p.add_argument("--out", type=Path, default=Path("runs/grounding-check.json"))
    a = p.parse_args()
    result = evaluate(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
