"""Recheck the public road example from complete flight tracks and a separate label layer."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np
from build_course import EXHIBIT, FILES, PUBLIC
from build_gallery import web_previews
from detour_evidence import copy
from extended_audit import recompute
from extended_trial import ROOT, STATE, fingerprint
from fused_maps import digest, read
from link_study import LOCK, assess
from occlusion_evidence import CSV, verify_releases
from passage_study import LOCK as ORIGINAL
from transfer_alignment import record
from transfer_flights import check_grants, check_telemetry

from bevflight.report import write_player

KEY = "road-24"
TILE = "2687-1250"
DEST = PUBLIC / "road-link"
MAP = ROOT / "examples/east"
POLICIES = {"link": LOCK, "passage": ORIGINAL}


def verify_tile():
    required = {
        k: h
        for k, h in read(ROOT / "reports/east-tiles.json")["sha256"].items()
        if k.startswith(TILE + "/")
    }
    if len(required) < 9 or "swisstopo" not in (MAP / "CREDITS.txt").read_text():
        raise ValueError("missing tile or attribution")
    for name, h in required.items():
        if digest(MAP / name) != h:
            raise ValueError("different source tile")
    return required


def evaluate(a):
    entries = verify_tile()
    spec = read(PUBLIC.parent / "tasks.json")["tasks"][KEY]
    if not a.check:
        copy(a.source / "request.json", DEST / "request.json")
    req = read(DEST / "request.json")
    if req["case"] != "review/" + KEY or any(
        req[k] != spec[k] for k in ("task", "perturb", "seed")
    ):
        raise ValueError("different assignment")
    cases = {}
    logs = {}
    for name, lock in POLICIES.items():
        path = DEST / (name + ".npz")
        manifest = path.with_suffix(".json")
        folder = DEST / name
        if not a.check:
            full = a.storage / "extended/tracks" / name / KEY
            copy(full.with_suffix(".npz"), path)
            copy(full.with_suffix(".json"), manifest)
            for fn in (*FILES, "permissions.json"):
                copy(a.source / ("" if name == "link" else name) / fn, folder / fn)
        trial = read(manifest)
        logs[name] = trial
        if trial["task_sha"] != fingerprint(spec) or trial["stamp"] != digest(lock):
            raise ValueError("wrong controller")
        check_telemetry(path, trial)
        check_grants(trial)
        checked = recompute(MAP, spec, trial, path)
        if not checked.get("lateral_interval") or not trial["safe"] or checked["geofence_touches"]:
            raise ValueError("missing audit or unsafe path")
        published = read(folder / "permissions.json")
        if (
            published["orders"] != trial["orders"]
            or not published["prior"]
            or not published["survey"]
        ):
            raise ValueError("different course or map sources")
        with np.load(path, allow_pickle=False) as data:
            actual = np.loadtxt(folder / "flight.csv", delimiter=",", skiprows=1)
            if not np.array_equal(actual[:, CSV], data["state"]):
                raise ValueError("different telemetry")
            length = float(np.linalg.norm(np.diff(data["state"][:, 1:4], axis=0), axis=1).sum())
        if abs(trial["distance_m"] - length) > 1e-6:
            raise ValueError("different total distance")
        ticks = verify_releases(folder, published)
        away = [length * (1.0 - d) for d in reversed(checked["lateral_interval"])]
        keep = (
            "status",
            "safe",
            "time_s",
            "distance_m",
            "peak_jerk_mps3",
            "horizontal_peak_mps",
            "cruise_std_mps",
            "yaw_travel_deg",
            "yaw_reversals_10deg",
            "speed_reversals",
            "replans",
            "seam_max_jump",
            "within_10m_corridor",
            "trace_sha256",
            "pass_mission",
        )
        cases[name] = dict(
            {k: trial[k] for k in keep},
            permission=ticks,
            checks=checked,
            outside_m=away,
            source=digest(manifest),
            hashes={file: digest(folder / file) for file in (*FILES, "permissions.json")},
        )
    before, after = logs["passage"], logs["link"]
    if (
        before["chart"] != after["chart"]
        or before["readings_bytes"] != after["readings_bytes"]
        or not after["chart"]
    ):
        raise ValueError("different prior survey")
    if assess(after) != (1, 1):
        raise ValueError("missing route review")
    return dict(
        task=spec,
        maps=entries,
        columns=STATE,
        rows=cases,
        decision=after["orders"][0]["support_review"],
        chart=after["chart"],
        scope="One development example. The 10 m preference is distinct from the unchanged score requiring 80 percent of distance within 20 m.",
    )


def replay(a, policies=POLICIES, dest=DEST, filename="road.html"):
    html = (a.source / "replay.html").read_text()
    raw = json.loads(html.rsplit("\nstartReplay(", 1)[1].split(").catch(e=>", 1)[0])
    runs = json.loads(gzip.decompress(base64.b64decode(raw)))["runs"]
    if [x["id"] for x in runs] != list(policies):
        raise ValueError("unexpected comparison")
    for run in runs:
        folder = dest / run["id"]
        for f in (*FILES, "permissions.json"):
            if digest(a.source / ("" if run["id"] == runs[0]["id"] else run["id"]) / f) != digest(
                folder / f
            ):
                raise ValueError("inconsistent files")
        if run["releases"] != read(folder / "permissions.json")["releases"]:
            raise ValueError("inconsistent permissions")
    with tempfile.TemporaryDirectory() as tmp:
        for dst, items in [
            (EXHIBIT / filename, [web_previews(r) for r in runs]),
            (a.standalone, runs),
        ]:
            if dst is None:
                continue
            src = Path(tmp) / dst.name
            write_player(src, items, "zh")
            if a.check:
                if digest(src) != digest(dst):
                    raise ValueError("stale page")
            else:
                copy(src, dst)
            print(dst.name, round(dst.stat().st_size / 2**20, 2), "MiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("storage", "source", "standalone"):
        p.add_argument("--" + item, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check and not (a.storage and a.source):
        p.error("need --storage and --source")
    data = evaluate(a)
    record(PUBLIC / "road-link.json", data, a.check)
    for k, v in data["rows"].items():
        print(
            k, v["time_s"], v["outside_m"], v["checks"]["snapped"], v["checks"]["lateral_interval"]
        )
    if a.source:
        replay(a)
