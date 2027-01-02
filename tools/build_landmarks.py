"""Publish matched detector frames and the cell evidence actually used in flight.

One small index loads immediately, with static JavaScript per survey for
offline viewing. The map is a display layer and enters only in the browser.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from bevflight.instructions import BOX_WORDS
from bevflight.model import Land

ROOT = Path(__file__).resolve().parents[1]


def extract(cache, key, request):
    with gzip.open(cache / (key + ".json.gz"), "rt") as f:
        run = json.load(f)
    record = json.loads((cache / (key + ".json")).read_text())
    survey = run["survey"]
    if (
        run["scene"] != key
        or record["request"] != request
        or len(survey) != record["box_frames"]
        or not record["runtime"]["mode"].startswith("require")
    ):
        raise ValueError("missing or incompatible box evidence")
    ticks = np.array(run["ticks"])[:, :6]
    legs = record["legs"]
    cue = legs[0]["landmark"] if legs else None
    when = legs[0]["time"] if legs else None
    if len(survey) == 0 or (cue and (survey[-1]["time"] != when or cue["peak_box"] < 0.015)):
        raise ValueError("missing trigger or projected detection")
    best = None
    # A detector query also runs on positions too close to the last vote.
    # Reconstruct the exact admission rule before comparing the peak. A
    # high score on a skipped view cannot count toward corroboration.
    last = None
    for k, frame in enumerate(survey):
        t = frame["time"]
        if abs(ticks[round(t * 10), 0] - t) > 0.001 or not base64.b64decode(
            frame["photo"]
        ).startswith(b"\xff\xd8"):
            raise ValueError("frame alignment")
        pos = ticks[round(t * 10), 1:3]
        spacing = np.inf if last is None else np.linalg.norm(pos - last[1])
        if np.isclose(spacing, 3.0, atol=0.0002, rtol=0):
            raise ValueError(f"{key} requires unrounded pose evidence at the 3 m boundary")
        frame["voted"] = bool(last is None or t - last[0] > 5.0 or spacing >= 3.0)
        if frame["voted"]:
            last = t, pos
        for hit in frame["cells"]:
            if len(hit) != 9:
                raise ValueError("projected evidence schema")
            x, y, _, u, v, score, _, _, _ = hit
            if not any(
                left - 0.001 <= u < right + 0.001 and top - 0.001 <= v < bottom + 0.001
                for _, left, top, right, bottom in frame["boxes"]
            ):
                raise ValueError("pixel outside reported boxes")
            if (
                frame["voted"]
                and cue
                and [x, y] == cue["point"][:2]
                and 0 <= when - t <= 5.0
                and (not best or best[0] < score)
            ):
                best = score, k
    if cue and (not best or abs(best[0] - cue["peak_box"]) > 0.00011):
        raise ValueError(f"{key} peak projection is not reproducible from the images")
    indices = np.unique(np.r_[np.arange(0, len(ticks), 5), len(ticks) - 1])
    name = record["order"]["cue"]
    item = dict(
        key=key,
        tile=request["tile"],
        title=run["display_title"],
        kind=name,
        speed=request["speed"],
        trigger=when,
        n=len(survey),
        best=best[1] if best else None,
        words=BOX_WORDS[Land[name.upper()]],
        passed=record["followed"],
        status=record["status"],
        gap=record["reference_distance_m"],
        safe=bool(record["flight"]["safe"]),
        time=record["flight"]["time_s"],
        recognized=bool(cue),
        distance=record["flight"]["distance_m"],
        replans=record["flight"]["replans"],
    )
    body = dict(views=survey, path=ticks[indices].round(4).tolist(), legs=legs, cue=cue)
    return item, body


def write(path, name, content):
    path.write_text(
        name
        + "="
        + json.dumps(content, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + ";\n",
        encoding="utf8",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "docs")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    tasks = json.loads((ROOT / "reports/command-tasks.json").read_text())
    folder = a.out / "boxes"
    folder.mkdir(exist_ok=True, parents=True)
    index = {}
    for k, r in tasks.items():
        if k.split("-")[0] not in ("tree", "building", "sequence"):
            continue
        if a.only and k not in a.only:
            continue
        item, body = extract(a.cache, k, r)
        index[k] = item
        write(folder / (k + ".js"), "window.BOX_SURVEYS[" + json.dumps(k) + "]", body)
    if not a.only and len(index) != 24:
        raise ValueError("missing flights")
    write(a.out / "landmark-data.js", "window.BOX_INDEX", index)
    print(
        len(index), sum(r["passed"] for r in index.values()), sum(r["n"] for r in index.values())
    )


if __name__ == "__main__":
    main()
