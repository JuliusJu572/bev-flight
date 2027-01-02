"""Fill missing training coverage through extra autonomous simulation.

Use only fitting tiles. Give both arms identical camera, flight controller,
noise seed, requested altitude above the midpoint terrain, direction, range
and number of stored poses. One arm samples a feasible midpoint uniformly,
one seeks the most under-represented class using *training-map* weak labels.
The aircraft in either case is given only endpoints. Its controller has
neither a chart nor access to the target columns.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from sortie_data import CALIBRATION, DEST, GRID, LENGTHS, ROOT, SENSOR, TILES, digest

from bevflight.collection import Pose, fingerprint, windows
from bevflight.model import Land
from bevflight.report import dumps
from bevflight.vision.city_renderer import load_mesh_tile
from bevflight.vision.urban import Networks
from bevflight.zurich import IDS, INDEX, capture
from bevflight.zurich_flights import Route, fly

ARMS = ("random", "targeted")
SEED = 187369
FILENAME = "bev-flight-autoflight-extra.zip"
DEFAULT = ROOT / "reports/sorties/recovery.json"


def shortage(path):
    with np.load(path, allow_pickle=False) as d:
        y, ix = d["labels"], d["offsets"]
    per = sum(LENGTHS)
    if len(ix) != 1 + len(TILES) * per:
        raise ValueError("expected 19 chronological training flights")
    counts = np.zeros(len(IDS), int)
    for j, key in enumerate(TILES):
        if key not in CALIBRATION:
            counts += np.bincount(y[ix[j * per] : ix[(j + 1) * per]], minlength=len(IDS))
    return Land(int(IDS[np.argmin(counts)])), counts


def endpoints(sc, x, y, dx, dy, z):
    segment = []
    for sign in (-1, 1):
        u, v = x + sign * dx, y + sign * dy
        if (
            not (4 <= u < 196 and 4 <= v < 196)
            or np.max(sc.top[v - 1 : v + 2, u - 1 : u + 2]) + 7 > z
        ):
            return None
        segment.append((*sc.grid.centre(u, v), int(z)))
    return segment


def design(scene, tile, j, rare):
    """Match travel directions exactly within a pair, without flying any candidates."""
    import cv2

    rng = np.random.default_rng(SEED + j)
    height = [45, 75, 95, 65, 110, 55][j % 6]
    speed = [8.0, 12.0, 8.0, 12.0, 8.0, 12.0][j % 6]
    field = (scene.semantic == rare).astype(np.float32)
    if not field.any() or tile in CALIBRATION:
        raise ValueError("missing rare training label")
    # Point selection uses labels only in the targeted collection arm.
    support = cv2.boxFilter(field, -1, (21, 21), normalize=False, borderType=cv2.BORDER_CONSTANT)
    candidates = np.arange(field.size)
    high = np.argsort(-(support.ravel() + rng.uniform(0, 0.01, field.size)))
    directions = [(26, 0), (0, 26), (18, 18), (18, -18)]
    rng.shuffle(directions)
    for dx, dy in directions:
        dx, dy = (dx, dy) if rng.random() < 0.5 else (-dx, -dy)
        choices = {}
        for key, order in (("random", rng.permutation(candidates)), ("targeted", high)):
            for index in order:
                y, x = map(int, divmod(index, 200))
                if key == "targeted" and support[y, x] < 1:
                    break
                z = 5 * round((scene.ground[y, x] + height) / 5)
                if not 10 <= z <= 175:
                    continue
                segment = endpoints(scene, x, y, dx, dy, z)
                if segment is None:
                    continue
                if choices:
                    prev = choices["random"]["route"]
                    if (
                        min(
                            np.linalg.norm(np.subtract(a[:2], b[:2]))
                            for a in segment
                            for b in (prev.start, prev.end)
                        )
                        < 35
                    ):
                        continue
                route = Route(
                    tile,
                    (0, 0, 1000, 1000),
                    *segment,
                    (max(5, z - 10), min(180, z + 20)),
                    speed=speed,
                    timeout=130.0,
                )
                choices[key] = dict(
                    route=route,
                    midpoint=(x, y),
                    seed=SEED + 401 * j,
                    agl_target_m=height,
                    agl_m=round(float(z - scene.ground[y, x]), 2),
                    heading_step=(dx, dy),
                )
                break
        if len(choices) == 2:
            return choices
    raise ValueError("unavailable paired route on " + tile)


def routes(root, labels):
    rare, counts = shortage(labels)
    sets = {}
    for tile in TILES:
        if tile in CALIBRATION:
            continue
        sc = load_mesh_tile(root, tile, render=False)
        if sc.grid != GRID:
            raise ValueError("requires full-size training tiles")
        if (sc.semantic == rare).any():
            sets[tile] = design(sc, tile, len(sets), rare)
    if len(sets) != 6 or rare != Land.FIELD or counts[-1] != 0:
        raise ValueError("expected six eligible tiles and zero sampled sports returns")
    return sets, dict(
        class_order=[Land(i).name for i in IDS],
        initial=counts.tolist(),
        target=rare.name,
        seed=SEED,
        calibration=list(CALIBRATION),
        roles="training geometry chooses endpoints before flight, no route labels at runtime",
    )


def write(zipfile, name, body):
    entry = ZipInfo(name, date_time=(2027, 1, 2, 0, 0, 0))
    entry.compress_type = ZIP_STORED
    entry.external_attr = 0o100644 << 16
    zipfile.writestr(entry, body)


def log(root, net, group, case, name, cache):
    recorded = []

    def observe(scene, state, t, sensor):
        rgb = np.rint(sensor.last_frame[0] * 255)
        recorded.append(Pose(t, state, fingerprint(rgb, sensor.single.returns)))

    route = case["route"]
    seed = case["seed"]
    run = fly(root, net, name, route=route, seed=seed, observer=observe, viewer=False)
    if run.chart_digest or run.corridor_guide is not None:
        raise ValueError("collection cannot use the map prior")
    meta = dict(
        case,
        route=asdict(route),
        arm=group,
        name=name,
        outcome=run.status,
        elapsed_s=run.ticks[-1].time,
        observations=len(recorded),
        replans=max(0, len(run.revisions) - 1),
        track=[
            [round(q.time, 3), *[round(float(a), 3) for a in q.state.position]] for q in recorded
        ],
    )
    items = []
    counts = np.zeros(6, np.int64)
    temp = cache / (name + ".partial")
    with ZipFile(temp, "w") as z:
        for ci, clip in enumerate(windows(recorded)):
            for i, sample in enumerate(clip):
                state = sample.state
                rgb, d, _, x, y, height = capture(
                    run.scene, state, seed + round(sample.time * 1000), surround=False
                )
                if fingerprint(rgb, height) != sample.checksum:
                    raise ValueError(
                        "collected sensors differ from those observed by the controller"
                    )
                # Only after flight, assign the weak targets at the observed returns.
                target = INDEX[run.scene.semantic[y, x]].astype(np.uint8)
                counts += np.bincount(target, minlength=6)
                data = BytesIO()
                np.savez_compressed(
                    data,
                    rgb=rgb,
                    depth=d,
                    x=x.astype(np.int16),
                    y=y.astype(np.int16),
                    height=height,
                    pose=np.array([*state.position, state.yaw, state.pitch, state.roll]),
                    velocity=np.array(state.velocity),
                    target=target,
                )
                key = f"{name}/{ci}-{i}.npz"
                write(z, "auto-clips/" + key, data.getvalue())
                items.append(
                    dict(
                        file=key,
                        tile=route.tile,
                        clip=ci,
                        frame=i,
                        returns=len(x),
                        input_sha256=sample.checksum,
                        time_s=round(sample.time, 6),
                    )
                )
        meta.update(frames=items, counts=counts.tolist())
        write(z, name + ".json", dumps(meta).encode())
    temp.replace(cache / (name + ".zip"))
    return meta


def review(data):
    counts = {k: np.zeros(6, np.int64) for k in ARMS}
    seen = set()
    for tile, pair in data["pairs"].items():
        if tile not in TILES or tile in CALIBRATION or set(pair) != set(ARMS):
            raise ValueError("not a paired training tile")
        a, b = (pair[k] for k in ARMS)
        if (
            any(a[m] != b[m] for m in ("heading_step", "seed", "agl_target_m"))
            or a["route"]["speed"] != b["route"]["speed"]
        ):
            raise ValueError("matched conditions differ")
        for key, run in pair.items():
            if (
                run["arm"] != key
                or run["route"]["tile"] != tile
                or run["name"] != tile + "-" + key
            ):
                raise ValueError("flight identity mismatch")
            for mark in ("start", "end"):
                ident = (tile, *run["route"][mark][:2])
                if ident in seen:
                    raise ValueError("duplicate endpoints")
                seen.add(ident)
            seq = run["frames"]
            if (
                [(s["clip"], s["frame"]) for s in seq]
                != [(c, j) for c, leng in enumerate(LENGTHS) for j in range(leng)]
                or sum(run["counts"]) != sum(q["returns"] for q in seq)
                or np.any(np.diff([q["time_s"] for q in seq]) <= 0)
            ):
                raise ValueError("snapshot count mismatch")
            counts[key] += np.array(run["counts"])
    if len(seen) != 24:
        raise ValueError("expected 12 additional collection flights")
    return {k: v.tolist() for k, v in counts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/urban"))
    p.add_argument("--labels", type=Path, default=DEST / "labels.npz")
    p.add_argument("--out", type=Path, default=Path("runs/tail"))
    p.add_argument("--report", type=Path, default=DEFAULT)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--design", action="store_true")
    a = p.parse_args()
    if a.check:
        d = json.loads(a.report.read_text())
        if review(d) != d["additional"]:
            raise ValueError("wrong additional class counts")
        if (a.out / FILENAME).is_file() and digest(a.out / FILENAME) != d["sha256"]:
            raise ValueError("extra collection archive mismatch")
        print(d["additional"])
        return
    pairs, meta = routes(a.root, a.labels)
    print(meta["target"], meta["initial"], flush=True)
    if a.design:
        for tile, pair in pairs.items():
            print(
                tile, [(k, v["midpoint"], v["heading_step"], v["agl_m"]) for k, v in pair.items()]
            )
        return
    net = Networks(SENSOR)
    a.out.mkdir(exist_ok=True, parents=True)
    a.report.parent.mkdir(exist_ok=True, parents=True)
    records = {}
    temp = a.out / (FILENAME + ".partial")
    with ZipFile(temp, "w") as z:
        for tile, pair in pairs.items():
            records[tile] = {}
            for k in ARMS:
                name = tile + "-" + k
                path = a.out / (name + ".zip")
                if not (a.resume and path.is_file()):
                    log(a.root, net, k, pair[k], name, a.out)
                with ZipFile(path) as src:
                    rec = json.loads(src.read(name + ".json"))
                    if (
                        rec["route"] != json.loads(dumps(asdict(pair[k]["route"])))
                        or rec["seed"] != pair[k]["seed"]
                    ):
                        raise ValueError("stale cache")
                    for file in src.namelist():
                        if file.startswith("auto-clips/"):
                            write(z, file, src.read(file))
                records[tile][k] = rec
                print(name, rec["outcome"], rec["observations"], rec["counts"], flush=True)
        meta["pairs"] = records
        meta["additional"] = review(meta)
        write(z, "collection.json", dumps(meta).encode())
        write(
            z,
            "README.txt",
            b"BEV Flight | Simulated training camera pairs and return labels.\nMaps and imagery \xc2\xa9swisstopo. See DATA.md for conditions.\n",
        )
    temp.replace(a.out / FILENAME)
    meta.update(
        file=FILENAME, sha256=digest(a.out / FILENAME), bytes=(a.out / FILENAME).stat().st_size
    )
    a.report.write_text(dumps(meta) + "\n")
    print(meta["additional"])


if __name__ == "__main__":
    main()
