"""Apply frozen models to the same flight mosaic, perturbations and masks.

Use 'inputs' and 'forecast' first. Those stages have no path to the class
or water annotations. The reference is loaded only by the scoring stage.
The student review reuses all 55 earlier research areas. The separate
transfer study uses three geographically new 4 by 2 kilometre rectangles.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from city_survey import settings
from forecast_alignment import MANIFEST, load_input, predictor
from fused_maps import CHANNELS, DEST, KIT, MASK, OUTPUT, ROOT, VIEW, WIDTH, digest, read
from shore_maps import predictor as shore_predictor
from shore_quality import METHODS
from sweep_inputs import appearance, describe, load_capture
from transfer_area import KEYS, MAPS, REGIONS, REPORT
from transfer_survey import OUT as SURVEYS

from bevflight.report import dumps
from bevflight.vision.alignment import FORMAT, NAMES, AlignedMap, pack_typed
from bevflight.vision.cover import Cover
from bevflight.vision.shore import SPECIALISTS, ShoreMap
from bevflight.vision.survey_student import MODELS, Student, StudentMap
from bevflight.zurich import IDS

INDEX = REPORT / "inputs.json"
DESIGNS = {"review": DEST / "distil", "transfer": REPORT / "forecasts"}
NETS = (*METHODS, *MODELS)


def storage(a):
    return a.storage / ("transfer" if a.split == "transfer" else "alignment")


def folders(split, mode):
    if split == "review":
        return (KIT / "distil" if mode in MODELS else OUTPUT) / mode / "maps"
    return KIT / "transfer24" / mode


def atlas(split, mode):
    cls = StudentMap if mode in MODELS else ShoreMap if mode in SPECIALISTS else AlignedMap
    return cls(folders(split, mode))


def record(path, data, check):
    body = dumps(data) + "\n"
    if check:
        if body != path.read_text():
            raise ValueError("changed report " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)


def prepare(a):
    folder = storage(a)
    source = folder / "survey"
    cover = Cover(MAPS)
    out = folder / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    rows = read(SURVEYS)
    meta = dict(collection=digest(SURVEYS), inputs={})
    if set(rows) != set(KEYS) or set(cover.keys) != set(KEYS):
        raise ValueError("incomplete transfer")
    for k in KEYS:
        info = rows[k]
        image = source / k / "mosaic.jpg"
        ranges = source / k / "returns.npz"
        if digest(image) != info["rgb_sha256"] or digest(ranges) != info["range_sha256"]:
            raise ValueError("unmatched exposure")
        file = out / (k + ".npz")
        entry = dict(
            source="transfer/survey",
            rgb=digest(image),
            returns=digest(ranges),
            fraction=cover.keys[k]["sha256"],
            views=list(VIEW),
            observed=info["observed"],
        )
        if not a.check or a.verify:
            rgb, n, z = load_capture(source, k)
            seen = n > 0
            x = np.zeros((len(VIEW), WIDTH, 200, 200), np.float16)
            x[:, CHANNELS:] = cover.read(k, MASK).transpose(2, 0, 1)
            for j, v in enumerate(VIEW):
                x[j, :CHANNELS] = describe(appearance(rgb, k, v), z, seen)
            if not a.check:
                np.savez(file, x=x, seen=seen)
            before, mask = load_input(folder, k, dict(entry, file=digest(file)))
            np.testing.assert_array_equal(before, x)
            np.testing.assert_array_equal(mask, seen)
        entry["file"] = digest(file)
        meta["inputs"][k] = entry
        print("input", k, entry["observed"], flush=True)
    record(INDEX, meta, a.check)


def decoder(mode):
    if mode in MODELS:
        run = Student(KIT / "distil" / mode)

        def predict(x, rgb, k):
            return np.stack(
                [
                    run(g, appearance(rgb, k, v) if run.rgb else None)
                    for v, g in zip(VIEW, x, strict=True)
                ]
            )

        return run.digest, predict, run.rgb
    file = OUTPUT / mode / "prob.onnx"
    model = read(file.with_name("model.json"))
    if digest(file) != model["onnx_sha256"]:
        raise ValueError("changed decoder")
    engine = shore_predictor(file) if mode in SPECIALISTS else predictor(mode)
    return digest(file), lambda x, rgb, k: engine(x), False


def source(a):
    return INDEX if a.split == "transfer" else MANIFEST


def report(a, mode):
    return DESIGNS[a.split] / (mode + "-outputs.json")


def forecast(a, mode):
    if a.split == "review" and mode not in MODELS:
        raise ValueError("original six models are already evaluated")
    manifest = read(source(a))["inputs"]
    folder = storage(a)
    path = folder / "predicted" / mode
    export = folders(a.split, mode)
    if not a.check:
        path.mkdir(parents=True, exist_ok=True)
        export.mkdir(exist_ok=True, parents=True)
    if not a.check or a.verify:
        signature, run, visual = decoder(mode)
    else:
        signature = digest((KIT / "distil" if mode in MODELS else OUTPUT) / mode / "prob.onnx")
    base = dict(
        format=FORMAT,
        mode=mode,
        class_ids=IDS.tolist(),
        subtypes=list(NAMES),
        view=VIEW[0],
        onnx_sha256=signature,
        source_sha256=digest(source(a)),
        tiles={},
    )
    outputs = read(report(a, mode))["raw"] if a.check else {}
    for i, (k, card) in enumerate(manifest.items(), 1):
        tile = k + ".npz"
        raw = path / tile
        compact = export / tile
        if not a.check or a.verify:
            x, seen = load_input(folder, k, card)
            if visual:
                p = a.storage / card["source"]
                if digest(p / k / "mosaic.jpg") != card["rgb"]:
                    raise ValueError("changed RGB input")
                rgb = load_capture(p, k)[0]
            else:
                rgb = None
            q = run(x, rgb, k)
            if q.shape != (3, 200, 200, 9) or not np.isfinite(q).all():
                raise ValueError("bad posterior")
            packed = pack_typed(q[0, ..., :6], q[0, ..., 6:], seen)
            if a.check:
                if digest(raw) != outputs[k]:
                    raise ValueError("changed tensor")
                with np.load(raw, allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["posterior"], q)
                    np.testing.assert_array_equal(f["seen"], seen)
                with np.load(compact, allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["data"], packed)
            else:
                np.savez(raw, posterior=q, seen=seen)
                np.savez_compressed(compact, data=packed)
                outputs[k] = digest(raw)
        base["tiles"][k] = dict(
            sha256=digest(compact), bytes=compact.stat().st_size, observed=card["observed"]
        )
        if not i % 8 or i == len(manifest):
            print(a.split, mode, i, flush=True)
    record(export / "tiles.json", base, a.check)
    guide = atlas(a.split, mode)
    if guide.meta != base or set(outputs) != set(manifest):
        raise ValueError("mismatched forecast")
    for k, card in manifest.items():
        if int(guide.read(k)[2].sum()) != card["observed"]:
            raise ValueError("different coverage")
    result = dict(
        model=signature,
        metadata=guide.digest,
        raw=outputs,
        bytes=sum(r["bytes"] for r in base["tiles"].values()),
        observed=sum(r["observed"] for r in base["tiles"].values()),
    )
    record(report(a, mode), result, a.check)


def evaluate(a):
    from hydrography import grids as development_labels
    from hydrography import locations
    from score_alignment import CLASS, LABELS, ORDER, collapse, measure, stats
    from shore_quality import mask_scores, merged
    from transfer_reference import grids

    from bevflight.vision.city_renderer import load_mesh_tile

    transfer = a.split == "transfer"
    modes = NETS if transfer else MODELS
    if tuple(modes) != tuple(a.mode):
        raise ValueError("score every arm at once")
    docs = {m: read(report(a, m)) for m in modes}
    manifest = read(source(a))["inputs"]
    maps = {m: atlas(a.split, m) for m in modes}
    if any(
        docs[m]["metadata"] != maps[m].digest or list(docs[m]["raw"]) != list(manifest)
        for m in modes
    ):
        raise ValueError("cannot grade incomplete forecast")
    # No reference is opened until every arm has been written.
    water = grids() if transfer else development_labels()
    areas = {"all": tuple(manifest)}
    if transfer:
        areas.update(REGIONS)
    else:
        regions = locations()
        for name in sorted({regions[k][0] for k in manifest}):
            areas[name] = tuple(k for k in manifest if regions[k][0] == name)
    results, pools = defaultdict(dict), defaultdict(list)
    rows = {}
    total = 0
    for i, (k, spec) in enumerate(manifest.items(), 1):
        root = a.maps if transfer else getattr(a, regions[k][0])
        labels = CLASS[load_mesh_tile(root, k, render=False).semantic]
        sub = water[k]
        if not np.array_equal(sub > 0, labels == 3):
            raise ValueError("mismatched hydrography")
        rows[k] = {}
        _, common = load_input(storage(a), k, spec)
        total += int(common.sum())
        for mode in modes:
            file = storage(a) / "predicted" / mode / (k + ".npz")
            if digest(file) != docs[mode]["raw"][k]:
                raise ValueError("forecast was replaced")
            with np.load(file, allow_pickle=False) as f:
                q, observed = f["posterior"], f["seen"]
            broad, wet, mask = maps[mode].read(k)
            if not np.array_equal(mask, observed) or not np.array_equal(observed, common):
                raise ValueError("visibility differs by model")
            pred = np.argmax(np.concatenate([broad[..., ORDER], wet], axis=-1), axis=-1)
            shape = mask_scores(common & (sub == 3), common & (pred == 7))
            pools[mode].append(shape)
            item = dict(pool=shape["cells"])
            for view, p in zip(VIEW, q, strict=True):
                r = measure(labels[common], sub[common], p, common)
                results[mode, view][k] = r
                item[view] = dict(
                    main=stats(r["main"]["cm"])["miou"],
                    end_to_end=stats(r["end_to_end"]["cm"])["miou"],
                )
            rows[k][mode] = item
        if i % 8 == 0 or i == len(manifest):
            print(a.split, i, k, total, flush=True)
    results_by_area = {
        region: {
            m: {view: collapse([results[m, view][k] for k in keys]) for view in VIEW}
            for m in modes
        }
        for region, keys in areas.items()
    }
    result = dict(
        split=a.split,
        observed=total,
        possible=40000 * len(manifest),
        labels=LABELS,
        summaries=results_by_area,
        tiles=rows,
        pools={m: merged(pools[m]) for m in modes},
        inputs=digest(source(a)),
        predictions={m: digest(report(a, m)) for m in modes},
        areas=areas,
    )
    record(DESIGNS[a.split] / "quality.json", result, a.check)
    for m, row in results_by_area["all"].items():
        print(
            m,
            *[round(row[v]["main"]["miou"], 5) for v in VIEW],
            round(row["clean"]["end_to_end"]["miou"], 5),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument("--split", choices=DESIGNS, required=True)
    p.add_argument("--maps", type=Path, default=ROOT / "runs/transfer24")
    p.add_argument("--mode", nargs="+", choices=NETS)
    p.add_argument("--stage", choices=("inputs", "forecast", "score"), required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    a.mode = a.mode or (NETS if a.split == "transfer" else MODELS)
    if a.split == "transfer":
        from transfer_lock import frozen

        frozen()
    if a.stage == "inputs":
        if a.split != "transfer":
            p.error("use fused_maps.py for the existing development areas")
        prepare(a)
    if a.stage == "forecast":
        for m in a.mode:
            forecast(a, m)
    if a.stage == "score":
        evaluate(a)
