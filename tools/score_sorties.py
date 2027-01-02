"""Does the acquisition choice generalise beyond the training geography?

Four readouts inspect the same Lite posteriors and texture samples. Match
both the sensor input and base output hashes to the 1,344-pose panel.
No calibration or collection tile may enter the evaluation sample.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import temporal_study as panel
from collect_tail import DEFAULT, review
from evaluate_urban import class_iou
from sortie_data import DEST, ROOT, TILES, digest

from bevflight.vision.fusion import CHANNELS, SIDE, Fusion, appearance, features
from bevflight.vision.urban import History, Networks
from bevflight.vision.urban_features import probabilities

BASE = ROOT / "reports/fusion/strips/lite.json"
OUTPUT = ROOT / "reports/sorties"
KEYS = ("original", "augmented", "random", "targeted")
PAIRS = (
    ("augmented", "original"),
    ("random", "augmented"),
    ("targeted", "random"),
    ("targeted", "lite"),
)


def read(path):
    return json.loads(path.read_text())


def receipt(folder):
    training = read(folder / "training.json")
    data = read(DEFAULT)
    if review(data) != data["additional"] or set(panel.TILES) & set(TILES):
        raise ValueError("changed collection split")
    if (
        training["supplement"]["sha256"] != data["sha256"]
        or training["views"]["labels_sha256"] != digest(folder / "labels.npz")
        or training["counts"] != data["initial"]
        or training["fit"] != 240
        or training["calibration"] != 45
        or set(training["arms"]) != set(KEYS)
    ):
        raise ValueError("inconsistent training inputs")
    proof = {}
    for name in KEYS:
        d = training["arms"][name]
        eh = d["export"]
        path = folder / (name + ".onnx")
        if (
            digest(path) != eh["sha256"]
            or path.stat().st_size != eh["bytes"]
            or digest(path.with_suffix(".safetensors")) != eh["checkpoint_sha256"]
            or eh["labels_changed"] > eh["labels_checked"] * 1e-4
            or eh["max_abs"] > 0.001
            or d["selected"] != 1 + int(np.argmax([s["score"] for s in d["curve"]]))
            or d["poses"] != (240 if name in KEYS[:2] else 330)
        ):
            raise ValueError("model, calibration or export mismatch")
        proof[name] = eh["sha256"]
    for a, b in (KEYS[:2], KEYS[2:]):
        for key in ("start_sha256", "order_sha256", "updates", "weight", "parameters", "poses"):
            if training["arms"][a][key] != training["arms"][b][key]:
                raise ValueError("unpaired fitting procedure")
    return proof


def describe(cm):
    iou = class_iou(cm)
    return dict(
        updates=int(cm.sum()),
        miou=float(np.nanmean(iou)),
        iou=[float(x) if np.isfinite(x) else None for x in iou],
        confusion=cm.tolist(),
    )


class Readouts:
    def __init__(self, folder, base, native):
        self.models = {k: Fusion(base, folder / (k + ".onnx")) for k in KEYS}
        self.histories = {}
        self.cm = {}
        self.native = native
        self.calls = 0
        self.verified = 0

    def predictions(self, condition, grid, state, images, last, reference):
        t, sample = last
        if t == 0:
            self.histories[condition] = History(5)
        h = self.histories[condition]
        y, x = np.divmod(sample.cells, grid.width)
        tex = appearance(grid, state, images, x, y, sample.returns, native=self.native)
        estimate = h.add(t, replace(sample, appearance=tex))
        if not (
            np.array_equal(estimate.probs, reference.probs)
            and np.array_equal(estimate.mean, reference.mean)
            and np.array_equal(estimate.ceiling, reference.ceiling)
        ):
            raise ValueError("base measurement mismatch")
        values, (v, u) = features(grid, state, estimate, h)
        tensor = np.zeros((1, CHANNELS, SIDE, SIDE), np.float32)
        tensor[0][:, v, u] = values.T
        result = {}
        for name, net in self.models.items():
            (logits,) = net.head.run(None, {"features": tensor})
            pred = probabilities(logits)[0][:, v, u].T
            if self.calls % 89 == 0:
                full = net.correct(grid, state, estimate, h)
                if not np.array_equal(full.probs, pred):
                    raise ValueError("shared-feature path differs from released runtime")
                self.verified += 1
            result[name] = pred.argmax(1)
        self.calls += 1
        return result

    def __call__(self, tile, condition, grid, state, images, last, reference, truth):
        # Finish inference before reading the weak targets.
        preds = self.predictions(condition, grid, state, images, last, reference)
        for name, pred in preds.items():
            key = (name, condition, tile)
            cm = self.cm.setdefault(key, np.zeros((6, 6), np.int64))
            cm += np.bincount(truth.astype(int) * 6 + pred, minlength=36).reshape(6, 6)

    def report(self):
        return {
            k: {
                s: {"strata": {t: {"five": describe(self.cm[(k, s, t)])} for t in panel.TILES}}
                for s in panel.LIGHT
            }
            for k in KEYS
        }


def compare(res, base):
    panel.validate(base)
    if (
        res["input_sha256"] != base["input_sha256"]
        or res["lite_sha256"] != base["output_sha256"]
        or res["calls"] != panel.POSES * 2
        or res["verified"] < 120
        or set(res["models"]) != set(KEYS)
    ):
        raise ValueError("missing readings or different reference")
    scores = {k: {} for k in ("lite", *KEYS)}
    sources = {"lite": base, **res["models"]}
    for key, run in sources.items():
        for light in panel.LIGHT:
            observed = run[light]["strata"]
            cm = np.zeros((6, 6), np.int64)
            for tile in panel.TILES:
                part = observed[tile]["five"]
                x = np.array(part["confusion"])
                expected = np.array(base[light]["strata"][tile]["five"]["confusion"])
                if (
                    x.shape != (6, 6)
                    or x.dtype.kind not in "iu"
                    or (x < 0).any()
                    or not np.array_equal(x.sum(1), expected.sum(1))
                    or (key != "lite" and part != describe(x))
                ):
                    raise ValueError("different scoring support")
                cm += x
            scores[key][light] = describe(cm)
    pairs = {}
    for name, other in PAIRS:
        pairs[name + "_minus_" + other] = {
            s: panel.interval(
                dict(sources[name][s], five=scores[name][s]),
                "five",
                dict(sources[other][s], five=scores[other][s]),
                "five",
            )
            for s in panel.LIGHT
        }
    return dict(scores=scores, comparisons=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=DEST)
    p.add_argument("--reserve", type=Path, default=Path("runs/urban"))
    p.add_argument("--field", type=Path, default=Path("runs/field"))
    p.add_argument("--out", type=Path, default=OUTPUT / "transfer.json")
    p.add_argument("--native", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    weights = receipt(a.models)
    previous = read(BASE)
    if a.check:
        data = read(a.out)
        if weights != data["weights"] or data["summary"] != compare(data, previous):
            raise ValueError("stale scores")
    else:
        observer = Readouts(a.models, Networks(DEST.parent / "compact"), a.native)
        ref = panel.run(
            argparse.Namespace(
                reserve=a.reserve,
                field=a.field,
                profile="lite",
                device="onnx",
                encoder=None,
                refine=None,
                root=DEST.parent,
                deploy=None,
                half=False,
                fusion=None,
            ),
            observer=observer,
        )
        data = dict(
            weights=weights,
            calls=observer.calls,
            verified=observer.verified,
            input_sha256=ref["input_sha256"],
            lite_sha256=ref["output_sha256"],
            models=observer.report(),
        )
        data["summary"] = compare(data, previous)
        a.out.parent.mkdir(exist_ok=True, parents=True)
        a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for k, rows in data["summary"]["scores"].items():
        print(k, *[round(rows[v]["miou"], 5) for v in panel.LIGHT], rows["perturbed"]["iou"][5])


if __name__ == "__main__":
    main()
