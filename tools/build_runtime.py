"""Condense measured latency traces and trajectory strata for the bilingual viewer."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from runtime_matrix import aggregate, hardware, plan
from temporal_study import LIGHT, validate

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SITE = ROOT / "docs"


def read(path):
    return json.loads(path.read_text())


def panel(entry):
    """IoU by class, preserving missing classes as missing."""
    cm = np.asarray(entry["confusion"], np.int64)
    hits = cm.diagonal()
    union = cm.sum(0) + cm.sum(1) - hits
    iou = np.divide(hits, union, out=np.full(6, np.nan), where=union != 0)
    if abs(float(np.nanmean(iou)) - entry["miou"]) > 1e-8:
        raise ValueError("confusion mismatch")
    return dict(
        accuracy=float(entry["miou"]),
        height=entry["mae_m"],
        brier=entry["brier"],
        iou=[round(float(x), 6) if np.isfinite(x) else None for x in iou],
    )


def strata(folder, trial):
    studies = {}
    digest = None
    for file in sorted(folder.glob("*.json")):
        raw = read(file)
        validate(raw)
        digest = digest or raw["input_sha256"]
        if digest != raw["input_sha256"]:
            raise ValueError("unmatched gallery samples")
        d = dict()
        for light in LIGHT:
            s = raw[light]
            detail = {"all": s, **s["strata"]}
            mode = {}
            for name, group in detail.items():
                n = group["frames"] if name != "all" else raw["poses"]
                cells = group["cell_updates"] if name != "all" else group["five"]["cell_updates"]
                if any(int(np.sum(group[k]["confusion"])) != cells for k in ("one", "five")):
                    raise ValueError("different observations")
                mode[name] = dict(
                    n=n, cells=cells, one=panel(group["one"]), five=panel(group["five"])
                )
            d[light] = mode
        studies[file.stem] = d
    if not trial:
        summary = read(folder.parent / "transfer.json")
        if set(summary["rows"]) != set(studies) or summary["inputs_sha256"] != digest:
            raise ValueError("missing transfer results")
    return studies


def samples(profiles, trial):
    cases = {k: v for group in plan().values() for k, v in group.items()}
    if trial:
        cases = {k: v for k, v in cases.items() if (profiles / (k + ".json")).exists()}
    data = aggregate(cases, profiles)
    machine = hardware()
    if not trial:
        logged = read(REPORTS / "deploy/runtime.json")
        machine = logged.pop("machine")
        if logged != data:
            raise ValueError("regenerate the deployment study")
    for key, row in data["cases"].items():
        raw = read(profiles / (key + ".json"))
        rows = raw["samples"]
        # Means are additive. P50 and P95 are computed on the whole sample.
        spans = np.array(
            [[r["stage_ms"], r["posterior_ms"], r["sensor_ms"] - r["model_ms"]] for r in rows]
        )
        if np.min(spans) < 0:
            raise ValueError("impossible stage time")
        row["mean_stages"] = np.mean(spans, axis=0).round(4).tolist()
        row["files"] = raw["model"]["task_files_bytes"]
        row["strip"] = [round(r["sensor_ms"], 3) for r in rows]
        row["encoder"] = raw["model"]["encoder_file_bytes"]
        row["outputs"] = row.pop("output_digest")[:16]
    return dict(hardware=machine, poses=data["poses"], cases=data["cases"])


def build(out, profiles, standalone=None, trial=False):
    if trial and (out.resolve() == SITE or standalone):
        raise ValueError("a partial report cannot be published")
    data = samples(profiles, trial)
    data["strips"] = strata(REPORTS / "fusion/strips", trial)
    if not trial:
        data["search"] = read(REPORTS / "search-timing.json")["summary"]
        data["memory"] = read(REPORTS / "search-memory.json")["summary"]
        data["scan"] = read(REPORTS / "deploy/scan-reuse.json")["summary"]
    data["preview"] = trial
    out.mkdir(parents=True, exist_ok=True)
    js = (
        "window.RUNTIME="
        + json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + ";\n"
    )
    (out / "runtime-data.js").write_text(js, encoding="utf8")
    if out.resolve() != SITE:
        for file in ("lab.css", "runtime.js", "runtime.html"):
            shutil.copyfile(SITE / file, out / file)
    if standalone:
        html = (out / "runtime.html").read_text()
        html = html.replace(
            '<link rel="stylesheet" href="lab.css">',
            "<style>" + (out / "lab.css").read_text() + "</style>",
        )
        for script in ("runtime-data.js", "runtime.js"):
            html = html.replace(
                f'<script src="{script}"></script>',
                "<script>" + (out / script).read_text() + "</script>",
            )
        if '<script src="' in html or '<link rel="stylesheet"' in html:
            raise ValueError("unresolved offline asset")
        standalone.parent.mkdir(parents=True, exist_ok=True)
        standalone.write_text(html, encoding="utf8")
    print("timed", len(data["cases"]), "profiles / transfer", len(data["strips"]), "models")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=SITE)
    p.add_argument("--profiles", type=Path, default=REPORTS / "profiles")
    p.add_argument("--standalone", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    build(a.out, a.profiles, a.standalone, a.preview)


if __name__ == "__main__":
    main()
