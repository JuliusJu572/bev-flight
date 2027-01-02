"""Isolated model, precision and provider trials over the same 75 poses.

Run this on an otherwise quiet machine. Each configuration gets a fresh
process and its own initialization and warm-up. On other hardware select a
subset, e.g. --groups cpu. Install ./accelerators/rays for the texture trials.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from evaluate_urban import class_iou


@dataclass(frozen=True)
class Case:
    profile: str
    device: str = "onnx"
    precision: str = "fp32"
    pack: str | None = None
    fusion: bool = False
    threads: int = 1
    reuse: bool = False
    texture: bool = False
    coreml: bool = False

    def command(self, encoders, memory_gib):
        flags = ["--profile", self.profile, "--device", self.device]
        if self.device == "mps":
            flags += ["--memory-gib", str(memory_gib)]
            if self.precision == "fp16":
                flags += ["--half"]
            if self.profile in ("small", "base", "large"):
                path = encoders / (self.profile + ".safetensors")
                if self.profile == "small" and not path.is_file():
                    path = encoders / "model.safetensors"
                flags += ["--encoder", str(path)]
        if self.pack:
            flags += [
                "--deploy",
                "examples/zurich/deploy/" + self.pack,
                "--ort-threads",
                str(self.threads),
            ]
        if self.fusion:
            flags += ["--fusion", f"examples/zurich/fusion/{self.precision}.onnx"]
        for flag, key in [
            ("--reuse-scan", self.reuse),
            ("--fast-texture", self.texture),
            ("--coreml", self.coreml),
        ]:
            if key:
                flags.append(flag)
        return flags


def plan():
    cpu = {"lite-onnx": Case("lite"), "portable-onnx": Case("portable")}
    metal = {}
    core = {}
    for name in ("lite", "portable", "small", "base", "large"):
        for prec in ("fp32", "fp16"):
            suffix = "-half" if prec == "fp16" else ""
            metal[name + "-mps" + suffix] = Case(name, "mps", prec)
    for prec in ("fp32", "fp16", "fp8", "fp8fit"):
        for name in ("lite", "portable"):
            pack = f"{name}-{prec}" + ("-r1" if name == "portable" else "")
            portable = name == "portable"
            cpu[pack] = Case(name, precision=prec, pack=pack, reuse=portable)
            cpu[pack + "-fusion"] = Case(
                name, precision=prec, pack=pack, reuse=portable, fusion=True, texture=True
            )
            if portable:
                core[pack + "-coreml"] = Case(
                    name,
                    precision=prec,
                    pack=pack,
                    reuse=True,
                    fusion=True,
                    texture=True,
                    coreml=True,
                )
        if prec in ("fp32", "fp16", "fp8"):
            for suffix in ("", "-r2"):
                pack = f"portable-{prec}{suffix}"
                cpu[pack] = Case("portable", precision=prec, pack=pack, reuse=True)
        if prec in ("fp32", "fp8fit"):
            for threads in (2, 4):
                pack = f"portable-{prec}-r1"
                cpu[pack + f"-t{threads}"] = Case(
                    "portable",
                    precision=prec,
                    pack=pack,
                    reuse=True,
                    fusion=True,
                    texture=True,
                    threads=threads,
                )
            cpu[pack + "-numpy"] = Case("portable", precision=prec, pack=pack, fusion=True)
    return {"cpu": cpu, "metal": metal, "coreml": core}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(name, c, d):
    q = d["quality"]
    rows = d["samples"]
    cm = np.asarray(q["confusion"])
    order = [(r["tile"], r["clip"], r["t"]) for r in rows]
    if not (
        d["profile"] == c.profile
        and d["device"] == c.device
        and d["pack"] == c.pack
        and d["precision"] == c.precision
        and d["coreml"] == c.coreml
        and d["reuse_scan"] == c.reuse
        and d["fast_texture"] == c.texture
        and d["fusion"] == (f"fusion/{c.precision}.onnx" if c.fusion else None)
        and (d["threads"] == c.threads if c.device == "onnx" else d["threads"] is None)
        and d["updates"] == len(rows) == 75
        and d["seed"] == 4952
        and len(d["tiles"]) == len(set(d["tiles"])) == 5
        and order == [(key, k, t) for key in d["tiles"] for k in range(3) for t in range(5)]
        and d["warmup_per_tile"] == 5
        and (d["cameras"] == 2 if c.profile == "lite" else d["cameras"] == 5)
        and cm.shape == (6, 6)
        and np.min(cm) >= 0
        and cm.sum() == q["cell_updates"] == sum(r["range_cells"] for r in rows)
        and 0 < q["miou"] <= 1
        and abs(float(np.nanmean(class_iou(cm))) - q["miou"]) < 1.0e-10
        and q["mae_m"] >= 0
        and len(d["outputs_sha256"]) == 64
        and all(0 < r["stage_ms"] <= r["model_ms"] <= r["sensor_ms"] for r in rows)
        and all(abs(r["model_ms"] - r["stage_ms"] - r["posterior_ms"]) < 0.00002 for r in rows)
    ):
        raise ValueError(f"unmatched study: {name}")
    for key, col in [
        ("sensor", "sensor_ms"),
        ("model_time", "model_ms"),
        ("post_correction", "posterior_ms"),
        ("inference_and_projection", "stage_ms"),
    ]:
        expected = np.percentile([r[col] for r in rows], [50, 95, 100])
        logged = [d[key][k] for k in ("median_ms", "p95_ms", "max_ms")]
        if not np.allclose(expected, logged, rtol=0, atol=0.00051):
            raise ValueError("timing reduction changed")
    m = d["model"]
    if sum(m["task_files_bytes"].values()) + m["encoder_file_bytes"] != m["loaded_files_bytes"]:
        raise ValueError("model size mismatch")
    return dict(
        **asdict(c),
        runtime=d["runtime"],
        cameras=d["cameras"],
        bytes=m["loaded_files_bytes"],
        fitted=m["trained_active"],
        frozen=m["frozen_elements"],
        miou=q["miou"],
        mae_m=q["mae_m"],
        updates=q["cell_updates"],
        sensor_ms=d["sensor"]["median_ms"],
        p95_ms=d["sensor"]["p95_ms"],
        model_ms=d["model_time"]["median_ms"],
        load_s=d["model_load_s"],
        peak_rss_kib=d["process_peak_rss_kib"],
        sampled_driver_mib=d["sampled_driver_mib"],
        history_bytes=d["peak_history_bytes"],
        output_digest=d["outputs_sha256"],
    )


def hardware():
    if sys.platform == "darwin":

        def value(name):
            return subprocess.check_output(["sysctl", "-n", name], text=True).strip()

        return dict(
            chip=value("machdep.cpu.brand_string"),
            memory=int(value("hw.memsize")),
            logical_cpus=os.cpu_count(),
            system="macOS " + platform.mac_ver()[0],
        )
    return dict(chip=platform.machine(), system=platform.system(), logical_cpus=os.cpu_count())


def aggregate(entries, folder):
    position = None
    ranges = {}
    rows = {}
    for key, case in entries.items():
        trace = read(folder / (key + ".json"))
        entry = check(key, case, trace)
        if position is None:
            position = trace["poses_sha256"]
        marker = ranges.setdefault(case.profile, trace["returns_sha256"])
        if position != trace["poses_sha256"] or marker != trace["returns_sha256"]:
            raise ValueError("sensor poses or range returns were not matched")
        rows[key] = entry
    for prec in ("fp32", "fp8fit"):
        root = "portable-" + prec + "-r1"
        if (
            root + "-numpy" in rows
            and root + "-fusion" in rows
            and rows[root + "-numpy"]["output_digest"] != rows[root + "-fusion"]["output_digest"]
        ):
            raise ValueError("compact path changed sensor forecasts")
    for config in rows.values():
        if config["fusion"]:
            baseline = (
                config["profile"]
                + "-fp32"
                + ("-r1" if config["profile"] == "portable" else "")
                + "-fusion"
            )
            if baseline in rows:
                ref = rows[baseline]
                config["delta_pp"] = 100.0 * (config["miou"] - ref["miou"])
                config["delta_mae_m"] = config["mae_m"] - ref["mae_m"]
    return dict(poses=75, poses_sha256=position, returns_sha256=ranges, cases=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groups", nargs="+", choices=tuple(plan()), default=["cpu"])
    cli.add_argument("--only", nargs="+")
    cli.add_argument("--profiles", type=Path, default=Path("reports/profiles"))
    cli.add_argument("--encoders", type=Path, default=Path("runs/base"))
    cli.add_argument("--memory-gib", default=3.0, type=float)
    cli.add_argument("--out", type=Path, default=Path("reports/deploy/runtime.json"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    a = cli.parse_args()
    requested = {
        k: c for setkey in a.groups for k, c in plan()[setkey].items() if not a.only or k in a.only
    }
    if not requested or (a.only and set(requested) != set(a.only)):
        cli.error("invalid profile or group")
    if a.check:
        report = read(a.out)
        machine = report.pop("machine")
        if not machine.get("system") or report != aggregate(requested, a.profiles):
            raise ValueError("inconsistent results")
        print("matched", len(requested), "profiles")
        return
    if a.only and a.out == Path("reports/deploy/runtime.json"):
        cli.error("use a different --out for a partial run")
    environment = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    for name, c in requested.items():
        dest = a.profiles / (name + ".json")
        if not (a.resume and dest.exists()):
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("profile_sensor.py")),
                *c.command(a.encoders, a.memory_gib),
                "--out",
                str(dest),
            ]
            subprocess.run(cmd, check=True, env=environment)
        record = check(name, c, read(dest))
        print(name, record["miou"], record["sensor_ms"], record["peak_rss_kib"], flush=True)
    report = dict(machine=hardware(), **aggregate(requested, a.profiles))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
