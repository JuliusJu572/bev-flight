"""Audit the camera study and combine the two predeclared Zürich route suites.

No network or inference. Rebuild summaries from confusion matrices, public
manifests and per-flight records. Keep geographic checks and controls separate.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_zurich import CONTROLS, perception
from evaluate_urban import class_iou
from score_bends import check as check_bends
from verify_flights import assess

CONDITIONS = ("clean", "perturbed")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def metrics(seq):
    a = np.array(list(seq), dtype=float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("finite non-empty data required")
    return dict(min=a.min(), median=np.median(a), max=a.max(), mean=a.mean())


def geographic(data, tiles):
    if (
        not data["mesh"]
        or data["cameras"] != 5
        or data["seed"] != 6842
        or data["clips_per_tile"] != 16
        or data["pairs_per_condition"] != len(tiles) * 80
        or list(data["by_tile"]) != tiles
        or not data["rotate"]
        or data["temporal_residual"]
    ):
        raise ValueError("geographic protocol changed")
    out = {}
    checks = perception(data)
    for condition in CONDITIONS:
        local = {k: data["by_tile"][k][condition] for k in tiles}
        pooled = data[condition]
        for key in ("one", "five", "one_repeated", "five_repeated"):
            sums = np.sum([t[key]["confusion"] for t in local.values()], axis=0)
            if (
                sums.shape != (6, 6)
                or not np.array_equal(sums, pooled[key]["confusion"])
                or int(sums.sum()) != pooled[key]["cell_updates"]
                or abs(np.nanmean(class_iou(sums)) - pooled[key]["miou"]) > 1e-10
            ):
                raise ValueError(f"inconsistent {key} confusion matrix")
        for key, field in (
            ("raw_confusion", "before_feedback_miou_excl_sky"),
            ("image_confusion", "image_miou_excl_sky"),
        ):
            total = np.sum([t[key] for t in local.values()], axis=0)
            if (
                total.shape != (7, 7)
                or not np.array_equal(total, pooled[key])
                or abs(np.nanmean(class_iou(total)[:6]) - pooled[field]) > 1e-10
            ):
                raise ValueError(f"inconsistent {field}")
        for t in (*local.values(), pooled):
            if any(
                not np.array_equal(np.sum(t[a]["confusion"], 1), np.sum(t[b]["confusion"], 1))
                for a, b in (("one", "five"), ("one_repeated", "five_repeated"))
            ):
                raise ValueError("temporal comparison must use the same labels")
        one = pooled["one"]
        five = pooled["five"]
        tile_pairs = {
            k: dict(
                one=r["one"]["miou"],
                five=r["five"]["miou"],
                change=r["five"]["miou"] - r["one"]["miou"],
                labels=np.sum(r["five"]["confusion"], axis=1).tolist(),
            )
            for k, r in local.items()
        }
        reference_hits = np.sum(five["confusion"], axis=1).tolist()
        out[condition] = dict(
            pooled_checks=checks[condition],
            before_feedback=pooled["before_feedback_miou_excl_sky"],
            image=pooled["image_miou_excl_sky"],
            depth_absrel=pooled["image_absrel"],
            updates=one["cell_updates"],
            one=one["miou"],
            five=five["miou"],
            difference=five["miou"] - one["miou"],
            matched_repeat_count=pooled["five_repeated"]["cell_updates"],
            repeated_one=pooled["one_repeated"]["miou"],
            repeated_five=pooled["five_repeated"]["miou"],
            top_mae_ratio=five["mae_m"] / one["mae_m"],
            mean_of_per_tile_scores=metrics(r["five"] for r in tile_pairs.values()),
            paired_tally=dict(
                Counter(
                    "improved" if t["change"] > 0 else "tied" if t["change"] == 0 else "lower"
                    for t in tile_pairs.values()
                )
            ),
            classes=five["iou"],
            counted_cell_updates=dict(zip(five["iou"], reference_hits, strict=True)),
            by_tile=tile_pairs,
        )
    return out


def challenge(root, version, *, manifests=None):
    """Audit one complete deployment profile against the same published missions."""
    if manifests is None:
        manifests = root
    if version not in {"lite", "portable", "small", "base", "large"}:
        raise ValueError("unknown sensor profile")
    head = {"lite": "compact", "portable": "compact", "small": "adapted"}.get(version, version)
    surround = version != "lite"
    flights = table(root / "urban-flights.csv")
    curves = table(root / "urban-curves.csv")
    main = assess(flights)
    extra = check_bends(curves)
    manifest = read(manifests / "urban-tasks.json")
    harder = read(manifests / "urban-bends.json")
    if set(manifest) != {r["case"] for r in flights} or set(harder) != {r["case"] for r in curves}:
        raise ValueError("trial set differs from declared missions")
    if any(
        r["heads"] != head
        or r["mesh"] != "1"
        or any(r[k] != str(int(surround)) for k in ("context", "range_heads"))
        or r["temporal_residual"] != "0"
        or r["cameras"] != ("5" if surround else "2")
        for r in flights
    ):
        raise ValueError("inconsistent main sensor")
    for row in curves:
        ref = harder[row["case"]]
        if (
            row["profile"] != version
            or row["tile"] != ref["route"]["tile"]
            or abs(float(row["chord_share"]) - ref["chord"]) > 1e-6
        ):
            raise ValueError("inconsistent bend or sensor")
    positives = [r for r in flights if r["group"] not in CONTROLS]
    controls = [r for r in flights if r["group"] in CONTROLS]
    flown = [*positives, *(dict(r, group="bend") for r in curves if r["variant"] == "rules")]
    if len({r["case"] for r in flown}) != 96 or len(controls) != 15:
        raise ValueError("participant count mismatch")
    failures = set(main["failed"] + extra["rules"]["failed"])
    failed = [r["case"] for r in flown if r["case"] in failures]
    unsafe = main["unsafe"] + extra["rules"]["unsafe"]

    def counts(group):
        return {
            k: dict(
                passed=sum(v["case"] not in failures for v in flown if group(v) == k),
                total=sum(group(v) == k for v in flown),
            )
            for k in sorted({group(r) for r in flown})
        }

    by_type = counts(lambda r: r["group"])
    by_launch = counts(lambda r: r["case"].rsplit("-", 1)[-1])
    if not (
        len(by_type) == 8
        and all(t["total"] == 12 for t in by_type.values())
        and len(by_launch) == 3
        and all(t["total"] == 32 for t in by_launch.values())
    ):
        raise ValueError("unbalanced task design")
    for r in flown + controls:
        route = (manifest.get(r["case"]) or harder[r["case"]])["route"]
        lo, hi = route["band"]
        if (
            float(r["min_z_m"]) < lo - 0.100001
            or float(r["peak_z_m"]) > hi + 0.100001
            or float(r["horizontal_peak_mps"]) > 9.000001
            or float(r["climb_peak_mps"]) > 3.500001
            or float(r["descent_peak_mps"]) > 2.500001
        ):
            unsafe.append(r["case"])
    summary = {
        k: metrics(float(r[k]) for r in flown)
        for k in (
            "time_s",
            "distance_m",
            "time_in_band_s",
            "distance_in_band_m",
            "share_in_band",
            "seam_max_jump",
            "horizontal_peak_mps",
            "climb_peak_mps",
            "descent_peak_mps",
            "peak_jerk_mps3",
            "peak_accel_mps2",
            "cruise_target_mps",
            "cruise_std_mps",
            "cruise_share",
            "comfort_rms",
            "comfort_p95",
            "speed_reversals",
            "replans",
            "observations",
            "map_bytes",
        )
    }
    return dict(
        accepted=bool(main["accepted"] and extra["accepted"] and not unsafe),
        missions=len(flown),
        successes=len(flown) - len(failed),
        failed=sorted(failed),
        contacts=sorted(r["case"] for r in flown + controls if r["collision_free"] != "1"),
        soft_band=dict(
            metres=5,
            entries=sum(float(r["time_in_band_s"]) > 0 for r in flown),
            completed_inside=sum(
                float(r["time_in_band_s"]) > 0 and r["case"] not in failures for r in flown
            ),
            fraction_of_distance=sum(float(r["distance_in_band_m"]) for r in flown)
            / sum(float(r["distance_m"]) for r in flown),
        ),
        unsafe=sorted(set(unsafe)),
        groups=by_type,
        launches=by_launch,
        controls=dict(
            passed=sum(r["case"] not in failures for r in controls), total=len(controls)
        ),
        original_including_disconnected=main["original_including_disconnected"],
        paired_corridor=extra,
        measured=summary,
        device=sorted({r["device"] for r in flown}),
        max_sampled_main_mib=max(int(r["sampled_driver_mib"]) for r in flights),
    )


def governed_challenge(root, folder, winner, original):
    """Pair all launches and audit the original flags before accepting a second run."""
    from governor_study import CAP, PROBES, compare_probe, paired, records
    from score_release import assignment, inventory

    log = read(folder / "summary.json")
    previous = records(root)
    current = records(folder)
    expected = dict(profile=winner, task_sha256=assignment(inventory()), cap_mps=CAP, target=8.0)
    if (
        log["design"] != expected
        or set(log["probes"]) != set(PROBES)
        or any(float(row["speed_cap_mps"]) != CAP for row in current.values())
    ):
        raise ValueError("different mission settings or incomplete speed study")
    for k, probe in log["probes"].items():
        compare_probe(probe, previous[k])
    strict = challenge(folder, winner, manifests=root)
    report = paired(previous, current, strict)
    if (
        sorted(report["standard_flagged"]) != original["unsafe"]
        or report["governed_flagged"]
        or log["report"] != report
    ):
        raise ValueError("unexplained motion flags or stale trajectory results")
    return strict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("runs/city-scores.json"))
    p.add_argument("--vision-only", action="store_true")
    p.add_argument(
        "--governor",
        type=Path,
        help="also audit paired 9 m/s logs and apply the mission gate to those flights",
    )
    a = p.parse_args()
    if a.vision_only and a.governor:
        p.error("a flight audit requires mission results")
    root = a.reports
    spec = read(root / "mesh-protocol.json")
    winner = spec["selected"]
    if set(spec["development"]) & set(spec["second_holdout"]):
        raise ValueError("geographic split overlap")
    data = dict(
        profile=winner,
        development=geographic(read(root / f"urban-city-{winner}.json"), spec["development"]),
        reserve=geographic(read(root / "urban-reserve.json"), spec["second_holdout"]),
    )
    if not a.vision_only:
        data["flights"] = challenge(root, winner)
        if a.governor:
            data["governed"] = governed_challenge(root, a.governor, winner, data["flights"])
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name in ("development", "reserve"):
        print(name, *(round(data[name][k]["five"], 5) for k in CONDITIONS))
    if not a.vision_only:
        for key in ("flights", "governed"):
            if key in data:
                f = data[key]
                print(
                    key,
                    f["successes"],
                    "/",
                    f["missions"],
                    "accepted",
                    f["accepted"],
                    "flags",
                    f["unsafe"],
                )
        final = data["governed" if a.governor else "flights"]
        if not final["accepted"] or not all(
            all(data["development"][c]["pooled_checks"].values()) for c in CONDITIONS
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
