"""Score a declared list of requests without hiding declined launches."""

from __future__ import annotations

from extended_trial import parse_route, totals


def gated_totals(tasks, rows, refused):
    """Report both denominators. Never invent a zero-length 'successful' run."""
    if set(rows).intersection(refused) or set(tasks) != set(rows).union(refused):
        raise ValueError("empty, overlapping or missing request(s)")
    if not rows:
        raise ValueError("no launch data to score")
    stats = totals({k: tasks[k] for k in rows}, rows)
    stats["launched"] = len(rows)
    stats["declined"] = list(refused)
    stats["total"] = len(tasks)
    stats["failed"] = [k for k in tasks if k in refused or k in stats["failed"]]
    if refused:
        stats["outcomes"]["declined"] = len(refused)
    for k in refused:
        item = tasks[k]
        route, _ = parse_route(item["task"])
        for index, key in [
            ("groups", item["group"]),
            ("speeds", str(int(route.speed))),
            ("weather", "perturbed" if item["perturb"] else "clean"),
        ]:
            cell = stats[index].setdefault(key, dict(total=0, passed=0))
            cell["total"] += 1
    stats["accepted"] = not any(
        stats[k] for k in ("speed_violations", "unsafe", "contacts", "zone_violations")
    ) and all(10 * v["passed"] > 9 * v["total"] for v in stats["groups"].values())
    if not (
        stats["passed"] + len(stats["failed"]) == stats["total"]
        and sum(stats["outcomes"].values()) == stats["total"]
        and all(
            sum(cell["total"] for cell in stats[k].values()) == stats["total"]
            and sum(cell["passed"] for cell in stats[k].values()) == stats["passed"]
            for k in ("weather", "groups", "speeds")
        )
    ):
        raise ValueError("wrong denominators")
    return stats
