"""Extra evaluation-only panels. The two earlier partitions stay unchanged."""

from outer_panel import area as earlier

from bevflight.zurich import BLIND, HELD, MORE, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, RESERVE

# A contiguous strip, 4 km west-to-east by 2 km north-to-south. Include every
# tile in the rectangle, irrespective of river appearance or model performance.
VALLEY = tuple(f"{x}-{y}" for x in range(2673, 2677) for y in (1250, 1251))
SHEETS = ("1091-11", "1091-12", "1091-13", "1091-14")


def area(field=False, outer=False, valley=False):
    if not valley:
        return earlier(field, outer)
    if field or outer:
        raise ValueError("select only one panel at a time")
    existing = (
        TRAIN
        + MORE
        + HELD
        + BLIND
        + EXPANSION
        + EXTENT
        + RESERVE
        + earlier(True, False)
        + earlier(False, True)
    )
    if len(set(existing + VALLEY)) != 66:
        raise ValueError("geographical overlap")
    return VALLEY
