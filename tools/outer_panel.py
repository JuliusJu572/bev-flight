"""Independent transfer area after the first eight field tiles were inspected.

Fixed before rendering any of these tiles. Stratification uses only coarse
vector coverage of built-up, wooded and water areas. This is an optional
evaluation domain. Do not add it to the chart model's train or dev splits.
"""

from bevflight.zurich import BLIND, HELD, MORE, TRAIN
from bevflight.zurich_splits import EXPANSION, EXTENT, FIELD, RESERVE

OUTER = (
    "2685-1244",
    "2683-1250",
    "2680-1246",
    "2685-1248",
    "2683-1251",
    "2682-1251",
    "2686-1244",
    "2677-1246",
)


def area(field, outer):
    if field and outer:
        raise ValueError("select one geographic panel at a time")
    if len(set(OUTER)) != 8 or set(OUTER).intersection(
        TRAIN + MORE + HELD + BLIND + EXPANSION + EXTENT + RESERVE + FIELD
    ):
        raise ValueError("overlap with an earlier panel")
    return OUTER if outer else FIELD
