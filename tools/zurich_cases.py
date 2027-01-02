"""Predefined tasks, independent of any model or trajectory results."""

from dataclasses import replace

from bevflight.zurich import ARENA, CENTRE, CHECK, RIVER, TARGET
from bevflight.zurich_flights import CANOPY, ROUTES, SETBACK, WATER, Route

# (yaw offset in degrees, initial speed in m/s, pitch in degrees), nuisance lighting
STARTS = {
    "level": ((0.0, 2.0, 0.0), False),
    "rest": ((-20.0, 0.0, 5.0), False),
    "glare": ((16.0, 3.0, -4.0), True),
}

# The four paths in a family use distinct endpoints or distinct survey legs.
# Sectors are defined in tile-local metres. Crops are not global flight plans.
ARENA_FULL = (50, 220, 865, 860)
CENTRE_RIVER = (150, 0, 670, 995)
WEST = (10, 125, 930, 570)
SIHL = (195, 0, 930, 835)
COURTS = (0, 615, 690, 1000)
OVAL = (80, 230, 900, 885)
GROUND = ROUTES["grove"]
STADIUM = Route(
    ARENA,
    OVAL,
    (752.5, 532.5, 155.0),
    (172.5, 532.5, 155.0),
    (155, 155),
    search=True,
    query="running track stadium",
)

TASKS = {
    "fixed": [
        GROUND,
        replace(GROUND, start=(242.5, 597.5, 30.0), end=(662.5, 367.5, 30.0), band=(30, 30)),
        Route(
            TARGET,
            (490, 75, 990, 615),
            (632.5, 452.5, 22.0),
            (897.5, 207.5, 22.0),
            (22, 22),
            (CANOPY,),
        ),
        Route(
            ARENA,
            ARENA_FULL,
            (252.5, 357.5, 29.0),
            (662.5, 657.5, 29.0),
            (29, 29),
            (CANOPY,),
        ),
    ],
    "corridor": [
        ROUTES["river"],
        Route(RIVER, WEST, (847.5, 322.5, 35.0), (227.5, 317.5, 30.0), (25, 50), (WATER, SETBACK)),
        ROUTES["canal"],
        Route(
            CENTRE,
            CENTRE_RIVER,
            (397.5, 867.5, 35.0),
            (372.5, 127.5, 35.0),
            (30, 50),
            (WATER, SETBACK),
        ),
    ],
    "roofs": [
        ROUTES["campus"],
        ROUTES["estuary"],
        Route(
            ARENA,
            ARENA_FULL,
            (222.5, 502.5, 50.0),
            (642.5, 577.5, 50.0),
            (45, 60),
            (SETBACK,),
            True,
        ),
        Route(
            CENTRE,
            (25, 100, 735, 820),
            (232.5, 647.5, 55.0),
            (517.5, 257.5, 55.0),
            (45, 70),
            (SETBACK,),
            True,
        ),
        # Longer connected alternative. The original disconnected courtyard
        # remains in the manifest as roofs-4 and is scored as a refusal.
        Route(
            CENTRE,
            (25, 30, 735, 820),
            (232.5, 647.5, 55.0),
            (372.5, 127.5, 55.0),
            (45, 70),
            (SETBACK,),
            True,
        ),
    ],
    "closures": [
        Route(
            ARENA,
            ARENA_FULL,
            (252.5, 357.5, 45.0),
            (662.5, 657.5, 45.0),
            (35, 60),
            (SETBACK,),
            boxes=((365, 330, 455, 540), (535, 555, 595, 745)),
        ),
        Route(
            CENTRE,
            (55, 160, 735, 765),
            (187.5, 427.5, 50.0),
            (562.5, 332.5, 50.0),
            (40, 70),
            boxes=((270, 360, 325, 525), (400, 235, 465, 410)),
        ),
        Route(
            CHECK,
            SIHL,
            (387.5, 117.5, 45.0),
            (702.5, 712.5, 45.0),
            (40, 65),
            boxes=((385, 245, 545, 320), (535, 450, 765, 530)),
        ),
        Route(
            RIVER,
            WEST,
            (102.5, 352.5, 45.0),
            (747.5, 422.5, 45.0),
            (35, 65),
            boxes=((225, 295, 310, 440), (405, 360, 490, 505), (570, 285, 625, 415)),
        ),
    ],
    "relief": [
        Route(TARGET, (10, 65, 920, 615), (107.5, 247.5, 90.0), (782.5, 462.5, 30.0), (30, 105)),
        Route(TARGET, (10, 65, 965, 720), (897.5, 207.5, 35.0), (107.5, 247.5, 90.0), (30, 105)),
        Route(RIVER, (255, 10, 825, 875), (482.5, 72.5, 30.0), (542.5, 727.5, 85.0), (25, 100)),
        Route(RIVER, (250, 0, 955, 895), (542.5, 727.5, 90.0), (777.5, 162.5, 35.0), (30, 105)),
    ],
    "patrol": [
        Route(
            ARENA,
            ARENA_FULL,
            (242.5, 597.5, 45.0),
            (662.5, 367.5, 40.0),
            (35, 60),
            via=((297.5, 722.5, 40.0), (452.5, 617.5, 45.0)),
        ),
        Route(
            CENTRE,
            (60, 95, 730, 800),
            (232.5, 647.5, 55.0),
            (517.5, 257.5, 50.0),
            (40, 70),
            via=((187.5, 427.5, 50.0), (377.5, 387.5, 55.0)),
        ),
        Route(
            RIVER,
            WEST,
            (102.5, 352.5, 45.0),
            (747.5, 422.5, 50.0),
            (35, 65),
            via=((227.5, 317.5, 40.0), (597.5, 337.5, 45.0)),
        ),
        Route(
            TARGET,
            (430, 55, 980, 640),
            (632.5, 452.5, 40.0),
            (897.5, 207.5, 45.0),
            (35, 65),
            via=((782.5, 462.5, 50.0), (662.5, 372.5, 40.0)),
        ),
    ],
    "search": [
        ROUTES["zurich"],
        Route(
            TARGET,
            COURTS,
            (67.5, 772.5, 135.0),
            (62.5, 922.5, 135.0),
            (135, 135),
            search=True,
            via=((492.5, 772.5, 135.0), (492.5, 922.5, 135.0)),
        ),
        STADIUM,
        replace(
            STADIUM,
            start=(157.5, 312.5, 165.0),
            end=(177.5, 552.5, 165.0),
            band=(165, 165),
            via=((697.5, 312.5, 165.0), (697.5, 552.5, 165.0)),
            timeout=260.0,
        ),
    ],
}
ABSENT = [
    ROUTES["negative"],
    replace(ROUTES["negative"], query="running track stadium"),
    Route(
        CENTRE, CENTRE_RIVER, (367.5, 147.5, 135.0), (392.5, 787.5, 135.0), (135, 135), search=True
    ),
    Route(
        RIVER,
        WEST,
        (102.5, 352.5, 155.0),
        (747.5, 422.5, 155.0),
        (155, 155),
        search=True,
        query="running track stadium",
    ),
]


def cases():
    return {
        f"{group}-{i + 1}-{prefix}": (
            "enclosed" if group == "roofs" and i == 3 else group,
            r,
            launch,
            noise,
            7 + 31 * i + 201 * state,
        )
        for group, paths in {**TASKS, "absent": ABSENT}.items()
        for i, r in enumerate(paths)
        for state, (prefix, (launch, noise)) in enumerate(STARTS.items())
    }
