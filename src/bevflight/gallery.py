"""Public replay presets with distinct local and LV95 endpoints.

The challenge repeats fixed ground tracks to isolate launch and image changes.
This catalogue has a different purpose. Each main example has its own start
and requested destination, including the last survey fix for visual searches.
The controlled alternative on a replay never counts as another route.
"""

from __future__ import annotations

from dataclasses import replace

from .airframe import FAST_CRUISE, RAPID_CRUISE, URBAN_CRUISE
from .zurich import ARENA, CENTRE, CHECK, RIVER, TARGET
from .zurich_flights import CANOPY, ROAD, ROUTES, SETBACK, WATER, Route

FAMILIES = {
    "bend": ("bend", "fork", "linden", "meander", "bendwest", "bows"),
    "road": ("boulevard", "arc", "avenue", "embankment", "diagonal", "boulevardeast"),
    "fixed": ("grove", "field", "ring", "spine", "lakeside", "terrace"),
    "roofs": ("campus", "passage", "lanes", "junction", "slalom", "gallery"),
    "corridor": ("river", "canal", "inlet", "oldtown", "quay", "shallows"),
    "closures": ("closures", "zigzag", "chicane", "blocks", "gates", "offset"),
    "relief": ("relief", "downhill", "summit", "highbank", "westhill", "descent"),
    "mixed": ("estuary", "island", "dock", "bank", "weave", "survey"),
    "patrol": ("patrol", "sweep", "northloop", "switchback", "twobanks", "rounds"),
    "search": ("zurich", "stadium"),
    "comfort": ("comfort", "pace", "cruise"),
    "handoff": ("crossing", "handover", "join"),
    "sensor": ("skyline", "facades", "forest"),
    "refusal": ("negative", "missing", "empty", "courtyard"),
}

FAMILY = {name: group for group, names in FAMILIES.items() for name in names}

_PRESETS = {
    # Bend
    "bend": ROUTES["bend"],
    "fork": Route(
        RIVER,
        (10, 125, 945, 745),
        (702.5, 357.5, 45.0),
        (182.5, 542.5, 40.0),
        (35, 60),
        (
            WATER,
            SETBACK,
        ),
    ),
    "linden": Route(
        CHECK,
        (175, 15, 985, 990),
        (492.5, 252.5, 45.0),
        (857.5, 892.5, 40.0),
        (35, 60),
        (
            WATER,
            SETBACK,
        ),
    ),
    "meander": Route(
        CHECK,
        (120, 0, 865, 870),
        (307.5, 37.5, 45.0),
        (647.5, 647.5, 45.0),
        (35, 60),
        (
            WATER,
            SETBACK,
        ),
    ),
    "bendwest": Route(
        RIVER,
        (0, 220, 935, 790),
        (787.5, 367.5, 40),
        (57.5, 642.5, 45),
        (35, 60),
        (
            WATER,
            SETBACK,
        ),
    ),
    "bows": Route(
        CHECK,
        (265, 0, 1000, 1000),
        (412.5, 142.5, 45),
        (907.5, 962.5, 45),
        (35, 60),
        (
            WATER,
            SETBACK,
        ),
    ),
    # Fixed
    # The goal is a road corridor, not a list of intermediate locations.
    # No road vectors or reference labels are passed to the planner.
    "boulevard": Route(
        CHECK,
        (325, 260, 995, 1000),
        (842.5, 937.5, 45.0),
        (507.5, 412.5, 45.0),
        (35, 65),
        (ROAD, SETBACK),
    ),
    "arc": Route(
        TARGET,
        (520, 325, 1000, 990),
        (922.5, 467.5, 40.0),
        (717.5, 802.5, 40.0),
        (35, 60),
        (ROAD, SETBACK),
    ),
    "avenue": Route(
        CENTRE,
        (205, 5, 725, 1000),
        (492.5, 937.5, 40.0),
        (422.5, 197.5, 40.0),
        (30, 55),
        (ROAD, SETBACK),
    ),
    "embankment": Route(
        RIVER,
        (30, 225, 780, 745),
        (202.5, 577.5, 45.0),
        (602.5, 377.5, 45.0),
        (35, 65),
        (ROAD, SETBACK),
    ),
    "diagonal": Route(
        ARENA,
        (0, 325, 890, 1000),
        (62.5, 857.5, 40.0),
        (702.5, 527.5, 40.0),
        (35, 60),
        (ROAD, SETBACK),
    ),
    "boulevardeast": Route(
        ARENA,
        (0, 0, 960, 780),
        (112.5, 572.5, 45.0),
        (782.5, 147.5, 45.0),
        (35, 65),
        (ROAD, SETBACK),
    ),
    # Fixed altitude
    "grove": ROUTES["grove"],
    "field": Route(
        TARGET,
        (490, 75, 990, 615),
        (632.5, 452.5, 22.0),
        (897.5, 207.5, 22.0),
        (22, 22),
        (CANOPY,),
    ),
    "ring": Route(
        ARENA,
        (50, 220, 865, 860),
        (252.5, 357.5, 29.0),
        (662.5, 657.5, 29.0),
        (29, 29),
        (CANOPY,),
    ),
    "spine": Route(
        ARENA,
        (330, 200, 930, 980),
        (477.5, 832.5, 32),
        (782.5, 347.5, 32),
        (32, 32),
        (CANOPY,),
    ),
    "lakeside": Route(
        TARGET,
        (325, 0, 795, 765),
        (647.5, 617.5, 27),
        (472.5, 122.5, 27),
        (27, 27),
        (CANOPY,),
    ),
    "terrace": Route(
        ARENA,
        (0, 135, 620, 880),
        (132.5, 282.5, 31),
        (472.5, 732.5, 31),
        (31, 31),
        (CANOPY,),
    ),
    # Roofs
    "campus": ROUTES["campus"],
    "passage": Route(
        ARENA,
        (0, 150, 840, 830),
        (97.5, 682.5, 50),
        (692.5, 297.5, 50),
        (40, 60),
        (SETBACK,),
        roofs=True,
    ),
    "lanes": Route(
        CENTRE,
        (75, 20, 525, 790),
        (222.5, 642.5, 55),
        (377.5, 167.5, 55),
        (40, 70),
        (SETBACK,),
        roofs=True,
    ),
    "junction": Route(
        CHECK,
        (75, 155, 910, 845),
        (222.5, 302.5, 55),
        (762.5, 697.5, 55),
        (45, 70),
        (SETBACK,),
        roofs=True,
    ),
    "slalom": Route(
        ARENA,
        (0, 265, 770, 970),
        (122.5, 412.5, 50),
        (622.5, 822.5, 50),
        (40, 60),
        (SETBACK,),
        roofs=True,
    ),
    "gallery": Route(
        RIVER,
        (0, 55, 925, 600),
        (102.5, 452.5, 45),
        (777.5, 202.5, 45),
        (35, 60),
        (SETBACK,),
        roofs=True,
    ),
    # Corridor
    "river": ROUTES["river"],
    "canal": ROUTES["canal"],
    "inlet": Route(
        RIVER,
        (10, 125, 930, 570),
        (847.5, 322.5, 35.0),
        (227.5, 317.5, 30.0),
        (25, 50),
        (
            WATER,
            SETBACK,
        ),
    ),
    "oldtown": Route(
        CENTRE,
        (150, 0, 670, 995),
        (397.5, 867.5, 35.0),
        (372.5, 127.5, 35.0),
        (30, 50),
        (
            WATER,
            SETBACK,
        ),
    ),
    "quay": Route(
        CENTRE,
        (195, 400, 545, 1000),
        (342.5, 547.5, 30),
        (397.5, 932.5, 30),
        (25, 45),
        (
            WATER,
            SETBACK,
        ),
    ),
    "shallows": Route(
        TARGET,
        (465, 0, 1000, 335),
        (612.5, 37.5, 25),
        (962.5, 187.5, 25),
        (20, 45),
        (
            WATER,
            SETBACK,
        ),
    ),
    # Closures
    "closures": Route(
        RIVER,
        (0, 250, 900, 575),
        (77.5, 397.5, 45),
        (752.5, 427.5, 45),
        (35, 65),
        boxes=((225, 295, 310, 440), (405, 360, 490, 505), (570, 285, 625, 415)),
    ),
    "zigzag": Route(
        CENTRE,
        (55, 160, 735, 765),
        (187.5, 427.5, 50.0),
        (562.5, 332.5, 50.0),
        (40, 70),
        boxes=((270, 360, 325, 525), (400, 235, 465, 410)),
    ),
    "chicane": Route(
        CHECK,
        (195, 0, 930, 835),
        (387.5, 117.5, 45.0),
        (702.5, 712.5, 45.0),
        (40, 65),
        boxes=((385, 245, 545, 320), (535, 450, 765, 530)),
    ),
    "blocks": Route(
        ARENA,
        (10, 170, 920, 855),
        (157.5, 317.5, 45),
        (772.5, 707.5, 45),
        (35, 60),
        (SETBACK,),
        boxes=((300, 295, 375, 505), (550, 550, 640, 795)),
    ),
    "gates": Route(
        TARGET,
        (475, 0, 1000, 740),
        (952.5, 102.5, 45),
        (622.5, 592.5, 45),
        (35, 55),
        boxes=((805, 155, 945, 290), (609, 356, 772, 461)),
    ),
    "offset": Route(
        CENTRE,
        (0, 240, 760, 895),
        (92.5, 387.5, 55),
        (612.5, 747.5, 55),
        (40, 70),
        boxes=((210, 335, 305, 550), (392, 520, 496, 765), (533, 565, 558, 709)),
    ),
    # Relief
    "relief": ROUTES["relief"],
    "downhill": Route(
        TARGET, (0, 100, 930, 610), (107.5, 247.5, 90), (782.5, 462.5, 30), (30, 105)
    ),
    "summit": Route(TARGET, (0, 25, 980, 630), (832.5, 172.5, 35), (87.5, 482.5, 95), (30, 105)),
    "highbank": Route(RIVER, (325, 0, 750, 885), (472.5, 92.5, 30), (602.5, 737.5, 90), (25, 100)),
    "westhill": Route(
        CENTRE, (175, 65, 1000, 935), (322.5, 212.5, 40), (867.5, 787.5, 110), (35, 120)
    ),
    "descent": Route(
        CENTRE, (195, 255, 925, 1000), (777.5, 952.5, 115), (342.5, 402.5, 35), (30, 120)
    ),
    # Mixed
    "estuary": ROUTES["estuary"],
    "island": Route(
        CHECK,
        (295, 40, 955, 990),
        (807.5, 842.5, 50),
        (442.5, 187.5, 45),
        (35, 65),
        (
            WATER,
            SETBACK,
        ),
        boxes=((583, 455, 631, 503),),
        roofs=True,
    ),
    "dock": Route(
        CENTRE,
        (220, 135, 540, 925),
        (367.5, 282.5, 40),
        (392.5, 777.5, 45),
        (35, 55),
        (
            WATER,
            SETBACK,
        ),
        boxes=((332, 433, 365, 477),),
        roofs=True,
    ),
    "bank": Route(
        RIVER,
        (70, 220, 810, 675),
        (662.5, 367.5, 40),
        (217.5, 527.5, 45),
        (30, 55),
        (
            WATER,
            SETBACK,
        ),
        boxes=((292, 440, 314, 465),),
        roofs=True,
    ),
    "weave": Route(
        ARENA,
        (215, 90, 925, 770),
        (777.5, 622.5, 50),
        (362.5, 237.5, 45),
        (40, 65),
        (
            SETBACK,
            CANOPY,
        ),
        boxes=((469, 335, 555, 552),),
        roofs=True,
    ),
    "survey": Route(
        RIVER,
        (160, 15, 980, 440),
        (832.5, 257.5, 45),
        (307.5, 162.5, 45),
        (35, 65),
        (SETBACK,),
        via=((642.5, 232.5, 45), (472.5, 292.5, 50)),
        boxes=((490, 160, 595, 269),),
        roofs=True,
    ),
    # Patrol
    "patrol": ROUTES["patrol"],
    "sweep": Route(
        ARENA,
        (55, 65, 815, 765),
        (632.5, 212.5, 45),
        (202.5, 617.5, 50),
        (35, 60),
        via=((667.5, 432.5, 50), (437.5, 497.5, 45), (307.5, 587.5, 40)),
    ),
    "northloop": Route(
        RIVER,
        (35, 140, 835, 595),
        (182.5, 377.5, 45),
        (687.5, 447.5, 50),
        (35, 65),
        via=((392.5, 287.5, 40), (537.5, 427.5, 45)),
    ),
    "switchback": Route(
        TARGET,
        (530, 75, 1000, 680),
        (727.5, 532.5, 50),
        (677.5, 222.5, 45),
        (35, 60),
        via=((902.5, 427.5, 40), (737.5, 387.5, 45), (877.5, 237.5, 40)),
    ),
    "twobanks": Route(
        CENTRE,
        (0, 40, 705, 805),
        (112.5, 592.5, 55),
        (497.5, 187.5, 55),
        (40, 70),
        via=((402.5, 657.5, 45), (557.5, 472.5, 60), (392.5, 317.5, 50)),
    ),
    "rounds": Route(
        CHECK,
        (295, 0, 960, 700),
        (512.5, 102.5, 50),
        (812.5, 552.5, 55),
        (35, 65),
        via=((442.5, 282.5, 45), (647.5, 387.5, 50)),
    ),
    # Search
    "zurich": ROUTES["zurich"],
    "stadium": ROUTES["stadium"],
    # Comfort
    "comfort": Route(
        CHECK,
        (320, 65, 860, 895),
        (467.5, 212.5, 40),
        (712.5, 747.5, 45),
        (30, 60),
        (
            WATER,
            SETBACK,
        ),
    ),
    "pace": Route(
        CENTRE,
        (50, 65, 680, 845),
        (532.5, 697.5, 45),
        (197.5, 212.5, 50),
        (35, 60),
        (SETBACK,),
        boxes=((336, 319, 459, 495),),
    ),
    "cruise": Route(
        ARENA,
        (170, 285, 965, 1000),
        (317.5, 852.5, 45),
        (817.5, 432.5, 45),
        (35, 60),
        (SETBACK,),
    ),
    # Handoff
    "crossing": ROUTES["crossing"],
    "handover": Route(
        CHECK,
        (0, 30, 665, 865),
        (137.5, 177.5, 45),
        (517.5, 717.5, 50),
        (35, 60),
        (SETBACK,),
        boxes=((224, 283, 412, 409),),
    ),
    "join": Route(
        RIVER,
        (60, 5, 990, 580),
        (842.5, 152.5, 40),
        (207.5, 432.5, 40),
        (30, 60),
        (SETBACK,),
        boxes=((457, 213, 493, 421),),
    ),
    # Sensor
    "skyline": ROUTES["skyline"],
    "facades": Route(
        CHECK, (495, 50, 1000, 780), (872.5, 632.5, 45), (642.5, 197.5, 45), (35, 60), (SETBACK,)
    ),
    "forest": Route(
        TARGET,
        (395, 105, 970, 760),
        (822.5, 612.5, 40),
        (542.5, 252.5, 45),
        (35, 60),
        (
            CANOPY,
            SETBACK,
        ),
    ),
    # Refusal
    "negative": ROUTES["negative"],
    "missing": Route(
        CENTRE,
        (195, 10, 505, 925),
        (357.5, 777.5, 135),
        (342.5, 157.5, 135),
        (135, 135),
        search=True,
    ),
    "empty": Route(
        RIVER,
        (0, 130, 1000, 540),
        (867.5, 392.5, 155),
        (142.5, 277.5, 155),
        (155, 155),
        search=True,
        query="running track stadium",
    ),
    "courtyard": Route(
        CENTRE,
        (25, 100, 735, 820),
        (252.5, 697.5, 55),
        (517.5, 257.5, 55.0),
        (45, 70),
        (SETBACK,),
        roofs=True,
    ),
}


# The long demonstration reels include four-leg patrols and 1+ km detours.
# Give all of them the same 5 minute playback budget. Also publish whether
# each finished by 210 s. The independent timed benchmark uses its own limits.
SPEEDS = (URBAN_CRUISE, RAPID_CRUISE, FAST_CRUISE)
# Two different examples of each speed for each of the four route families.
SCHEDULE = {
    name: SPEEDS[i // 2]
    for group in ("bend", "corridor", "road", "fixed")
    for i, name in enumerate(FAMILIES[group])
}
GALLERY = {
    k: replace(r, speed=SCHEDULE.get(k, r.speed), timeout=300.0) for k, r in _PRESETS.items()
}


def expected_status(name):
    if name == "courtyard":
        return "no_path"
    if FAMILY.get(name) == "refusal":
        return "search_exhausted"
    return "arrived"


def projected(tile, point):
    """Swiss LV95 metres across tile edges. The z coordinate is not a key."""
    east, north = map(int, tile.split("-"))
    return 1000 * east + point[0], 1000 * north + point[1]
