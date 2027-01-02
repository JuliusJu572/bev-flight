"""Demos on five Zürich tiles. Routes are predefined, target coordinates are not."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import atan2
from pathlib import Path

import numpy as np

from .airframe import RAPID_CRUISE, URBAN_CRUISE
from .exploration import Search
from .mission import Mission, Rule
from .model import Land
from .navigation import Policy
from .rays import RayMemory
from .simulation import simulate
from .vision.city_renderer import load_mesh_tile
from .vision.urban import UrbanSensor
from .zurich import ARENA, CENTRE, CHECK, RIVER, TARGET, mount

WATER = Rule(Land.WATER, "follow", 3.2, 14.0)
ROAD = Rule(Land.ROAD, "follow", 3.2, 14.0)
SETBACK = Rule(Land.BUILDING, "avoid", 2.2, 9.0)
CANOPY = Rule(Land.TREE, "avoid", 0.55, 5.0)


@dataclass(frozen=True)
class Route:
    tile: str
    crop: tuple
    start: tuple
    end: tuple
    band: tuple
    rules: tuple = ()
    roofs: bool = False
    boxes: tuple = ()
    speed: float = URBAN_CRUISE
    search: bool = False
    via: tuple = ()
    query: str = "clay tennis courts"
    timeout: float = 210.0


ROUTES = {
    "zurich": Route(
        TARGET,
        (0, 695, 620, 1000),
        (482.5, 932.5, 125.0),
        (62.5, 932.5, 125.0),
        (125, 125),
        search=True,
    ),
    "stadium": Route(
        ARENA,
        (80, 230, 900, 885),
        (752.5, 532.5, 155.0),
        (172.5, 532.5, 155.0),
        (155, 155),
        search=True,
        query="running track stadium",
    ),
    "patrol": Route(
        ARENA,
        (50, 220, 865, 860),
        (242.5, 597.5, 45.0),
        (662.5, 367.5, 40.0),
        (35, 60),
        via=((297.5, 722.5, 40.0), (452.5, 617.5, 45.0)),
    ),
    "closures": Route(
        RIVER,
        (10, 125, 930, 570),
        (102.5, 352.5, 45.0),
        (747.5, 422.5, 45.0),
        (35, 65),
        boxes=((225, 295, 310, 440), (405, 360, 490, 505), (570, 285, 625, 415)),
    ),
    "relief": Route(
        RIVER, (250, 0, 955, 895), (542.5, 727.5, 90.0), (777.5, 162.5, 35.0), (30, 105)
    ),
    "negative": Route(
        TARGET,
        (350, 100, 1000, 550),
        (412.5, 302.5, 125.0),
        (902.5, 302.5, 125.0),
        (125, 125),
        search=True,
    ),
    "river": Route(
        RIVER,
        (10, 125, 910, 580),
        (102.5, 352.5, 30.0),
        (807.5, 332.5, 30.0),
        (25, 45),
        (WATER, SETBACK),
    ),
    "bend": Route(
        RIVER,
        (10, 125, 945, 745),
        (142.5, 582.5, 40.0),
        (752.5, 352.5, 40.0),
        (35, 60),
        (WATER, SETBACK),
    ),
    "canal": Route(
        CENTRE,
        (115, 5, 655, 800),
        (377.5, 82.5, 25.0),
        (352.5, 677.5, 25.0),
        (20, 40),
        (WATER, SETBACK),
        False,
        ((320.0, 205.0, 358.0, 260.0),),
    ),
    "grove": Route(
        ARENA,
        (85, 280, 800, 800),
        (222.5, 502.5, 25.0),
        (642.5, 577.5, 25.0),
        (25, 25),
        (CANOPY,),
    ),
    "campus": Route(
        ARENA,
        (125, 250, 805, 855),
        (297.5, 722.5, 45.0),
        (612.5, 377.5, 45.0),
        (40, 55),
        (SETBACK,),
        True,
    ),
    "crossing": Route(
        ARENA,
        (40, 300, 875, 850),
        (152.5, 567.5, 25.0),
        (722.5, 567.5, 25.0),
        (25, 50),
        (SETBACK,),
    ),
    "skyline": Route(
        CENTRE, (45, 135, 745, 695), (212.5, 297.5, 35.0), (542.5, 432.5, 35.0), (30, 65)
    ),
    "comfort": Route(
        CHECK,
        (175, 0, 875, 770),
        (352.5, 82.5, 35.0),
        (652.5, 602.5, 35.0),
        (30, 60),
        (WATER, SETBACK),
    ),
    "estuary": Route(
        CHECK,
        (165, 0, 875, 785),
        (352.5, 82.5, 45.0),
        (652.5, 602.5, 45.0),
        (35, 65),
        (WATER, SETBACK),
        True,
    ),
}


def scenario(root: Path, name, viewer=True, *, rules=True, route=None, legacy=False):
    route = route or ROUTES[name]
    tile = load_mesh_tile(root, route.tile, crop=route.crop, viewer=viewer)
    survey = ()
    if route.roofs:
        from .vision.mosaic import read_roofs

        prohibited = read_roofs(root, route.tile, route.crop) | (tile.semantic == Land.BUILDING)
        survey = tuple(np.flatnonzero(prohibited).tolist())
    # Toggle only the preference cost. Published hard fences remain active.
    active = route.rules if rules else tuple(r for r in route.rules if r.effect == "exclude")
    mission = Mission(active, route.boxes, survey)
    first = route.via[0] if route.via else route.end
    yaw = atan2(first[1] - route.start[1], first[0] - route.start[0])
    return mount(
        tile,
        route.start,
        route.end,
        name=name,
        mission=mission,
        z_band=route.band,
        clearance=0.0,
        yaw=yaw,
        speed=2.0,
        cruise=route.speed,
        timeout=route.timeout,
        legacy=legacy,
        datum_m=json.loads((root / route.tile.removesuffix("+2") / "tile.json").read_text())[
            "datum_m"
        ],
    )


class CourtSensor(UrbanSensor):
    detection = None
    grounder = None

    def __call__(self, state, time):
        from .vision.camera import render, rig
        from .vision.courts import clay_courts, track_stadium

        frame = super().__call__(state, time)
        cam = rig(state, 384, 256)[1]
        image = render(self.scene, cam)
        if self.perturb:
            rng = np.random.default_rng(self.seed + round(time * 1000) + 5734)
            image.rgb = np.clip(
                image.rgb * rng.uniform(0.85, 1.15) + rng.normal(0, 0.012, image.rgb.shape), 0, 1
            ).astype(np.float32)
        if self.grounder is None:
            detector = {"clay tennis courts": clay_courts, "running track stadium": track_stadium}[
                self.query
            ]
            self.detection = detector(cam, image)
        else:
            from .vision.grounding import GroundingView

            self.detection = self.grounder(cam, GroundingView.observed(image), time)
        self.search_rgb = image.rgb
        return frame


class Patrol:
    """Each intermediate waypoint needs the ordinary hover test before advancing."""

    def __init__(self, points):
        self.waypoints = points
        self.goal = points[0]
        self.leg = 0
        self.events = []
        self.locked = False
        self.prompt = "checkpoint patrol"

    def update(self, state, time, sensor, reached):
        reason = None
        if reached and self.leg < len(self.waypoints) - 1:
            self.leg += 1
            self.goal = self.waypoints[self.leg]
            self.locked = self.leg == len(self.waypoints) - 1
            reason = "checkpoint"
        self.events.append(
            dict(
                time=time,
                goal=self.goal,
                leg=self.leg,
                locked=self.locked,
                hits=self.leg,
                required=len(self.waypoints) - 1,
                det=None,
                reason=reason,
            )
        )
        return reason


def urban_policy(route, limits, *, smooth=True, legacy=False):
    """Choose the same policy for all routes with the same task geometry.

    Price an unmade climb only when its minimum time exceeds the forward
    preview horizon. On a corridor, price short prefixes together with
    the cost of pausing away from the water. No group ID,
    reference terrain, labels, or trajectory data enter the choice.
    """
    dz = route.end[2] - route.start[2]
    duration = abs(dz) / (limits.climb if dz > 0 else limits.descend)
    long_vertical = duration > 75 / route.speed
    corridor = any(r.effect == "follow" for r in route.rules)
    constrained = route.band[0] == route.band[1] or long_vertical
    policy = Policy(
        detail_radius=225.0,
        smooth_handoff=smooth,
        heuristic_weight=1.18,
        altitude_reserve=0.10,
        horizon_penalty=0.0 if constrained else 20.0,
        refine_after=8_000,
        revisit_detours=True,
    )
    if long_vertical and dz > 0:
        policy = replace(
            policy,
            weights=replace(policy.weights, climb_lead=0.52, unknown=0.08),
            horizon_penalty=11.0,
            horizon_distance=70.0,
            occlusion_penalty=3.0,
        )
    elif corridor:
        policy = replace(
            policy,
            weights=replace(policy.weights, unknown=0.07),
            horizon_penalty=29.0,
            corridor_dwell=2.5,
            progress_window=80.0,
            horizon_distance=65.0,
            occlusion_penalty=2.0,
        )
    selected = policy.for_limits(limits, search=route.search)
    if legacy:
        return selected
    p = selected.rolling()
    if limits.target > RAPID_CRUISE:
        p = replace(p, peak_window_scale=0.65)
    if limits.target > 9:
        if long_vertical:
            # A one-cell climb is slow on the discrete graph. Scale the
            # *proxy* cost of the apparent graph-speed step. Measured jerk,
            # acceleration and the continuous flight limits are unchanged.
            w = replace(
                p.weights, turn=0.55, comfort=p.weights.comfort * (7.0 / limits.target) ** 2
            )
            p = replace(p, weights=w, refine_after=1200)
        else:
            scales = replace(p.weights.scales, speed=(5.0, 6.0, 2.5), transition=7.5)
            p = replace(p, weights=replace(p.weights, turn=0.6, scales=scales))
    return p


def fly(
    root,
    models,
    name,
    variant="main",
    *,
    viewer=True,
    observer=None,
    route=None,
    launch=(0.0, 2.0, 0.0),
    seed=7,
    perturb=False,
    observation_filter=None,
    proximity=None,
    progress_guard=True,
    grounder=None,
    pace_experiment=None,
    refresh_on_change=False,
    legacy=False,
    instruction=None,
    box_detector=None,
    require_box=False,
    inspector=None,
    chart=None,
    corridor_guide=False,
    express_links=True,
    carry_cruise=True,
    terminal_view=True,
    consensus=False,
    cue_geometry=False,
    turn_preview=False,
    pan=False,
    pan_min_support=0.40,
):
    """Run a simulated task. Optional ablations see only the returned map.

    The observation filter cannot change the simulator's reference geometry.
    The proximity override affects the soft distance term, never contact.
    """
    if variant not in ("main", "plain", "one", "raw", "fast", "no_follow"):
        raise ValueError("unknown comparison")
    route = route or ROUTES[name]
    if legacy:
        route = replace(
            route,
            rules=tuple(
                replace(r, buffer=0.0) if r.effect == "follow" else r for r in route.rules
            ),
        )
    scene = scenario(root, name, viewer, rules=variant != "plain", route=route, legacy=legacy)
    if variant == "no_follow":
        # A paired intervention. Keep the building cost, hard zones and
        # frontier policy identical while removing the corridor preference.
        others = tuple(rule for rule in route.rules if rule.effect != "follow")
        scene = replace(scene, mission=replace(scene.mission, rules=others))
    yaw = scene.initial.yaw + np.deg2rad(launch[0])
    velocity = (launch[1] * np.cos(yaw), launch[1] * np.sin(yaw), 0.0)
    scene = replace(
        scene,
        initial=replace(scene.initial, velocity=velocity, yaw=yaw, pitch=np.deg2rad(launch[2])),
    )
    sensor = (CourtSensor if route.search else UrbanSensor)(
        scene, models, frames=1 if variant == "one" else 5, seed=seed, perturb=perturb
    )
    guide = None
    forecast = None
    if chart is not None or corridor_guide:
        from .vision.chart import Chart, CorridorGuide

        forecast = Chart(chart) if chart is not None else None
        follow = [r for r in scene.mission.rules if r.effect == "follow" and r.weight > 0]
        if len(follow) == 1:
            r = follow[0]
            p = forecast.probability(route.tile, route.crop, r.kind) if forecast else None
            guide = CorridorGuide(scene.grid, r, p)
    extra = None
    if (
        instruction is None
        and inspector is not None
        and any(r.effect == "follow" and r.weight > 0 for r in scene.mission.rules)
    ):
        from .vision.inspection import InspectionHistory

        extra = InspectionHistory(inspector)
    points = (*route.via, route.end)
    if grounder is not None and not route.search:
        raise ValueError("a visual detector requires survey legs")
    if instruction is not None:
        from .instructions import CuePilot

        if route.search or route.via or grounder is not None or launch[0]:
            raise ValueError("relative command needs its own survey bearing")
        reach = float(np.linalg.norm(np.subtract(route.end[:2], route.start[:2])))
        scan = CuePilot(
            instruction,
            scene.grid,
            scene.initial,
            reach,
            route.speed,
            detector=box_detector,
            require_box=require_box,
            inspector=inspector,
            chart=forecast.probability(route.tile, route.crop, instruction.cue)
            if forecast
            else None,
            consensus=consensus,
            geometry=cue_geometry,
            turn_preview=turn_preview,
            pan=pan,
            pan_min_support=pan_min_support,
        )
        scan.record_views = bool(viewer and (box_detector is not None or pan))
    elif route.search:
        sensor.query = route.query
        sensor.grounder = grounder
        scan = Search(route.query, points, turn_lead=min(35.0, 5 * route.speed))
    elif route.via:
        scan = Patrol(points)
    else:
        scan = None
    policy = urban_policy(route, scene.limits, smooth=variant != "raw", legacy=legacy)
    if not express_links or not carry_cruise or not terminal_view:
        policy = replace(
            policy,
            express_links=express_links,
            carry_cruise=carry_cruise,
            terminal_view=terminal_view,
        )
    rays = RayMemory(scene.grid, policy.detail_radius) if policy.event_horizon else None
    if variant == "fast":
        policy = replace(policy, steady_speed=False, weights=replace(policy.weights, comfort=0))

    if refresh_on_change:
        policy = replace(policy, refresh_on_change=True)
    if pace_experiment == "early":
        policy = replace(policy, renewal_lead=2.15)
    elif pace_experiment == "delayed":
        policy = replace(policy, renewal_lead=2.15, renewal_delay=2.0, renewal_speed=3.0)
    elif pace_experiment == "wide":
        policy = replace(policy, peak_window_scale=1.6)
    elif pace_experiment is not None:
        raise ValueError("unknown pacing experiment")
    if not progress_guard:
        policy = replace(policy, progress_window=0.0)
    if proximity is not None:
        policy = replace(policy, weights=replace(policy.weights, proximity=proximity))

    def with_trace(state, t):
        frame = sensor(state, t)
        if observation_filter is not None:
            frame = observation_filter(frame)
        if instruction is not None or extra is not None:
            cam = rgb = None
            optical = None
            if extra is not None or (
                (box_detector is not None or inspector is not None) and scan.leg < 0
            ):
                from .vision.camera import render
                from .vision.inspection import inspection_camera

                # Separate oblique RGB inspection camera. The shallow
                # forward view misses near rooftops at typical survey heights.
                optical = state if extra is not None else scan.inspection_pose(state, t, frame)
                cam = inspection_camera(optical)
                rgb = render(scene, cam).rgb
                if perturb:
                    gen = np.random.default_rng(seed + round(t * 1000) + 99)
                    rgb = np.clip(
                        rgb * gen.uniform(0.75, 1.25) + gen.normal(0, 6 / 255, rgb.shape), 0, 1
                    ).astype(np.float32)
            if extra is not None:
                frame = extra.mix(scene.grid, state, t, cam, rgb, frame)
            else:
                frame = scan.observe(state, t, frame, cam, rgb, optical=optical)
        if rays is not None:
            # Intersect independent static bounds before retiring ray-only cells.
            # Derive new rays only from raw direct returns, never chained rays.
            frame = replace(
                rays.intersect(frame),
                free_above=rays.update(state.position, frame.visible, frame.top),
            )
        if observer is not None:
            observer(scene, state, t, sensor)
        with_trace.last_frame = sensor.last_frame
        with_trace.detection = getattr(sensor, "detection", None)
        with_trace.history_bytes = sensor.history.nbytes + (rays.nbytes if rays is not None else 0)
        history = scan.inspection if instruction is not None else extra
        if history is not None:
            with_trace.history_bytes += sum(
                keys.nbytes + values.nbytes for _, keys, values in history.history
            )
        if history is not None and history.in_view is not None:
            with_trace.history_bytes += history.in_view.nbytes
        if instruction is not None and scan.chart is not None:
            with_trace.history_bytes += scan.chart.nbytes
        if viewer and getattr(sensor, "search_rgb", None) is not None:
            from io import BytesIO

            from PIL import Image

            buf = BytesIO()
            Image.fromarray(np.rint(sensor.search_rgb * 255).astype(np.uint8)).save(
                buf, format="JPEG", quality=81
            )
            with_trace.nadir = buf.getvalue()
        return frame

    return simulate(
        scene,
        "urban-one" if variant == "one" else "urban-five",
        policy=policy,
        seed=seed,
        sensor=with_trace,
        search=scan,
        corridor_guide=guide,
        chart_digest=forecast.digest if forecast else None,
        keep_maps=viewer,
    )
