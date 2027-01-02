"""Optional speed governor for a local, single-aircraft Zürich simulation.

The standard controller has headroom between its cruise set point and the
airframe limit. A mission can request a lower speed ceiling. Apply it before
planning and passing the state to the controller, never by clipping the log.
The frozen geography studies use the standard assembly in zurich_flights.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np

from .exploration import Search
from .rays import RayMemory
from .simulation import simulate
from .vision.urban import UrbanSensor
from .zurich_flights import CourtSensor, Patrol, scenario, urban_policy


def governed(limits, ceiling, initial_horizontal):
    """Limit headroom without weakening the original vehicle envelope."""
    if not (isfinite(ceiling) and limits.target <= ceiling <= limits.cruise):
        raise ValueError(f"cap must be in [{limits.target:g}, {limits.cruise:g}] m/s")
    if not (0 <= initial_horizontal <= ceiling):
        raise ValueError("launch velocity outside the requested speed range")
    return replace(limits, cruise=float(ceiling), nominal=limits.target)


def launch_scene(root, name, route, launch, viewer, variant, ceiling):
    if variant not in ("main", "no_follow"):
        raise ValueError("only normal flight or a corridor ablation supports a speed cap")
    scene = scenario(root, name, viewer, route=route)
    if variant == "no_follow":
        others = tuple(rule for rule in route.rules if rule.effect != "follow")
        scene = replace(scene, mission=replace(scene.mission, rules=others))
    limits = governed(scene.limits, ceiling, launch[1])
    yaw = scene.initial.yaw + np.deg2rad(launch[0])
    velocity = (launch[1] * np.cos(yaw), launch[1] * np.sin(yaw), 0.0)
    initial = replace(scene.initial, velocity=velocity, yaw=yaw, pitch=np.deg2rad(launch[2]))
    return replace(scene, limits=limits, initial=initial)


def fly_limited(
    root,
    models,
    name,
    variant="main",
    *,
    ceiling,
    route,
    launch=(0.0, 2.0, 0.0),
    viewer=True,
    seed=7,
    perturb=False,
    corridor_guide=False,
    chart=None,
    inspector=None,
    price_heading=False,
):
    """Use the original sensors, estimator, planner, tracker and goal test.

    A no-op ceiling equal to the original envelope is a regression check on
    this assembly. No control commands are edited after simulation.
    """
    scene = launch_scene(root, name, route, launch, viewer, variant, ceiling)
    policy = urban_policy(route, scene.limits)
    if price_heading:
        from .intent import priced_policy

        policy = priced_policy(policy, scene.limits)
    rays = RayMemory(scene.grid, policy.detail_radius) if policy.event_horizon else None
    eye = (CourtSensor if route.search else UrbanSensor)(
        scene, models, frames=5, seed=seed, perturb=perturb
    )
    guide = inspection = aerial = None
    follow = [r for r in scene.mission.rules if r.effect == "follow" and r.weight > 0]
    if len(follow) == 1 and (corridor_guide or chart):
        from .vision.chart import Chart, CorridorGuide
        from .vision.swath_map import SurveyMap

        aerial = chart if isinstance(chart, SurveyMap) else Chart(chart) if chart else None
        p = aerial.probability(route.tile, route.crop, follow[0].kind) if aerial else None
        if price_heading and p is not None:
            from .intent import HeadingGuide

            guide = HeadingGuide(scene.grid, follow[0], p, scene.mission, scene.limits)
        else:
            guide = CorridorGuide(scene.grid, follow[0], p)
        if isinstance(aerial, SurveyMap):
            guide.source_label = aerial.source_label
    if follow and inspector is not None:
        from .vision.inspection import InspectionHistory

        inspection = InspectionHistory(inspector)
    points = (*route.via, route.end)
    scan = None
    if route.search:
        eye.query = route.query
        scan = Search(route.query, points, turn_lead=min(35.0, 5 * route.speed))
    elif route.via:
        scan = Patrol(points)

    def observe(state, t):
        frame = eye(state, t)
        if inspection is not None:
            from .vision.camera import render
            from .vision.inspection import inspection_camera

            camera = inspection_camera(state)
            rgb = render(scene, camera).rgb
            if perturb:
                rng = np.random.default_rng(seed + round(t * 1000) + 99)
                rgb = np.clip(
                    rgb * rng.uniform(0.75, 1.25) + rng.normal(0, 6 / 255, rgb.shape), 0, 1
                ).astype(np.float32)
            frame = inspection.mix(scene.grid, state, t, camera, rgb, frame)
        observe.last_frame = eye.last_frame
        observe.detection = getattr(eye, "detection", None)
        if viewer and getattr(eye, "search_rgb", None) is not None:
            from io import BytesIO

            from PIL import Image

            buf = BytesIO()
            Image.fromarray(np.rint(eye.search_rgb * 255).astype(np.uint8)).save(
                buf, format="JPEG", quality=81
            )
            observe.nadir = buf.getvalue()
        if rays is not None:
            frame = replace(
                rays.intersect(frame),
                free_above=rays.update(state.position, frame.visible, frame.top),
            )
        observe.history_bytes = eye.history.nbytes + (rays.nbytes if rays is not None else 0)
        if inspection is not None:
            observe.history_bytes += sum(
                keys.nbytes + values.nbytes for _, keys, values in inspection.history
            )
            observe.history_bytes += inspection.in_view.nbytes
        return frame

    return simulate(
        scene,
        "urban-five",
        policy=policy,
        seed=seed,
        sensor=observe,
        search=scan,
        keep_maps=viewer,
        corridor_guide=guide,
        chart_digest=aerial.digest if aerial else None,
    )
