"""Closed-loop comparison of motion controllers on static urban routes.

This small test stand accepts an explicit navigator / tracker pair. It leaves
the historical simulation and its locked protocol intact. It supports stops,
closures, altitude changes and a probability map. Open-ended visual queries
continue to use the main simulation. A parity check replays the old components
here and requires every position, command, revision and map size to match.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np

from .costs import CostVolume
from .geometry import crossed_cells, min_gap
from .governor import launch_scene
from .intent import HeadingGuide, priced_policy
from .interval import IntervalTracker
from .navigation import Navigator
from .planner import NoPath
from .rays import RayMemory
from .simulation import MapTick, Run, Tick, pack_band, pack_evidence
from .stitch import brake
from .tracking import Command, Plant
from .vision.chart import Chart, CorridorGuide
from .vision.swath_map import SurveyMap
from .vision.urban import UrbanSensor
from .zurich_flights import Patrol, urban_policy

STEP = 0.1
STRIDE = 10


def _evaluate(scene, prohibited, last, here):
    gap = min_gap(scene.grid, scene.top, last, here, scene.limits.radius)
    if not isfinite(gap):
        return gap, "outside"
    if gap <= 0:
        return gap, "collision"
    if prohibited is not None and any(
        prohibited[y, x]
        for x, y, _, _ in crossed_cells(scene.grid, last, here, scene.limits.radius)
    ):
        return gap, "zone_violation"
    return gap, ""


def _map_record(run, actor, eye, rays, m, change, here, t, viewer):
    memory = actor.memory.nbytes + eye.history.nbytes + rays.nbytes
    if actor.corridor_guide:
        memory += actor.corridor_guide.nbytes
    record = MapTick(
        t, np.empty((0, 5)), np.empty(0, int), np.empty((0, 2)), int(change.new.sum()), memory
    )
    if viewer:
        mask = m.known
        record.cells = np.column_stack(
            (np.flatnonzero(mask), m.ground[mask], m.top[mask], m.labels[mask], m.approx[mask])
        )
        record.visible = np.flatnonzero(m.visible)
        free = np.isfinite(m.free_above) & ~mask
        record.air = np.column_stack((np.flatnonzero(free), m.free_above[free]))
        record.views = eye.last_frame
        record.evidence = pack_evidence(m, run.scene, position=here, topology=True)
        record.band = pack_band(
            m, here[2], run.scene.limits.radius, actor.policy.weights.influence
        )
    run.maps.append(record)


def _update(run, actor, eye, rays, plant, t, viewer):
    state, scene = plant.state, run.scene
    frame = eye(state, t)
    obs = replace(
        rays.intersect(frame), free_above=rays.update(state.position, frame.visible, frame.top)
    )
    if run.search is not None:
        event = run.search.update(state, t, eye, actor.arrived(state, t))
        if event:
            actor.retarget(run.search.goal, event)
    m, change = actor.memory.ingest(obs, t, state.position)
    _map_record(run, actor, eye, rays, m, change, state.position, t, viewer)
    pending = ""
    try:
        rev = actor.decide(state, t, m, change)
        if rev is not None:
            run.revisions.append(rev)
    except NoPath as exc:
        pending = "perception_stop" if m.hold_reason else "no_path"
        run.stop_time, run.detail = t, str(exc)
        last = actor.revision
        src = (
            last.reference.sample(t - last.time)
            if last
            else (np.asarray(state.position), np.asarray(state.velocity), plant.acceleration)
        )
        env = CostVolume(
            m, scene.limits, actor.policy.weights, scene.mission, actor.hazard
        ).envelope
        run.stop_reference = brake(src, env)
    return m.agl(state.position), pending


def _stopped(run, plant, t):
    if run.stop_reference is not None and t < run.stop_time + run.stop_reference.duration:
        return False
    return (
        np.linalg.norm(plant.state.velocity) < 0.15 and np.linalg.norm(plant.acceleration) < 0.25
    )


def _control(run, actor, state, t, pending, status):
    if pending:
        if run.stop_reference is not None:
            goal = run.stop_reference.sample(t - run.stop_time)[0]
            return goal, actor.track(state, t, run.stop_reference, run.stop_time)
        return np.asarray(state.position), Command(np.zeros(3), 0.0)
    ref = actor.revision
    goal = ref.reference.sample(t - ref.time)[0] if ref else np.asarray(state.position)
    return goal, (Command(np.zeros(3), 0.0) if status else actor.control(state, t))


def _integrate(run, actor, eye, viewer):
    scene = run.scene
    plant = Plant(scene.initial, scene.limits)
    rays = RayMemory(scene.grid, actor.policy.detail_radius)
    # Only the evaluator sees these masks.
    prohibited = scene.mission.field(
        scene.grid, scene.semantic, np.ones(scene.grid.shape, bool)
    ).blocked
    prohibited |= np.isin(scene.semantic, actor.policy.weights.forbidden)
    if not prohibited.any():
        prohibited = None
    last = scene.initial.position
    agl = None
    pending = ""
    for step in range(int(scene.timeout / STEP + 1e-7) + 1):
        t = step * STEP
        state = plant.state
        gap, status = _evaluate(scene, prohibited, last, state.position)
        if not status:
            if pending:
                if _stopped(run, plant, t):
                    status = pending
            elif (not run.search or run.search.locked) and actor.arrived(state, t):
                status = "arrived"
            elif step % STRIDE == 0:
                agl, pending = _update(run, actor, eye, rays, plant, t, viewer)
        goal, cmd = _control(run, actor, state, t, pending, status)
        run.ticks.append(
            Tick(t, state, goal, plant.acceleration.copy(), agl, gap, cmd.velocity, cmd.yaw_rate)
        )
        if status:
            run.status = status
            break
        last = state.position
        plant.step(cmd, STEP)
    run.proposals = actor.proposals
    return run


def test_route(
    root,
    net,
    name,
    route,
    launch,
    *,
    ceiling,
    seed,
    perturb=False,
    chart=None,
    priced=True,
    viewer=False,
    navigator=Navigator,
    interval=True,
):
    """Simulate ordinary waypoint tasks. No task name is passed to the pilot."""
    if route.search:
        raise ValueError("use the visual query simulator for open-ended search")
    scene = launch_scene(root, name, route, launch, viewer, "main", ceiling)
    policy = urban_policy(route, scene.limits)
    if priced:
        policy = priced_policy(policy, scene.limits)
    if not policy.event_horizon:
        raise ValueError("a static urban route needs a rolling horizon")
    eye = UrbanSensor(scene, net, frames=5, seed=seed, perturb=perturb)
    patrol = Patrol((*route.via, route.end)) if route.via else None
    actor = navigator(
        scene.grid, patrol.goal if patrol else scene.goal, scene.limits, policy, scene.mission
    )
    if interval:
        actor.tracker = IntervalTracker(scene.limits, follow_course=True, period=STEP)
    follow = [r for r in scene.mission.rules if r.effect == "follow" and r.weight > 0]
    if len(follow) > 1 or (not follow and chart is not None):
        raise ValueError("a guide needs exactly one follow rule")
    source = None
    if follow:
        posterior = None
        if chart is not None:
            source = chart if isinstance(chart, SurveyMap) else Chart(chart)
            posterior = source.probability(route.tile, route.crop, follow[0].kind)
        actor.corridor_guide = (
            HeadingGuide(scene.grid, follow[0], posterior, scene.mission, scene.limits)
            if priced and posterior is not None
            else CorridorGuide(scene.grid, follow[0], posterior)
        )
        if isinstance(source, SurveyMap):
            actor.corridor_guide.source_label = source.source_label
    run = Run(
        scene,
        "urban-five",
        seed,
        policy,
        search=patrol,
        corridor_guide=actor.corridor_guide,
        chart_digest=source.digest if source else None,
    )
    return _integrate(run, actor, eye, viewer)
