"""Evaluate the guarded survey in the same static Zürich point-mass plant.

The original evaluator is pinned by published study digests. This small
runner injects the alternative navigator and records every permission,
including successful renewals that never change the intended flight.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import numpy as np

from ..costs import CostVolume
from ..geometry import min_gap
from ..planner import NoPath
from ..rays import RayMemory
from ..simulation import MapTick, Run, Tick
from ..stitch import brake, turning_stop
from ..tracking import Command, Plant
from ..zurich_flights import scenario, urban_policy
from .line_guard import PERIOD, STEP, GuardedNavigator
from .swath import MappingPatrol
from .urban import UrbanSensor


def execute(root, net, route, seed, recorder):
    if route.rules or route.roofs or route.boxes or route.search:
        raise ValueError("only plain fixed-height surveys are supported")
    scene = scenario(root, "sweep-" + route.tile, viewer=False, route=route)
    policy = urban_policy(route, scene.limits)
    if policy.weights.forbidden or scene.mission.geofences(scene.grid).any():
        raise ValueError("do not omit a flight restriction")
    patrol = MappingPatrol(route.start, (*route.via, route.end))
    actor = GuardedNavigator(scene.grid, patrol.goal, scene.limits, policy, scene.mission)
    plant = Plant(scene.initial, scene.limits)
    run = Run(scene, "urban-five", seed, policy, search=patrol)
    sensor = UrbanSensor(scene, net, frames=5, seed=seed)
    rays = RayMemory(scene.grid, policy.detail_radius)
    agl = None
    last = scene.initial.position
    pending = ""
    stride = round(PERIOD / STEP)
    for step in range(int(scene.timeout / STEP + 1e-7) + 1):
        time = step * STEP
        state = plant.state
        here = state.position
        # Evaluation only. Neither the planner nor the profile has this input.
        gap = min_gap(scene.grid, scene.top, last, here, scene.limits.radius)
        reason = ""
        if not isfinite(gap):
            reason = "outside"
        elif gap <= 0:
            reason = "collision"
        elif pending:
            done = (
                run.stop_reference is None or time >= run.stop_time + run.stop_reference.duration
            )
            if (
                done
                and np.linalg.norm(state.velocity) < 0.15
                and np.linalg.norm(plant.acceleration) < 0.25
            ):
                reason = pending
        elif patrol.locked and actor.arrived(state, time):
            reason = "arrived"
        elif step % stride == 0:
            frame = sensor(state, time)
            recorder(scene, state, time, sensor)
            if policy.event_horizon:
                frame = replace(
                    rays.intersect(frame), free_above=rays.update(here, frame.visible, frame.top)
                )
            update = patrol.update(state, time, sensor, actor.arrived(state, time))
            if update:
                actor.retarget(patrol.goal, update, guide=patrol.guide)
            m, change = actor.memory.ingest(frame, time, here)
            agl = m.agl(here)
            stored = actor.memory.nbytes + sensor.history.nbytes + rays.nbytes
            run.maps.append(
                MapTick(
                    time,
                    np.empty((0, 5)),
                    np.empty(0, int),
                    np.empty((0, 2)),
                    int(change.new.sum()),
                    stored,
                )
            )
            try:
                revision = actor.decide(state, time, m, change)
                if revision:
                    run.revisions.append(revision)
            except NoPath as exc:
                pending = "perception_stop" if m.hold_reason else "no_path"
                run.stop_time = time
                run.detail = str(exc)
                ref, elapsed = actor.released(time)
                jet = (
                    ref.sample(elapsed)
                    if ref
                    else (np.asarray(here), np.asarray(state.velocity), plant.acceleration)
                )
                env = CostVolume(
                    m, scene.limits, policy.weights, scene.mission, actor.hazard
                ).envelope
                run.stop_reference = turning_stop(jet, env) or brake(jet, env)
        ref, elapsed = actor.released(time)
        desired = ref.sample(elapsed)[0] if ref else np.asarray(here)
        command = None
        if not reason:
            if pending and run.stop_reference is not None:
                desired = run.stop_reference.sample(time - run.stop_time)[0]
                command = actor.track(state, time, run.stop_reference, run.stop_time)
            elif pending:
                desired = np.asarray(here)
                command = Command(np.zeros(3), 0.0)
            else:
                command = actor.control(state, time)
        run.ticks.append(
            Tick(
                time,
                state,
                desired,
                plant.acceleration.copy(),
                agl,
                gap,
                command.velocity if command else np.zeros(3),
                command.yaw_rate if command else 0.0,
            )
        )
        if reason:
            run.status = reason
            break
        last = here
        plant.step(command, STEP)
    run.proposals = actor.proposals
    return run, actor.checks, actor.failures
