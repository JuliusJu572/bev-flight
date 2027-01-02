"""Fly a camera-only recognition task with the Zürich range-assisted simulator.

Only the simulator adapter sees a Scene. The recognizer's interface is pose,
timestamp, paired RGB, sparse measurements and local estimated columns.
Survey labels, orthophoto files and precomputed semantic maps are excluded.
"""

from __future__ import annotations

from dataclasses import replace
from math import cos, hypot, sin

import numpy as np

from .instructions import CuePilot
from .rays import RayMemory
from .simulation import simulate
from .vision.camera import render
from .vision.rig_pair import STRIDE, CausalRig, Packet, full_rig
from .vision.urban_features import anchors
from .world import visibility
from .zurich import IDS
from .zurich_flights import scenario, urban_policy


def acquire(scene, state, seed, perturb=False, *, audit=None):
    """A single shutter time, two optical axes. Separate scoring and input channels."""
    images = [render(scene, c) for c in full_rig(state)]
    pick = slice(STRIDE // 2, None, STRIDE)
    z = np.stack([im.depth[pick, pick] for im in images]).astype(np.float32)
    rgb = np.rint(255 * np.stack([im.rgb for im in images])).clip(0, 255).astype(np.uint8)
    if perturb:
        gen = np.random.default_rng(seed + 4932)
        gain = gen.uniform(0.75, 1.25, (2, 1, 1, 1)).astype(np.float32)
        noise = gen.standard_normal(rgb.shape, dtype=np.float32)
        rgb = np.clip(rgb * gain + 6 * noise, 0, 255).astype(np.uint8)
    y, x = np.nonzero(visibility(scene, state))
    drift = np.random.default_rng(seed).uniform(-0.75, 0.75, len(x))
    data = Packet(rgb, anchors(z), x, y, (scene.top[y, x] + drift).astype(np.float32))
    if audit is not None:
        # Copy these to a different sink. Neither dense channel is in the policy API.
        audit(z, np.stack([im.semantic[pick, pick] for im in images]).astype(np.uint8))
    return data


def launch(root, name, request, viewer=False):
    route = request.route()
    scene = scenario(root, name, viewer, route=route)
    yaw = scene.initial.yaw
    velocity = (2 * cos(yaw), 2 * sin(yaw), 0.0)
    return replace(scene, initial=replace(scene.initial, velocity=velocity, pitch=0.0))


def pilot_args(scene, request):
    r = request.route()
    reach = hypot(r.start[0] - r.end[0], r.start[1] - r.end[1])
    return request.order, scene.grid, scene.initial, reach, r.speed


def fly(scene, request, net, pilot=None, *, source=None, viewer=False):
    """Run the full controller. With no recognizer, fly the whole exploration leg."""
    if pilot is None:
        pilot = CuePilot(*pilot_args(scene, request), turn_preview=True)
    if pilot.pan or pilot.chart is not None:
        raise ValueError("paired study has rigid cameras and no aerial prior")
    policy = urban_policy(request.route(), scene.limits)
    rays = RayMemory(scene.grid, policy.detail_radius)
    sensing = CausalRig(net, scene.grid)

    def observe(state, t):
        if source is not None and pilot.leg < 0:
            packet = source(state, t)
        else:
            packet = acquire(scene, state, request.seed + round(t * 1000), request.perturb)
        result = sensing.update(state, t, packet)
        frame = result.columns.observation(scene.grid)
        if pilot.leg < 0 and hasattr(pilot, "paired"):
            pilot.paired(state, t, packet, result)
        labels = result.probability.argmax(1)
        observe.last_frame = (
            packet.pixels()[:, 16:80].astype(np.float32) / 255,
            np.where(labels == len(IDS), 0, result.depth)[:, 16:80],
            np.append(IDS, np.uint8(0))[labels][:, 16:80],
        )
        observe.detection = None
        observe.history_bytes = (
            sensing.history.nbytes + rays.nbytes + getattr(pilot, "buffer_bytes", 0)
        )
        return replace(
            rays.intersect(frame), free_above=rays.update(state.position, frame.visible, frame.top)
        )

    return simulate(
        scene,
        "urban-five",
        policy=policy,
        seed=request.seed,
        sensor=observe,
        search=pilot,
        keep_maps=viewer,
    )
