"""Optional aerial corroboration for conditional simulation commands.

Identical kinematics to the original study. An oblique view and a static
RGB prior can independently support an ambiguous roof at longer range.
This module does not import reference map labels or the scoring function.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .instructions import CuePilot, local_support
from .model import Land
from .rays import RayMemory
from .simulation import simulate
from .vision.camera import render
from .vision.chart import Chart
from .vision.inspection import inspection_camera
from .vision.urban import UrbanSensor
from .zurich_flights import scenario, urban_policy


def roof_score(grid, pose, frame, prob, visible_rgb, chart):
    """Only a *live*, in-frame, range-supported cell can become a proposal."""
    gx, gy = grid.axes()
    dx = gx[None] - pose.position[0]
    dy = gy[:, None] - pose.position[1]
    ahead = dx * np.cos(pose.yaw) + dy * np.sin(pose.yaw)
    across = np.abs(dx * np.sin(pose.yaw) - dy * np.cos(pose.yaw))
    present = frame.visible & visible_rgb & (frame.posterior.count >= 2)
    within = present & (ahead >= 16.0) & (ahead <= 175.0) & (across <= 0.88 * ahead)
    nearby = local_support(chart)
    support = local_support(prob)
    score = 0.5 * prob + 0.35 * chart + 0.15 * nearby
    corroborated = (chart >= 0.65) & (nearby >= 0.38) & (prob >= 0.32) & (support >= 0.16)
    valid = within & corroborated & (score >= 0.50)
    return valid, score, support, score - 0.001 * ahead - 0.0025 * across


class ActivePilot(CuePilot):
    """Secondary confirmation retains a separate, pose-spaced vote window."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.corroborated = []
        self.secondary = False
        self.windows = []

    def observe(self, state, time, frame, camera=None, rgb=None, *, optical=None):
        raw = frame.semantic[..., self.order.cue]
        mixed = super().observe(state, time, frame, camera, rgb, optical=optical)
        if self.leg >= 0 or self.order.cue != Land.BUILDING:
            return mixed
        prob = mixed.semantic[..., Land.BUILDING]
        mask, score, support, rank = roof_score(
            self.grid, optical or state, mixed, prob, self.inspection.in_view, self.chart
        )
        self.corroborated = [entry for entry in self.corroborated if time - entry[0] <= 5.0]
        if self.votes and self.votes[-1][0] == time:
            self.corroborated.append((time, mask, self.votes[-1][2]))
        n = sum((m for _, m, _ in self.corroborated), start=np.zeros(self.grid.shape, np.int16))
        self.secondary = False
        hits = int(n[mask].max(initial=0))
        self.windows.append((time, int(mask.sum()), hits))
        if hits < self.minimum_votes or self.hits >= self.minimum_votes:
            return mixed
        eligible = mask & (n >= self.minimum_votes)
        j, i = np.unravel_index(np.argmax(np.where(eligible, rank, -np.inf)), mask.shape)
        self.secondary = True
        self.hits = self.minimum_votes
        self.candidate = dict(
            point=(*self.grid.centre(i, j), float(mixed.posterior.mean[j, i])),
            score=float(score[j, i]),
            base=float(raw[j, i]),
            verified=float(prob[j, i]),
            support=float(support[j, i]),
            box=0.0,
            peak_box=0.0,
            geometry_check=True,
            observed=float(prob[j, i]),
            chart=float(self.chart[j, i]),
            source="BEV+oblique+chart+roof",
            cue="building",
        )
        return mixed

    def _save_confirmation(self):
        if not self.secondary:
            return super()._save_confirmation()
        primary = self.votes
        try:
            self.votes = self.corroborated
            super()._save_confirmation()
        finally:
            self.votes = primary


def fly_active(root, net, request, inspector, prior: Chart, *, name="command", viewer=False):
    """Reuse the baseline simulator without changing its frozen policy files."""
    route = request.route()
    scene = scenario(root, name, viewer, route=route)
    # Match launch velocity and pitch exactly to the standard command runner.
    yaw = scene.initial.yaw
    velocity = (2 * np.cos(yaw), 2 * np.sin(yaw), 0.0)
    scene = replace(scene, initial=replace(scene.initial, velocity=velocity, pitch=0.0))
    order = request.order
    sensor = UrbanSensor(scene, net, frames=5, seed=request.seed, perturb=request.perturb)
    policy = urban_policy(route, scene.limits)
    rays = RayMemory(scene.grid, policy.detail_radius)
    forecast = prior.probability(route.tile, route.crop, order.cue)
    scan = ActivePilot(
        order,
        scene.grid,
        scene.initial,
        float(np.linalg.norm(np.subtract(route.end[:2], route.start[:2]))),
        route.speed,
        inspector=inspector,
        chart=forecast,
        geometry=True,
        turn_preview=True,
        pan=True,
        pan_min_support=0.65 if order.cue == Land.ROAD else 0.40,
    )
    scan.record_views = viewer

    def observe(state, t):
        frame = sensor(state, t)
        if scan.leg < 0:
            optical = scan.inspection_pose(state, t, frame)
            cam = inspection_camera(optical)
            rgb = render(scene, cam).rgb
            if request.perturb:
                gen = np.random.default_rng(request.seed + round(t * 1000) + 99)
                rgb = np.clip(
                    rgb * gen.uniform(0.75, 1.25) + gen.normal(0, 6 / 255, rgb.shape), 0, 1
                ).astype(np.float32)
            frame = scan.observe(state, t, frame, cam, rgb, optical=optical)
        observe.last_frame = sensor.last_frame
        observe.detection = None
        sparse = sum(u.nbytes + v.nbytes for _, u, v in scan.inspection.history)
        support = scan.inspection.in_view
        if support is not None:
            sparse += support.nbytes
        observe.history_bytes = (
            sensor.history.nbytes
            + rays.nbytes
            + forecast.nbytes
            + sparse
            + sum(m.nbytes + b.nbytes for _, m, b in scan.votes)
            + sum(m.nbytes for _, m, _ in scan.corroborated)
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
        search=scan,
        chart_digest=prior.digest,
        keep_maps=viewer,
    )
