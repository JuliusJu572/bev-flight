"""Deterministic closed-loop evaluation. Only the sensor and scorer see truth."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path

import numpy as np

from .comfort import measured
from .costs import CostVolume, distance_field
from .exploration import Search
from .geometry import crossed_cells, min_gap
from .mapping import Observation, WorldMap
from .model import FlightState, Land
from .navigation import Navigator, Policy, Revision
from .planner import NoPath
from .stitch import brake
from .tracking import Command, Plant
from .trajectory import Trajectory
from .world import Scene, observe


@dataclass
class Tick:
    time: float
    state: FlightState
    reference: np.ndarray
    acceleration: np.ndarray
    agl: float | None
    clearance: float
    command: np.ndarray
    yaw_rate: float


@dataclass
class MapTick:
    time: float
    cells: np.ndarray  # flat index, ground, top, class, approximate
    visible: np.ndarray
    air: np.ndarray
    new: int
    stored_bytes: int
    views: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    evidence: bytes | None = None
    nadir: bytes | None = None
    band: bytes | None = None


def pack_band(m: WorldMap, z: float, radius: float, influence: float) -> bytes:
    """Visible cells at the aircraft's current z. 255 means occupied.

    1..254 are traversable. Encode closeness linearly, before squaring
    and weighting, so the thin outer edge is still visible in the player.
    """
    d = distance_field(m, np.array([z]), influence, radius)[0, m.visible]
    strength = np.ceil(254 * np.clip(1.0 - d / influence, 0.0, 1.0))
    return np.where(d <= 1e-8, 255, strength).astype(np.uint8).tobytes()


def pack_evidence(m: WorldMap, scene: Scene, *, position=None, topology=True) -> bytes:
    """Replay only. One 11-byte record per visible cell, in row-major order."""
    ids = (Land.OTHER, Land.BUILDING, Land.TREE, Land.WATER, Land.ROAD, Land.FIELD)
    region = m.visible
    data = np.empty((region.sum(), 11), np.uint8)
    data[:, :6] = np.rint(255 * np.clip(m.probs[region][:, ids], 0, 1))
    z = np.rint((m.mean[region] + 100) * 10).clip(0, 65535).astype(np.uint16)
    data[:, 6] = z & 255
    data[:, 7] = z >> 8
    data[:, 8] = np.rint(m.sigma[region] * 60).clip(0, 255)
    data[:, 9] = m.count[region]
    # Semantic preferences are separate from the current 3D risk band,
    # dynamic costs and hard constraints.
    task = scene.mission.field(
        m.grid,
        m.labels,
        m.known,
        probs=m.probs,
        approx=m.approx,
        class_bits=m.class_bits,
        probabilistic=True,
        observer_position=position,
        topology=topology,
        cost_only=True,
    )
    data[:, 10] = np.rint(task.cost[region] * 32).clip(0, 255)
    return data.tobytes()


@dataclass
class Run:
    scene: Scene
    mode: str
    seed: int
    policy: Policy
    ticks: list[Tick] = field(default_factory=list)
    maps: list[MapTick] = field(default_factory=list)
    revisions: list[Revision] = field(default_factory=list)
    status: str = "timeout"
    detail: str = ""
    stop_time: float | None = None
    stop_reference: Trajectory | None = None
    search: Search | None = None

    proposals: int = 0
    chart_digest: str | None = None
    corridor_guide: object | None = None

    def metrics(self) -> dict:
        from .heading import airframe_metrics, heading_metrics

        p = np.array([tick.state.position for tick in self.ticks])
        v = np.array([tick.state.velocity for tick in self.ticks])
        a = np.array([tick.acceleration for tick in self.ticks])
        error = p - np.array([tick.reference for tick in self.ticks])
        t = np.array([tick.time for tick in self.ticks])
        j = np.diff(a, axis=0) / np.diff(t)[:, None]
        gap = min(tick.clearance for tick in self.ticks)
        seams = [r.seam for r in self.revisions if r.seam]
        jump = np.array([s.after for s in seams]).reshape(-1, 3)
        cmd = np.array([t.command for t in self.ticks])
        delta = np.linalg.norm(np.diff(cmd, axis=0), axis=1)
        changes = np.searchsorted(t, [r.time for r in self.revisions if r.seam]).astype(int)
        switched = changes[(changes > 0) & (changes < len(t))] - 1
        return dict(
            scene=self.scene.name,
            mode=self.mode,
            seed=self.seed,
            status=self.status,
            time_s=float(t[-1]),
            stop_at_s=self.stop_time,
            stop_method=("C2" if self.stop_reference is not None else "zero request")
            if self.stop_time is not None
            else "",
            distance_m=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            goal_error_m=float(
                np.linalg.norm(p[-1] - (self.search.goal if self.search else self.scene.goal))
            ),
            min_gap_m=gap if isfinite(gap) else None,
            peak_switch_dp_m=float(jump[:, 0].max(initial=0.0)),
            peak_switch_dv_mps=float(jump[:, 1].max(initial=0.0)),
            peak_switch_da_mps2=float(jump[:, 2].max(initial=0.0)),
            peak_switch_command_step_mps=float(delta[switched].max(initial=0.0)),
            peak_command_step_mps=float(delta.max(initial=0.0)),
            min_z_m=float(p[:, 2].min()),
            peak_z_m=float(p[:, 2].max()),
            final_speed_mps=float(np.linalg.norm(v[-1])),
            peak_speed_mps=float(np.linalg.norm(v, axis=1).max()),
            peak_accel_mps2=float(np.linalg.norm(a, axis=1).max()),
            peak_jerk_mps3=float(np.linalg.norm(j, axis=1).max(initial=0.0)),
            tracking_rmse_m=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
            replans=max(0, len(self.revisions) - 1),
            observations=len(self.maps),
            expanded=sum(r.plan.expanded for r in self.revisions),
            proposals=self.proposals,
            frontier_renewals=sum(r.reason in ("frontier", "horizon") for r in self.revisions),
            risk_updates=sum(r.reason in ("blocked", "new risk") for r in self.revisions),
            retained_joins=sum(s.retained > 0 for s in seams),
            **heading_metrics(t, np.array([tick.state.yaw for tick in self.ticks]), v),
            **airframe_metrics(
                t,
                [x.state.yaw for x in self.ticks],
                [x.state.pitch for x in self.ticks],
                [x.state.roll for x in self.ticks],
                v,
                a,
                changes,
            ),
            map_bytes=max((m.stored_bytes for m in self.maps), default=0),
            **measured(
                t,
                v,
                a,
                np.array([tick.state.yaw for tick in self.ticks]),
                self.scene.limits.target,
                self.policy.weights.scales,
            ),
        )


Sensor = Callable[[FlightState, float], Observation]


TORCH_MODES = ("single", "temporal", "torch-bev")
MODES = ("visible", "global", "noisy", "camera", *TORCH_MODES, "onnx", "two-stage")


def make_sensor(
    scene: Scene, mode: str, seed: int = 7, model: str | Path | None = None, *, device: str = "cpu"
) -> Sensor:
    """Return a fresh sensor per flight. Neural backends are loaded on demand."""
    if mode in {"global", "visible", "noisy"}:
        rng = np.random.default_rng(seed)
        return lambda state, time: observe(scene, state, mode, rng)
    from .vision.portable import ASSETS, PortablePredictor
    from .vision.projection import CameraSensor

    if mode == "camera":
        return CameraSensor(scene)
    if mode == "two-stage":
        from .vision.bev import Refiner

        return CameraSensor(
            scene, temporal=PortablePredictor(model or ASSETS / "temporal.onnx"), refine=Refiner()
        )
    if mode == "onnx":
        return CameraSensor(scene, temporal=PortablePredictor(model or ASSETS / "temporal.onnx"))
    if mode in TORCH_MODES:
        from .vision.bev import load_refiner
        from .vision.temporal import load_temporal

        network = load_temporal(
            model or ASSETS / "temporal.safetensors",
            device=device,
            frames=1 if mode == "single" else 3,
        )
        refine = load_refiner(device) if mode == "torch-bev" else None
        return CameraSensor(scene, temporal=network, refine=refine)
    raise ValueError(f"unknown sensor mode: {mode}")


def simulate(
    scene: Scene,
    mode: str = "visible",
    *,
    seed: int = 7,
    policy: Policy | None = None,
    dt: float = 0.1,
    sensor_period: float = 1.0,
    sensor: Sensor | None = None,
    keep_maps: bool = True,
    model: str | Path | None = None,
    device: str = "cpu",
    search: Search | None = None,
    corridor_guide=None,
    chart_digest=None,
) -> Run:
    """Advance a fresh navigator and plant. The sensor may be a user-supplied adapter."""
    if not all(isfinite(v) and v > 0 for v in (dt, sensor_period)):
        raise ValueError("time steps must be positive")
    stride = round(sensor_period / dt)
    if stride < 1 or abs(stride * dt - sensor_period) > 1e-7:
        raise ValueError("sensor period must be a positive multiple of dt")
    if sensor is None:
        sensor = make_sensor(scene, mode, seed, model, device=device)
    if policy is None:
        policy = Policy().for_limits(scene.limits, search=search is not None)
        if scene.limits.clearance == 0:
            policy = policy.rolling(
                scene.footprint.front if scene.footprint else scene.sensor_range
            )
    actor = Navigator(
        scene.grid, search.goal if search else scene.goal, scene.limits, policy, scene.mission
    )
    actor.corridor_guide = corridor_guide
    if getattr(search, "turn_preview", False):
        actor.motion_limits = replace(scene.limits, nominal=search.scan_target(scene.limits))
    plant = Plant(scene.initial, scene.limits)
    run = Run(
        scene,
        mode,
        seed,
        actor.policy,
        search=search,
        corridor_guide=corridor_guide,
        chart_digest=chart_digest,
    )
    previous = plant.state.position
    agl = None
    pending = ""
    # These truth masks are used by the evaluator only. They never enter the
    # navigator, which receives the policy and its own observations.
    prohibited = scene.mission.field(
        scene.grid, scene.semantic, np.ones(scene.grid.shape, bool)
    ).blocked
    prohibited |= np.isin(scene.semantic, actor.policy.weights.forbidden)
    check_zones = prohibited.any()
    for step in range(int(scene.timeout / dt + 1e-7) + 1):
        time = step * dt
        state = plant.state
        here = state.position
        gap = min_gap(scene.grid, scene.top, previous, here, scene.limits.radius)
        reason = ""
        if not isfinite(gap):
            reason = "outside"
        elif gap <= 0:
            reason = "collision"
        elif check_zones and any(
            prohibited[y, x]
            for x, y, _, _ in crossed_cells(scene.grid, previous, here, scene.limits.radius)
        ):
            reason = "zone_violation"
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
        elif (not search or search.locked) and actor.arrived(state, time):
            reason = "arrived"
        elif step % stride == 0:
            frame = sensor(state, time)
            if search:
                change_goal = search.update(state, time, sensor, actor.arrived(state, time))
                if change_goal == "search_exhausted":
                    reason = change_goal
                elif change_goal:
                    actor.retarget(search.goal, change_goal, guide=getattr(search, "guide", None))
                if isinstance(search, Search) and search.turn_lead > 0:
                    start = (
                        search.waypoints[search.leg - 1] if search.leg else scene.initial.position
                    )
                    actor.survey_start = None if search.locked else start
            m, change = actor.memory.ingest(frame, time, state.position)
            agl = m.agl(here)
            if keep_maps:
                mask = m.known
                cells = np.column_stack(
                    (
                        np.flatnonzero(mask),
                        m.ground[mask],
                        m.top[mask],
                        m.labels[mask],
                        m.approx[mask],
                    )
                )
                visible = np.flatnonzero(m.visible)
                free = np.isfinite(m.free_above) & ~mask
                air = np.column_stack((np.flatnonzero(free), m.free_above[free]))
            else:
                cells, visible, air = np.empty((0, 5)), np.empty(0, dtype=int), np.empty((0, 2))
            run.maps.append(
                MapTick(
                    time,
                    cells,
                    visible,
                    air,
                    int(change.new.sum()),
                    actor.memory.nbytes
                    + getattr(sensor, "history_bytes", 0)
                    + getattr(corridor_guide, "nbytes", 0),
                    getattr(sensor, "last_frame", None) if keep_maps else None,
                    pack_evidence(
                        m, scene, position=here, topology=bool(actor.policy.event_horizon)
                    )
                    if keep_maps and frame.posterior is not None
                    else None,
                    getattr(sensor, "nadir", None) if keep_maps else None,
                    pack_band(m, here[2], scene.limits.radius, actor.policy.weights.influence)
                    if keep_maps and frame.posterior is not None
                    else None,
                )
            )
            try:
                revision = None if reason else actor.decide(state, time, m, change)
                if revision:
                    run.revisions.append(revision)
            except NoPath as exc:
                pending = "perception_stop" if m.hold_reason else "no_path"
                run.stop_time = time
                run.detail = str(exc)
                last = actor.revision
                left = (
                    last.reference.sample(time - last.time)
                    if last
                    else (np.asarray(here), np.asarray(state.velocity), plant.acceleration)
                )
                env = CostVolume(
                    m, scene.limits, actor.policy.weights, scene.mission, actor.hazard
                ).envelope
                run.stop_reference = brake(left, env)
            del m
        ref = actor.revision
        desired = ref.reference.sample(time - ref.time)[0] if ref else np.asarray(here)
        if pending:
            # Keep simulating the lag and swept footprint while decelerating.
            # A failed plan must not freeze the aircraft to hide a collision.
            if run.stop_reference is not None:
                desired = run.stop_reference.sample(time - run.stop_time)[0]
                cmd = actor.track(state, time, run.stop_reference, run.stop_time)
            else:
                # No supported braking curve. The plant still has finite
                # deceleration and jerk and is checked until it actually stops.
                desired = np.asarray(here)
                cmd = Command(np.zeros(3), 0.0)
        else:
            cmd = actor.control(state, time) if not reason else None
        run.ticks.append(
            Tick(
                time,
                state,
                desired,
                plant.acceleration.copy(),
                agl,
                gap,
                cmd.velocity if cmd else np.zeros(3),
                cmd.yaw_rate if cmd else 0.0,
            )
        )
        if reason:
            run.status = reason
            break
        previous = here
        plant.step(cmd, dt)
    run.proposals = actor.proposals
    return run
