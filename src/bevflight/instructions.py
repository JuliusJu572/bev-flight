"""Bounded cue-and-turn missions. No destination or reference labels in this API.

Coordinates are ENU metres. A positive yaw is counterclockwise, so the sign
of a right turn is negative. The sensor provides the current five-frame map.
The cue vote uses the original probabilities, with optional RGB box support.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from math import cos, hypot, pi, sin

import numpy as np

from .mapping import Observation
from .model import XYZ, FlightState, Grid, Land

WORDS = {
    Land.BUILDING: (
        "建筑物",
        "建筑",
        "楼房",
        "大楼",
        "楼群",
        "房屋",
        "building",
        "buildings",
        "house",
    ),
    Land.TREE: ("树木", "树", "树林", "林地", "树丛", "trees", "tree", "forest"),
    Land.ROAD: ("道路", "公路", "街道", "road", "street"),
    Land.WATER: ("河流", "河道", "河", "湖面", "水面", "水体", "river", "water", "lake"),
    Land.FIELD: ("运动场", "球场", "sports field", "pitch"),
}
ALIASES = {word: key for key, words in WORDS.items() for word in words}
BOX_WORDS = {
    Land.BUILDING: ("building", "house", "apartment building", "building roof"),
    Land.TREE: ("tree", "trees"),
    Land.WATER: ("river", "lake", "water"),
    Land.ROAD: ("road", "street"),
    Land.FIELD: ("sports field", "running track", "soccer field"),
}
DIRECTIONS = {"左": 1, "右": -1, "left": 1, "right": -1}
DEFAULT_LENGTH = 150.0


@dataclass(frozen=True)
class Leg:
    turn: int
    metres: float

    def __post_init__(self):
        if self.turn not in (-1, 1) or not 65 <= self.metres <= 500:
            raise ValueError("turn left or right and fly 65 to 500 m")


@dataclass(frozen=True)
class Instruction:
    cue: Land
    legs: tuple[Leg, ...]
    prefer: Land | None = None

    def __post_init__(self):
        if (
            self.cue not in WORDS
            or not 1 <= len(self.legs) <= 4
            or self.prefer not in (None, Land.WATER, Land.ROAD)
        ):
            raise ValueError("choose one supported cue and one to four relative legs")

    def as_dict(self):
        return dict(
            cue=self.cue.name.lower(),
            legs=[
                dict(turn="right" if leg.turn < 0 else "left", metres=leg.metres)
                for leg in self.legs
            ],
            prefer=self.prefer.name.lower() if self.prefer is not None else None,
        )

    def describe(self, lang="en"):
        zh = lang == "zh"
        label = WORDS[self.cue][0] if zh else BOX_WORDS[self.cue][0]
        lead = {
            None: "",
            Land.ROAD: "沿路飞行，" if zh else "Follow the road, ",
            Land.WATER: "沿河飞行，" if zh else "Follow the river, ",
        }[self.prefer]
        turns = []
        for t in self.legs:
            if zh:
                turns.append(("右" if t.turn < 0 else "左") + f"转飞行{t.metres:g}米")
            else:
                turns.append(
                    "turn " + ("right" if t.turn < 0 else "left") + f" and fly {t.metres:g} m"
                )
        if zh:
            return lead + "看到" + label + "后" + "，再".join(turns)
        return lead + "when you see " + label + ", " + ", then ".join(turns)


def parse(prompt: str) -> Instruction:
    """A closed bilingual grammar. Reject unconsumed text and negation."""
    s = unicodedata.normalize("NFKC", prompt).strip().lower().rstrip("。.")
    s = re.sub(r"\s+", " ", s)
    zh = bool(re.search("[一-龥]", s))
    if zh:
        s = s.replace(" ", "")
    pref = None
    for kind, start in (
        (Land.ROAD, r"(?:沿(?:着)?(?:道路|路|公路)(?:飞行|飞)?|follow the road)"),
        (Land.WATER, r"(?:沿(?:着)?(?:河道|河流|河)(?:飞行|飞)?|follow the river)"),
    ):
        found = re.match(start + r"[,、 ]*", s)
        if found:
            pref = kind
            s = s[found.end() :]
            break
    labels = "|".join(re.escape(v) for v in sorted(ALIASES, key=len, reverse=True))
    prefix = (
        r"(?:当|一旦)?(?:看见|看到|发现|遇到|检测到)(" + labels + r")(?:之后|以后|时|后)?[,、]*"
        if zh
        else r"(?:when (?:you )?(?:see|spot)|on seeing|after seeing) (?:a |the )?("
        + labels
        + r")[, ]+"
    )
    found = re.match(prefix, s)
    if not found:
        raise ValueError("expected a supported visual cue before the turn instructions")
    kind = ALIASES[found[1]]
    s = s[found.end() :]
    steps = []
    while s:
        token = (
            r"(?:然后|接着|再|并)?(?:再)?(?:向|往)?(左|右)转(?:90度)?(?:,?(?:直飞|飞行|飞|走)?(\d+)(?:米|m))?"
            if zh
            else r"(?:then )?(?:turn )?(left|right)(?: 90 degrees)?(?:,? (?:and )?(?:fly |for )?(\d+) ?(?:meters|metres|m)\b)?"
        )
        m = re.match(token, s)
        if not m:
            raise ValueError("unrecognized turn, distance or trailing instruction")
        steps.append(Leg(DIRECTIONS[m[1]], float(m[2] or DEFAULT_LENGTH)))
        s = s[m.end() :].lstrip(", 、")
    return Instruction(kind, tuple(steps), pref)


def offset(p, angle, d) -> XYZ:
    return (p[0] + d * cos(angle), p[1] + d * sin(angle), p[2])


def project_boxes(camera, points, boxes, minimum=0.025):
    """Re-project observed BEV tops into a front view. No oracle depth or labels."""
    uv, z = camera.project(points)
    hit = np.zeros(len(points))
    for row in boxes:
        if len(row) != 5 or not np.isfinite(row).all():
            continue
        confidence, x0, y0, x1, y1 = map(float, row)
        if not (
            minimum <= confidence <= 1
            and 0 <= x0 < x1 <= camera.width
            and 0 <= y0 < y1 <= camera.height
        ):
            continue
        u, v = uv.T
        ok = (z > 0) & (u >= x0) & (v >= y0) & (u < x1) & (v < y1)
        # Broad boxes offer weaker support. One detector cannot multiply
        # confidence by producing near-duplicates in the same location.
        area = (x1 - x0) * (y1 - y0) / (camera.width * camera.height)
        hit[ok] = np.maximum(hit[ok], confidence * (1.0 - area) ** 2)
    return hit


def local_support(values):
    """Centre plus eight immediate neighbours, missing values count as zero."""
    p = np.pad(values, 1)
    h, w = values.shape
    total = sum(p[j : j + h, i : i + w] for j in range(3) for i in range(3))
    return total / 9.0


@dataclass(frozen=True)
class TurnGuide:
    """A finite soft cost, defined only after the visual condition has fired.

    Follow a tangent quarter-circle into the commanded axis. There is no
    commitment to following the circle over obstacles. A* can cross the
    entire field if needed, with the original hard exclusions unchanged.
    """

    origin: XYZ
    incoming: float
    outgoing: float
    radius: float

    def prices(self, grid: Grid):
        x, y = grid.axes()
        dx = x[None, :] - self.origin[0]
        dy = y[:, None] - self.origin[1]
        u = cos(self.incoming) * dx + sin(self.incoming) * dy
        v = cos(self.outgoing) * dx + sin(self.outgoing) * dy
        r = self.radius
        arc = np.abs(np.hypot(u, v - r) - r)
        d = np.where(v >= r, abs(u - r), np.where(u >= 0.0, arc, np.hypot(u, v)))
        # Within the grid quantisation error, don't chase a centre line.
        excess = np.maximum(0.0, d - 0.5 * grid.cell)
        return 4.0 * (1.0 - np.exp(-((excess / 15.0) ** 2))), 0.9 * excess


class CuePilot:
    """Translate a sequence into new local goals only as its guards fire.

    The initial goal limits exploration. It is never interpreted as a
    successful arrival. A premature miss must come to a full stop. Search
    evidence must recur in the same world cell across distinct poses.
    """

    def __init__(
        self,
        order: Instruction,
        grid: Grid,
        initial: FlightState,
        reach: float,
        speed: float,
        *,
        detector=None,
        require_box=False,
        inspector=None,
        chart=None,
        consensus=False,
        geometry=False,
        turn_preview=False,
        pan=False,
        pan_min_support=0.40,
    ):
        if not 75 <= reach <= 850 or not 0 < speed <= 20 or (require_box and detector is None):
            raise ValueError("invalid survey budget, speed or box mode")
        self.order = order
        self.prompt = order.describe()
        self.start = initial.position
        self.bearing = initial.yaw
        self.speed = speed
        self.turn_preview = turn_preview
        self.pan = pan
        if not 0 <= pan_min_support <= 1:
            raise ValueError("pan confirmation must be a probability")
        self.pan_min_support = pan_min_support
        self.gimbal = 0.0
        self.last_view_time = None
        self.acquisition_target = speed
        self.grid = grid
        self.goal = offset(self.start, self.bearing, reach)
        self.waypoints = [self.goal]
        self.leg = -1
        self.guide = None
        self.locked = False
        self.votes = []
        self.events = []
        self.candidate = None
        self.hits = 0
        self.last = None
        self.inspection = None
        if inspector is not None:
            from .vision.inspection import InspectionHistory

            self.inspection = InspectionHistory(inspector)
        self.detector = detector
        self.require_box = require_box
        self.triggers = []
        self.box_count = 0
        self.survey = []
        self.optical_log = []
        self.optical_proof = []
        self.record_views = False
        self.checked = 0
        self.updated = 0
        self.seen_box = 0.0
        self.contribution = 0.0
        self.minimum_votes = 3
        self.chart = chart
        self.consensus = consensus or geometry
        self.geometry = geometry
        if chart is not None and (
            chart.shape != grid.shape
            or not np.isfinite(chart).all()
            or np.min(chart) < 0
            or np.max(chart) > 1
        ):
            raise ValueError("invalid cue chart")
        self._check(self.goal)
        if pan and (inspector is None or chart is None or not geometry):
            raise ValueError("active inspection requires oblique model, chart and cue geometry")

    def scan_target(self, limits):
        """Leave time to roll into an unannounced quarter turn.

        Budget the forward shoulder already used by the turn guide. The
        constant-acceleration radius plus a half-ramp of forward travel is
        v²/a + (a/2j)v. This is a pacing preference, never a flight proof.
        """
        if self.turn_preview and self.leg < 0:
            shoulder = 0.24 * self.order.legs[0].metres
            a = min(limits.turn_accel, limits.accel)
            b = a * a / (4.0 * limits.jerk)
            self.acquisition_target = min(limits.target, (a * shoulder + b * b) ** 0.5 - b)
        return self.acquisition_target

    def inspection_pose(self, state, time, frame):
        """Pan toward a nearby linear surface only when frontal evidence is weak.

        The chart selects an RGB camera direction. It cannot add observations.
        Limit gimbal displacement and rate independently of the aircraft.
        """
        if not self.pan or self.order.cue not in (Land.WATER, Land.ROAD):
            return state
        x, y = self.grid.axes()
        dx = x[None] - state.position[0]
        dy = y[:, None] - state.position[1]
        along = cos(state.yaw) * dx + sin(state.yaw) * dy
        side = cos(state.yaw) * dy - sin(state.yaw) * dx
        d = np.hypot(dx, dy)
        angle = np.arctan2(side, along)
        strength = 0.65 * self.chart + 0.35 * local_support(self.chart)
        visible = frame.visible & (d >= 26.0) & (d <= 160.0) & (abs(angle) <= np.deg2rad(112.0))
        score = np.where(
            visible, strength - 0.001 * abs(d - 75.0) - 0.10 * abs(angle - self.gimbal), 0.0
        )
        frontal = score[abs(angle) <= np.deg2rad(35.0)].max(initial=0.0)
        want = 0.0
        if score.max() >= max(0.36, frontal + 0.17):
            want = float(np.clip(angle.ravel()[score.argmax()], -pi / 2, pi / 2))
        step = (
            0.0
            if self.last_view_time is None
            else np.deg2rad(35.0) * max(0.0, time - self.last_view_time)
        )
        self.last_view_time = time
        self.gimbal += float(np.clip(want - self.gimbal, -step, step))
        return replace(state, yaw=state.yaw + self.gimbal)

    def _check(self, p):
        if not self.grid.contains(*self.grid.index(*p[:2])):
            raise ValueError("command would leave the selected map")

    def observe(
        self, state, time, frame: Observation, camera=None, rgb=None, *, optical=None
    ) -> Observation:
        """Optional boxes add positive evidence only to already visible cells.

        This function accepts no scene, destination, dense depth or class
        labels. Neither the range ceilings nor the geofences are modified.
        """
        if self.leg >= 0:
            return frame
        post = frame.posterior
        if post is None or frame.semantic.ndim != 3:
            raise ValueError("a fused semantic posterior is required")
        g = self.grid
        cls = self.order.cue
        raw = frame.semantic[..., cls]
        pose = state if optical is None else optical
        if self.inspection is not None:
            if camera is None or rgb is None:
                raise ValueError("oblique RGB required")
            frame = self.inspection.mix(g, pose, time, camera, rgb, frame)
        x, y = g.axes()
        dx = x[None, :] - state.position[0]
        dy = y[:, None] - state.position[1]
        fwd = cos(pose.yaw) * dx + sin(pose.yaw) * dy
        cross = abs(cos(pose.yaw) * dy - sin(pose.yaw) * dx)
        if self.require_box and getattr(self.detector, "wide", False):
            inside = (
                frame.visible
                & (post.count >= 2)
                & (fwd >= 16)
                & (fwd <= 175)
                & (cross <= 0.88 * fwd)
            )
        else:
            inside = (
                frame.visible
                & (post.count >= 2)
                & (fwd >= 16)
                & (fwd <= 110)
                & (cross <= 0.50 * fwd + 5)
            )
        eligible = inside.copy()
        prob = np.where(frame.visible, frame.semantic[..., cls], 0.0)
        box = np.zeros(g.shape)
        self.box_count = 0
        self.contribution = 0.0
        original = prob
        if self.detector is not None:
            if camera is None or rgb is None:
                raise ValueError("front view required")
            self.checked += 1
            boxes = list(self.detector(rgb))
            self.box_count = len(boxes)
            j, i = np.nonzero(eligible)
            pts = np.stack((x[i], y[j], post.mean[j, i]), axis=1)
            box[j, i] = project_boxes(camera, pts, boxes)
            gain = np.clip(box / 0.32, 0.0, 1.0) * np.minimum(1.0, prob / 0.35) * 0.55
            if np.any(gain):
                semantic = frame.semantic.copy()
                semantic *= 1.0 - gain[..., None]
                semantic[..., cls] += gain
                frame = replace(frame, semantic=semantic)
                prob = np.where(frame.visible, semantic[..., cls], 0.0)
                self.updated += int((gain > 0).sum())
                self.contribution = float((prob - original).max())
        self.votes = [v for v in self.votes if time - v[0] <= 5.0]
        if not self.votes:
            self.last = None
        # Keep the cue score apart from height and map classification.
        # A static chart can corroborate a current measurement, never
        # supply another view, a coordinate to fly to, or an unobserved hit.
        observed = prob
        linear = cls in (Land.WATER, Land.ROAD)
        chart_used = self.chart is not None and (not self.geometry or linear)
        if chart_used and self.geometry:
            from .vision.cue_geometry import surface_gate

            eligible, prob = surface_gate(
                cls, frame, fwd, cross, observed, self.chart, local_support(self.chart)
            )
            if self.pan:
                # Reject even a visible range cell outside the acquired
                # inspection image. In particular, a chart alone cannot
                # claim evidence beneath an occluding bridge.
                eligible &= self.inspection.in_view & (self.chart >= self.pan_min_support)
            support = local_support(prob)
        elif chart_used:
            structure = cls in (Land.BUILDING, Land.TREE)
            threshold = 0.32 if structure else 0.04 if cls == Land.WATER else 0.12
            eligible &= (observed >= threshold) & (self.chart >= 0.38)
            prob = np.where(frame.visible, 0.40 * observed + 0.60 * self.chart, 0.0)
            support = local_support(prob)
            eligible &= (prob >= 0.58 if structure else prob >= 0.47) & (
                support >= 0.28 if structure else support >= 0.18
            )
        else:
            support = local_support(prob)
            if self.consensus:
                if cls in (Land.BUILDING, Land.TREE):
                    eligible &= (prob >= 0.78) & (support >= 0.50)
                elif cls == Land.WATER:
                    eligible &= (prob >= 0.42) & (support >= 0.36)
                else:
                    from .mission import corridor_support

                    linked, _ = corridor_support(prob)
                    eligible &= (prob >= 0.54) & (support >= 0.28) & (linked >= 0.65)
            else:
                eligible &= (prob >= 0.54) & (support >= 0.25)
            if self.geometry:
                from .vision.cue_geometry import geometry_gate

                eligible = inside & geometry_gate(cls, frame, prob, support, eligible)
        # A repeated cell needs a new viewpoint. No grid-label substitution.
        if (
            self.last is None
            or hypot(state.position[0] - self.last[0], state.position[1] - self.last[1]) >= 3.0
        ):
            self.votes.append((time, eligible, box))
            self.last = state.position
        n = sum((arr for _, arr, _ in self.votes), start=np.zeros(g.shape, np.int16))
        if self.require_box:
            # RGB need only corroborate the same cell once within the
            # voting window. Require multi-position BEV agreement regardless.
            matched = np.maximum.reduce([b for _, _, b in self.votes])
            eligible = eligible & (matched >= 0.015)
        self.hits = min(self.minimum_votes, int(n[eligible].max(initial=0)))
        self.candidate = None
        if self.hits:
            rank = (
                prob
                + 0.6 * support
                - 0.0015 * fwd
                - 0.0025 * cross
                + 0.16 * np.minimum(1.0, box / 0.18)
            )
            j, i = np.unravel_index(
                np.argmax(np.where(eligible & (n >= self.hits), rank, -np.inf)), rank.shape
            )
            self.seen_box = float(max(b[j, i] for _, _, b in self.votes))
            self.candidate = dict(
                point=(float(x[i]), float(y[j]), float(post.mean[j, i])),
                score=float(prob[j, i]),
                base=float(raw[j, i]),
                verified=float(original[j, i]),
                support=float(support[j, i]),
                box=float(box[j, i]),
                peak_box=self.seen_box,
                geometry_check=self.geometry,
                observed=float(observed[j, i]),
                chart=float(self.chart[j, i]) if chart_used else None,
                source="BEV"
                + ("+oblique" if self.inspection else "")
                + ("+RGB" if self.seen_box else "")
                + ("+chart" if chart_used else ""),
                cue=cls.name.lower(),
            )
        if self.record_views and self.pan and (self.votes and self.votes[-1][0] == time):
            # Debug frames have no role in voting. Rendered pixels, projected
            # range cells and the original scores are saved for the viewer.
            self.optical_log = [entry for entry in self.optical_log if time - entry[0] <= 5.0]
            self.optical_log.append((time, camera, rgb, post.mean, observed, self.gimbal))
        if self.record_views and self.detector is not None:
            self._record(camera, rgb, time, boxes, x, y, post, eligible, box, n, observed)
        return frame

    def _record(self, camera, rgb, time, boxes, x, y, post, eligible, box, n, observed):
        """Diagnostic data for the detector lab, never a planner input."""
        import base64
        from io import BytesIO

        from PIL import Image

        buf = BytesIO()
        frame = np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)
        Image.fromarray(frame).save(buf, format="JPEG", quality=86)
        # Preserve each projected intersection even if it did not become
        # the highest scoring cell at this timestamp. This lets the replay
        # reconstruct which of the views supplied the accepted box.
        j, i = np.nonzero(box >= 0.015)
        xyz = np.stack((x[i], y[j], post.mean[j, i]), axis=1)
        uv, _ = camera.project(xyz)
        hits = np.column_stack((xyz, uv, box[j, i], observed[j, i], n[j, i], eligible[j, i]))
        self.survey.append(
            dict(
                time=time,
                photo=base64.b64encode(buf.getvalue()).decode("ascii"),
                boxes=np.round(np.asarray(boxes, dtype=float), 4).tolist(),
                cells=np.round(hits, 4).tolist(),
                candidate=self.candidate,
                hits=self.hits,
            )
        )

    def _save_confirmation(self):
        import base64
        from io import BytesIO

        from PIL import Image

        x, y, _ = self.candidate["point"]
        i, j = self.grid.index(x, y)
        valid = {t for t, seen, _ in self.votes if seen[j, i]}
        for t, cam, image, mean, p, yaw in self.optical_log:
            if t not in valid:
                continue
            pixels, z = cam.project(np.array([[x, y, mean[j, i]]]))
            u, v = pixels[0]
            inside = bool(0 <= u < cam.width and 0 <= v < cam.height and z[0] > 0)
            buf = BytesIO()
            Image.fromarray(np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)).save(
                buf, format="WEBP", quality=86, method=3
            )
            self.optical_proof.append(
                dict(
                    time=t,
                    angle=float(np.degrees(yaw)),
                    height=float(mean[j, i]),
                    prob=float(p[j, i]),
                    photo=base64.b64encode(buf.getvalue()).decode("ascii"),
                    pixel=(float(u), float(v)) if inside else None,
                )
            )
        self.optical_proof = self.optical_proof[-self.minimum_votes :]
        self.optical_log.clear()

    def _advance(self, state, time):
        if self.leg < 0 and self.optical_log:
            self._save_confirmation()
        self.leg += 1
        instruction = self.order.legs[self.leg]
        previous = self.bearing
        self.bearing += instruction.turn * pi / 2
        self.locked = self.leg == len(self.order.legs) - 1
        # Leave a short forward shoulder for a smooth, bounded turn.
        # Lateral progress is always measured relative to the trigger pose.
        speed = hypot(*state.velocity[:2])
        lead = min(0.24 * instruction.metres, speed**2 / 1.85 + 0.4 * speed)
        origin = (*state.position[:2], self.start[2])
        target = offset(offset(origin, previous, lead), self.bearing, instruction.metres)
        self._check(target)
        self.guide = TurnGuide(origin, previous, self.bearing, lead)
        self.goal = target
        self.waypoints.append(target)
        action = "right" if instruction.turn < 0 else "left"
        self.triggers.append(
            dict(
                time=time,
                turn=action,
                origin=state.position,
                incoming_rad=state.yaw,
                command_rad=self.bearing,
                metres=instruction.metres,
                goal=target,
                velocity=state.velocity,
                landmark=self.candidate if self.leg == 0 else None,
            )
        )
        return "turn " + action

    def update(self, state, time, sensor, reached):
        reason = None
        if self.leg < 0:
            travelled = hypot(state.position[0] - self.start[0], state.position[1] - self.start[1])
            if self.hits >= self.minimum_votes and travelled >= max(22.0, 2 * self.speed):
                reason = self._advance(state, time)
            elif reached:
                reason = "search_exhausted"
        elif not self.locked:
            distance = hypot(self.goal[0] - state.position[0], self.goal[1] - state.position[1])
            lead = min(0.12 * self.order.legs[self.leg].metres, max(8.0, 1.5 * self.speed))
            if reached or distance <= lead:
                reason = self._advance(state, time)
        self.events.append(
            dict(
                time=time,
                goal=self.goal,
                leg=max(0, self.leg + 1),
                locked=self.locked,
                cue=self.order.cue.name.lower(),
                hits=self.hits,
                required=self.minimum_votes,
                turns=len(self.order.legs),
                det=self.candidate,
                reason=reason,
                gimbal_rad=self.gimbal,
                scan_mps=self.acquisition_target,
                boxes=self.box_count
                if self.leg < 0 or (self.triggers and self.triggers[0]["time"] == time)
                else 0,
                increment=self.contribution
                if self.leg < 0 or (self.triggers and self.triggers[0]["time"] == time)
                else 0.0,
            )
        )
        return reason
