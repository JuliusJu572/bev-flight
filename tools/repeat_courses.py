"""Repeat the experimental controllers in the three worked examples.

Uses the public 3-D tiles and the public prior patrols. Each run calls the
sensor and the controller. The saved tracks are opened only after landing.
The diagnostic controllers reproduce development decisions and should not
be substituted for the registered policy in a benchmark.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from build_course import PUBLIC
from extended_trial import ROOT, save_ticks
from fused_maps import read
from lookahead_study import fly_hint
from transfer_flights import TASKS

from bevflight.course_cli import model, source
from bevflight.route_io import parse_route
from bevflight.vision.connected import Connected
from bevflight.vision.detour import SubcellStudy, TailStudy, constrained, field, index_line
from bevflight.vision.elastic import ElasticCourse, fit
from bevflight.vision.link_review import LinkReview
from bevflight.vision.occlusion import Sightline, forecast


class Wide(Sightline):
    """A preference for half a grid cell of height, reverting to narrower gaps."""

    rates = (0.4, 0.2, 0.0)
    periods = 2

    def _verify(self, *args):
        return ElasticCourse._verify(self, *args)


class Timed(Wide):
    def _verify(self, *args):
        return Sightline._verify(self, *args)


class Waiting(Timed):
    def _verify(self, state, time, m, left):
        result, why = ElasticCourse._verify(self, state, time, m, left)
        if result or why != "blocked" or self.fresh:
            return result, why
        # Only a failed issuance can trigger a slower proposal.
        return Sightline._verify(self, state, time, m, left)


class FirstRoute(Timed):
    def _propose(self, *args):
        self.adjustments = 0
        return ElasticCourse._propose(self, *args)


class Gentle(Timed):
    rates = (0.6, 0.4, 0.2, 0.0)


class Neighbours(Wide):
    """The development ablation with a second cost for clusters of high cells."""

    def _propose(self, state, time, m, left):
        import cv2

        original = ElasticCourse._propose(self, state, time, m, left)
        self.adjustments = 0
        g = m.grid
        lim = self.motion_limits
        mask = (self.readings.count > 0) | m.known
        env = forecast(g, self.readings, m, lim, self.fence)
        (prices, start, end, yaw, turn), weak = field(
            g,
            state.position,
            state.yaw,
            self.goal,
            lim,
            self.fence,
            self.readings,
            self.corridor_guide,
        )
        floor = np.where(
            self.readings.count > 0, self.readings.surface_dm.astype(float) / 10, -np.inf
        )
        floor = np.maximum(floor, np.where(m.known, m.top, -np.inf))
        near = np.where(mask, np.clip(1 - (lim.z_max - floor) / 5, 0, 1), 1).astype(np.float32)
        cluster = cv2.blur(near, (3, 3))
        closest = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        prices = prices + 15.0 * cluster + 2.0 * closest
        for margin in (4.5, 3.5, 2.0, 1.0, 0.0):
            free = mask & ~self.fence & (floor + margin < lim.z_max)
            quote = constrained(prices, free, start, end, yaw, turn)
            if quote is None:
                continue
            line = index_line(g, quote.chain, weak)
            for smooth in (36.0, 20.0, 12.0):
                pair = fit(line, left, self.goal, env, scale=smooth, guard=margin + 0.1, pad=1.25)
                if pair:
                    self.course = line
                    return pair
        return original


class NeighboursAndPace(Neighbours):
    def _verify(self, *args):
        return Sightline._verify(self, *args)


class Retiming:
    """Test the sight trigger at all fixed-height speeds."""

    def _fast(self):
        lim = self.motion_limits
        return super()._fast() or lim.z_min == lim.z_max


class Retimed(Retiming, LinkReview):
    pass


class Both(Retiming, Connected):
    pass


CASES = {
    "low-18": ("barrier", {"fixed": Retimed, "tail": Both, "geo": Connected}),
    "low-16": ("gap", {"narrow": SubcellStudy, "geodesic": TailStudy}),
    "low_gate-03": (
        "sight",
        {
            "cautious": Wide,
            "cover": Neighbours,
            "wait": Waiting,
            "lead": Timed,
            "lead_original": FirstRoute,
            "lead_cover": NeighboursAndPace,
            "pace60": Gentle,
            "pace60early": Sightline,
        },
    ),
}


def repeat(case, names):
    valley = case == "low-18"
    job_file = ROOT / "reports/extended/tasks.json" if valley else TASKS
    spec = read(job_file)["tasks"][case]
    route, _ = parse_route(spec["task"])
    folder, arms = CASES[case]
    maps = ROOT / ("examples/valley" if valley else "examples/transfer")
    bundle = ROOT / "examples/zurich"
    readings, chart = source(bundle, maps, route)
    if chart or (names and set(names) - set(arms)):
        raise ValueError("check the example and the controller names")
    net = model(bundle)
    for name in names or arms:
        run, _, _ = fly_hint(maps, net, case, spec, None, readings, navigator=arms[name])
        with tempfile.TemporaryDirectory() as temp:
            dst = Path(temp) / "computed.npz"
            save_ticks(run, dst)
            old = PUBLIC / folder / (name + ".npz")
            with (
                np.load(dst, allow_pickle=False) as new,
                np.load(old, allow_pickle=False) as baseline,
            ):
                for key in ("state", "plans"):
                    np.testing.assert_allclose(new[key], baseline[key], rtol=0, atol=1e-6)
                # The original prototypes called clock changes "checkpoint".
                reasons = new["reasons"].copy()
                if case == "low_gate-03":
                    reasons[reasons == "sight distance"] = "checkpoint"
                np.testing.assert_array_equal(reasons, baseline["reasons"])
            print(case, name, run.status, len(run.ticks), "checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--arms", nargs="+")
    a = p.parse_args()
    repeat(a.case, a.arms)
