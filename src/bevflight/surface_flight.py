"""Paired forward and nadir surface inspection in the Zürich simulator.

'word' requires the exact YOLO noun. 'visual' learns water classes on
prior training areas and needs no chart. 'assisted' can combine a prior
at the localised pixel with the same live evidence as 'visual'. No
method can activate a trigger using a map cell alone.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .model import Land
from .paired import acquire, pilot_args
from .rays import RayMemory
from .simulation import simulate
from .vision.named_water import WORDS, configure
from .vision.paired_cues import PairedPilot
from .vision.precision import configure as rank_depth
from .vision.rig_pair import CausalRig
from .water import TYPES
from .zurich import IDS
from .zurich_flights import urban_policy


class NounPilot(PairedPilot):
    def __init__(self, *args, noun, **kwargs):
        super().__init__(*args, **kwargs)
        self.noun = noun
        self.windows = []
        self.temporal = None
        self.shutters = []
        self.keep_shutters = False

    def paired(self, state, t, packet, common):
        if self.temporal is not None:
            self.temporal.t = t
        super().paired(state, t, packet, common)
        if self.temporal is not None:
            head = self.temporal.sensor
            self.buffer_bytes += head.map.history.nbytes + head.map.types.nbytes
            self.trace[-1].update(
                height_reconciled=head.modified, type_pixels=self.temporal.adjusted, history=5
            )
            if self.candidate:
                self.candidate["source"] += "+columns5"
        if self.keep_shutters:
            from .rig_cli import thumbnail

            self.shutters.append(thumbnail(t, packet))
        self.trace[-1]["noun"] = self.noun
        if hasattr(self.matches, "counts"):
            self.trace[-1]["type_candidates"] = self.matches.counts[-1]
            self.buffer_bytes += sum(
                v.nbytes for rows in self.matches.history.values() for v in rows
            )
        self.windows.append(
            (t, self.trace[-1].get("type_candidates", self.trace[-1]["matched"]), self.hits)
        )
        if self.chart is not None:
            self.buffer_bytes += self.chart.nbytes
        if self.candidate:
            self.candidate["cue"] = self.noun
            self.candidate["type_prior"] = (
                float(self.chart.flat[self.candidate["cell"]]) if self.chart is not None else None
            )
            if hasattr(self.matches, "counts"):
                self.candidate["source"] += "+names"
            if self.chart is not None:
                self.candidate["source"] += "+prior"


def exact_word(detector, noun):
    """Preserve detector indices for independent verification of every score and box."""

    def only(rgb):
        result = detector(rgb)
        return tuple(
            [box if box.word == WORDS[noun] else replace(box, kind=Land.OTHER) for box in view]
            for view in result
        )

    return only


def launch_pilot(
    scene,
    req,
    net,
    detector,
    head,
    noun,
    names=None,
    prior=None,
    record=None,
    *,
    columns=None,
    native=False,
):
    if req.order.cue != Land.WATER or noun not in (*TYPES, "water"):
        raise ValueError("the request must be for water")
    if names is None and (noun == "water" or prior is not None or detector is None):
        raise ValueError("choose one exact word for the detector-only control")
    if prior is not None and prior.kind != noun:
        raise ValueError("prior does not match request")
    pilot = NounPilot(
        *pilot_args(scene, req),
        model=net,
        detector=exact_word(detector, noun) if names is None else detector,
        head=head,
        noun=noun,
        mode="pair" if names is None else "dense" if detector is None else "hybrid",
        record=record,
    )
    if names is None:
        if columns is not None:
            raise ValueError("word-only trials have no subtype classifier")
        return rank_depth(pilot)
    if prior is not None:
        pilot.chart = prior.probability(req.tile, req.route().crop, Land.WATER)
    if columns is not None:
        from .vision.surface_fusion import configure as temporal

        return temporal(pilot, net, names, columns, native=native)
    return configure(pilot, noun, names, pilot.chart)


def run(
    scene,
    request,
    net,
    detector,
    *,
    head,
    noun,
    names=None,
    prior=None,
    source=None,
    record=None,
    viewer=False,
    columns=None,
    native=False,
):
    """Use the common causal camera pipeline and explicitly tag the optional guide."""
    policy = urban_policy(request.route(), scene.limits)
    pilot = launch_pilot(
        scene,
        request,
        net,
        detector,
        head,
        noun,
        names,
        prior,
        record,
        columns=columns,
        native=native,
    )
    pilot.keep_shutters = viewer
    rays = RayMemory(scene.grid, policy.detail_radius)
    sensing = CausalRig(net, scene.grid)

    def observe(state, t):
        if source is not None and pilot.leg < 0:
            packet = source(state, t)
        else:
            packet = acquire(scene, state, request.seed + round(t * 1000), request.perturb)
        prediction = sensing.update(state, t, packet)
        frame = prediction.columns.observation(scene.grid)
        if pilot.leg < 0:
            pilot.paired(state, t, packet, prediction)
        labels = prediction.probability.argmax(1)
        observe.last_frame = (
            packet.pixels()[:, 16:80].astype(np.float32) / 255,
            np.where(labels == len(IDS), 0, prediction.depth)[:, 16:80],
            np.append(IDS, np.uint8(0))[labels][:, 16:80],
        )
        observe.detection = None
        observe.history_bytes = sensing.history.nbytes + rays.nbytes + pilot.buffer_bytes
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
        chart_digest=prior.digest if prior is not None else None,
    )
