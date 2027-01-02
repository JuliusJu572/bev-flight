"""Follow a level detour by estimating the distance still open around a barrier.

Only reaches the local planner on an event. The distance to the nearest
point of a nominal ribbon is unreliable on opposite sides of the same
wall. A reverse graph over the current footprint offers a different
soft progress price. The footprint, braking and flight limits are unchanged.
"""

from __future__ import annotations

from .detour import TailStudy
from .link_review import LinkReview
from .terrain_route import TerrainNavigator


class Connected(LinkReview, TailStudy):
    """Reuse the audited reverse search after a measured, fixed-height detour."""

    def _price(self, time, state, volume):
        lim = self.motion_limits
        record = self.route_record
        if lim.z_min != lim.z_max or not record:
            return TerrainNavigator._price(self, time, state, volume)
        # Retiming creates a new order for the same course. Keep the
        # geometric analysis on the original order. No extra proposal.
        origin = record
        if record.get("retime"):
            origin = next((o for o in reversed(self.orders) if not o.get("retime")), {})
        if not origin.get("detour"):
            return TerrainNavigator._price(self, time, state, volume)
        self.route_record = origin
        try:
            return super()._price(time, state, volume)
        finally:
            self.route_record = record
