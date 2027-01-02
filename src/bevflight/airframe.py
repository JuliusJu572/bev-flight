"""Assumptions for a simulated vehicle, separated from published specifications.

Manufacturer references:
https://www.dji.com/air-3/specs
https://dl.djicdn.com/downloads/DJI_Air_3/UM/20240627/DJI_Air_3_User_Manual_v1.6_EN.pdf
See AIRFRAME.md. This is neither an autopilot nor a DJI digital twin.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, ceil, cos, hypot, radians, sin

import numpy as np

from .model import Limits


@dataclass(frozen=True)
class Reference:
    """Public values. Angles here are degrees. Distances are metres."""

    horizontal: float = 21.0
    eu_horizontal: float = 19.0
    ascent: float = 10.0
    descent: float = 10.0
    pitch: float = 35.0
    takeoff_elevation: float = 6000.0
    normal_horizontal: float = 12.0
    normal_pitch: float = 30.0
    endurance_test_kmh: float = 28.8
    forward_sensing: float = 15.0
    rear_sensing: float = 14.0
    side_sensing: float = 14.0
    vertical_sensing: float = 6.0


AIR3 = Reference()
URBAN_CRUISE = 8.0
RAPID_CRUISE = 12.0
FAST_CRUISE = 20.0
GRAVITY = 9.80665


def profile_name(target: float) -> str:
    if target > AIR3.normal_horizontal:
        return "external"
    return "rapid" if target > URBAN_CRUISE else "cruise"


def vehicle_limits(band, target=URBAN_CRUISE, *, takeoff_elevation=None):
    """Plan below component limits. Never infer AGL limits from a launch elevation.

    The high-speed study has its own simulated range sensor. Sport mode
    disables automatic visual obstacle avoidance on the reference aircraft.
    Combined acceleration also bounds lateral acceleration and tilt.
    """
    if not 0 < target <= FAST_CRUISE:
        raise ValueError("simulator cruise must be in (0,20] m/s")
    if takeoff_elevation is not None and not (
        np.isfinite(takeoff_elevation) and takeoff_elevation <= AIR3.takeoff_elevation
    ):
        raise ValueError("takeoff elevation outside the reference envelope")
    external = profile_name(target) == "external"
    cap = AIR3.horizontal if external else AIR3.normal_horizontal
    pitch = radians(AIR3.pitch if external else AIR3.normal_pitch)
    # With ||a|| <= g sin(theta), the inclination of g e_z + a cannot
    # exceed theta, including climbs and descents. The project chooses a
    # tighter 2.5 m/s² bound in all three modes.
    accel = min(2.5, GRAVITY * sin(pitch))
    return Limits(
        z_min=band[0],
        z_max=band[1],
        cruise=cap,
        nominal=target,
        climb=min(3.5, AIR3.ascent, AIR3.vertical_sensing),
        descend=min(2.5, AIR3.descent, AIR3.vertical_sensing),
        accel=accel,
        turn_accel=accel,
        jerk=3.5,
        yaw_rate=radians(18.0),
        yaw_accel=radians(24.0),
        tilt=pitch,
        body_model=True,
    )


def body_angles(acceleration, yaw):
    """Resolve thrust into pitch and roll, neglecting drag. ENU, nose up positive."""
    x, y, z = acceleration
    forward = cos(yaw) * x + sin(yaw) * y
    left = -sin(yaw) * x + cos(yaw) * y
    normal = GRAVITY + z
    return atan2(-forward, normal), atan2(-left, hypot(normal, forward))


def feasible_acceleration(velocity, previous, candidate, dt, limits):
    """Maintain speed bounds without jumping acceleration at a speed limit.

    Reserve enough velocity headroom to ramp *acceleration* to zero at the
    specified jerk. At constant sample spacing the fallback at each step
    is exactly the next point on that feasible ramp. All its future velocity
    vectors lie on the segment to 'peak', so a convex speed set suffices.
    """
    step = limits.jerk * dt

    def viable(a):
        norm = float(np.linalg.norm(a))
        if norm < 1.0e-12:
            return True
        n = ceil(norm / step)
        peak = velocity + dt * (n - 0.5 * n * (n - 1) * step / norm) * a
        return (
            hypot(peak[0], peak[1]) <= limits.cruise + 1.0e-10
            and -limits.descend - 1.0e-10 <= peak[2] <= limits.climb + 1.0e-10
        )

    if viable(candidate):
        return candidate
    fallback = previous * max(0.0, 1.0 - step / max(step, float(np.linalg.norm(previous))))
    if not viable(fallback):
        raise ValueError("unrecoverable initial speed or changed integration interval")
    low, high = 0.0, 1.0
    for _ in range(22):
        u = (low + high) / 2
        if viable(fallback + u * (candidate - fallback)):
            low = u
        else:
            high = u
    return fallback + low * (candidate - fallback)


def within_limits(metrics, limits: Limits, *, tolerance=1.0e-6):
    """Same checks on raw samples and rounded CSV rows. Reject NaN."""
    bounds = {
        "horizontal_peak_mps": limits.cruise,
        "climb_peak_mps": limits.climb,
        "descent_peak_mps": limits.descend,
        "lateral_peak_mps2": limits.turn_accel,
        "peak_accel_mps2": limits.accel,
        "peak_jerk_mps3": limits.jerk,
        "tilt_peak_deg": np.degrees(limits.tilt),
        "yaw_rate_peak_dps": np.degrees(limits.yaw_rate),
        "yaw_accel_peak_dps2": np.degrees(limits.yaw_accel),
    }
    return abs(float(metrics["cruise_target_mps"]) - limits.target) <= tolerance and all(
        0 <= float(metrics[k]) <= maximum + tolerance for k, maximum in bounds.items()
    )
