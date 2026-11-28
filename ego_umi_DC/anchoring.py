"""Timestamped VIO samples used for the one-time AprilGrid anchor."""
from dataclasses import dataclass
import numpy as np

from .geometry import quaternion_interpolate


@dataclass(frozen=True)
class PoseSample:
    stamp: float
    position: np.ndarray
    quaternion: np.ndarray
    device_time: float = 0.
    receive_time: float = 0.


def sample_at(history, stamp, tolerance, *, allow_nearest=True):
    """Interpolate nearby samples; allow only bounded nearest-sample matching."""
    before = after = None
    for sample in history:
        if sample.stamp <= stamp:
            before = sample
        if sample.stamp >= stamp:
            after = sample
            break
    if before is not None and after is not None:
        if stamp - before.stamp <= tolerance and after.stamp - stamp <= tolerance:
            if after.stamp == before.stamp:
                return before
            fraction = (stamp - before.stamp)/(after.stamp - before.stamp)
            return PoseSample(stamp, before.position*(1-fraction) + after.position*fraction,
                              quaternion_interpolate(before.quaternion, after.quaternion, fraction),
                              before.device_time*(1-fraction) + after.device_time*fraction,
                              max(before.receive_time, after.receive_time))
    # The native pose publisher rounds timestamps to microseconds. Board mode
    # permits that rounding, but never extrapolates a moving camera's pose.
    nearest_tolerance = tolerance if allow_nearest else 1e-6
    candidates = [p for p in (before, after) if p is not None and abs(p.stamp-stamp) <= nearest_tolerance]
    return min(candidates, key=lambda p: abs(p.stamp-stamp)) if candidates else None
