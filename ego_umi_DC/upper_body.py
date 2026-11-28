"""Display-only upper-body estimate from a head camera and stereo midpoints.

There are no measured shoulder/elbow poses. The head's horizontal orientation
stands in for torso heading; a downward/outward bend resolves the arm ambiguity.
This module never changes tracked device transforms or exported pose samples.
"""
from dataclasses import dataclass
import math

import numpy as np
import rerun as rr

from .geometry import quaternion_matrix

UP = np.array([0., 0., 1.])
RED = (255, 65, 65)
GRAY = (130, 130, 130)
ROOT = "world/upper_body"


@dataclass(frozen=True)
class BodyPose:
    position: object
    quaternion: object
    stale: bool = False


def horizontal_basis(quaternion):
    rotation = quaternion_matrix(quaternion)
    # Optical X stays horizontal during a normal nod, unlike the optical Z
    # projection near a straight-down gaze. Ignore head pitch/roll for shoulders.
    right = rotation[:, 0].copy()
    right[2] = 0.
    if np.linalg.norm(right) < 1e-6:
        forward = rotation[:, 2].copy()
        forward[2] = 0.
        right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    return right, np.cross(UP, right)


def elbow_position(shoulder, hand, right, forward, side, upper, forearm):
    delta = hand-shoulder
    distance = float(np.linalg.norm(delta))
    pole = -UP + side*.35*right - .1*forward
    if distance < 1e-8:
        return shoulder + .5*(upper+forearm)*pole/np.linalg.norm(pole)
    direction = delta/distance
    bend = pole-direction*(pole @ direction)
    if np.linalg.norm(bend) < 1e-6:
        # A fixed, non-parallel fallback also covers vertical/overhead targets.
        axis = min((right, forward, UP), key=lambda axis: abs(axis @ direction))
        bend = axis-direction*(axis @ direction)
    bend /= np.linalg.norm(bend)
    if distance >= upper+forearm:
        # Preserve the real endpoints for an unreachable target. Only the
        # illustrative arm stretches; do not clamp or relocate a tracked hand.
        return shoulder + delta*(upper/(upper+forearm))
    if distance <= abs(upper-forearm):
        # Near a fully folded pose, relax the two nominal lengths equally.
        upper = forearm = .5*(upper+forearm)
    along = (upper*upper-forearm*forearm+distance*distance)/(2*distance)
    height = math.sqrt(max(0., upper*upper-along*along))
    return shoulder + along*direction + height*bend


def estimate_upper_body(poses, settings):
    """Return current polylines/joints, with no fabricated missing devices."""
    head = poses.get("head")
    hands = {r: poses[r] for r in ("left_hand", "right_hand") if r in poses}
    if not settings.enabled or head is None or not hands:
        return {}
    right, forward = horizontal_basis(head.quaternion)
    head_p = np.asarray(head.position, float)
    neck = head_p - settings.head_to_neck_m*UP - settings.neck_back_m*forward
    parts = {"neck": (np.array([head_p, neck]), np.array([neck]), head.stale)}
    for role, hand in hands.items():
        side = -1 if role == "left_hand" else 1
        shoulder = neck-settings.neck_to_shoulder_m*UP+side*.5*settings.shoulder_width_m*right
        hand_p = np.asarray(hand.position, float)
        elbow = elbow_position(shoulder, hand_p, right, forward, side,
                               settings.upper_arm_m, settings.forearm_m)
        parts[role] = (np.array([neck, shoulder, elbow, hand_p]),
                       np.array([shoulder, elbow]), head.stale or hand.stale)
    return parts


class UpperBodyRenderer:
    """One temporal entity per body part; no history trails for the red bones."""
    def __init__(self, settings):
        self.settings = settings
        self.cache = {}
        self.last_stamp = -math.inf

    def log(self, stamp, poses, emit):
        # Device streams can arrive at different times. Never put a new combined
        # pose earlier than the latest device state already included in it.
        stamp = max(float(stamp), self.last_stamp)
        parts = estimate_upper_body(poses, self.settings)
        for name in self.cache.keys()-parts.keys():
            emit(stamp, f"{ROOT}/{name}", rr.Clear(recursive=True))
        updated = {}
        for name, (line, joints, stale) in parts.items():
            key = (line.tobytes(), bool(stale))
            updated[name] = key
            if key == self.cache.get(name):
                continue
            color = GRAY if stale else RED
            emit(stamp, f"{ROOT}/{name}/bones",
                 rr.LineStrips3D([line], colors=[color], radii=.006),
                 rr.AnyValues(estimated=True, state="STALE" if stale else "ESTIMATED"))
            emit(stamp, f"{ROOT}/{name}/joints",
                 rr.Points3D(joints, colors=[color], radii=.012, show_labels=False))
        self.cache = updated
        self.last_stamp = stamp
