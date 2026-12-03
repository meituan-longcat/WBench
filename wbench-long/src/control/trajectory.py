"""Commanded camera trajectory of a timeline, in closed form.

A timeline is a list of (Action, seconds). Each segment has constant
velocity and constant turn rate, so the pose at any time is exact and does not
depend on the rate a model samples it at.
"""
from typing import List, Sequence, Tuple

import numpy as np

from .actions import PITCH_RATE, SPEED, YAW_RATE, Action

Timeline = Sequence[Tuple[Action, float]]


def _advance(pos, yaw, pitch, a, dt):
    """State after holding action `a` for `dt` seconds. Angles in radians."""
    k = np.deg2rad(YAW_RATE) * a.yaw
    yaw1 = yaw + k * dt
    if k == 0:
        int_sin, int_cos = np.sin(yaw) * dt, np.cos(yaw) * dt
    else:
        int_sin = (np.cos(yaw) - np.cos(yaw1)) / k
        int_cos = (np.sin(yaw1) - np.sin(yaw)) / k
    # heading forward = (sin yaw, 0, cos yaw), heading right = (cos yaw, 0, -sin yaw)
    dx = SPEED * (a.fwd * int_sin + a.right * int_cos)
    dz = SPEED * (a.fwd * int_cos - a.right * int_sin)
    return pos + np.array([dx, -SPEED * a.up * dt, dz]), yaw1, pitch + np.deg2rad(PITCH_RATE) * a.pitch * dt


def _pose(pos, yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    c2w = np.eye(4)
    c2w[:3, :3] = rot_y @ rot_x
    c2w[:3, 3] = pos
    return c2w


def commanded_poses(timeline: Timeline, times: Sequence[float]) -> np.ndarray:
    """Camera-to-world poses (N, 4, 4) at ascending `times` (seconds)."""
    starts = np.concatenate([[0.0], np.cumsum([sec for _, sec in timeline])])
    poses = np.empty((len(times), 4, 4))
    pos, yaw, pitch, seg = np.zeros(3), 0.0, 0.0, 0
    for i, t in enumerate(times):
        while seg < len(timeline) - 1 and t >= starts[seg + 1]:
            pos, yaw, pitch = _advance(pos, yaw, pitch, *timeline[seg])
            seg += 1
        poses[i] = _pose(*_advance(pos, yaw, pitch, timeline[seg][0], t - starts[seg]))
    return poses


def actions_at(timeline: Timeline, times: Sequence[float]) -> List[Action]:
    """Action held at each of `times`; a boundary belongs to the segment it opens."""
    starts = np.cumsum([sec for _, sec in timeline])
    return [timeline[min(np.searchsorted(starts, t, side="right"), len(timeline) - 1)][0] for t in times]


def pose_distance(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(translation distance, rotation angle in degrees) between two poses."""
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

