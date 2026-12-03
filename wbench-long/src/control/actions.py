"""Canonical navigation control.

This module is the only definition of the control representation, its signs and
its magnitudes. Session scripts, model adapters, commanded trajectories and
metrics all import from here.

A control is a constant body-frame velocity held for a whole number of STEP
seconds. Its five components are real multiples of the canonical magnitudes:

    fwd    +1 = walk forward along the heading at SPEED     -1 = backward
    right  +1 = strafe right at SPEED                       -1 = left
    up     +1 = rise at SPEED                               -1 = sink
    yaw    +1 = turn right at YAW_RATE (about +y)           -1 = turn left
    pitch  +1 = look up at PITCH_RATE (about +x)            -1 = look down

so {fwd: 0.6, yaw: -0.5} walks at 0.6 units/s while turning left at 7.5 deg/s.
Camera frame is OpenCV (x right, y down, z forward); poses are camera-to-world
and the world frame is the first camera frame. Horizontal translation follows
the heading (yaw only) on the ground plane, `up` is vertical, and pitch changes
the view and never the direction of travel.

The named actions in ACTIONS are the unit controls of a keyboard; scripts may
use them by name or give any control as a dict of components.
"""
from dataclasses import dataclass, fields
from typing import Dict, Union

SPEED = 1.0        # canonical units per second
YAW_RATE = 15.0    # degrees per second
PITCH_RATE = 15.0  # degrees per second
STEP = 0.5         # seconds; a control changes only on this grid


@dataclass(frozen=True)
class Action:
    fwd: float = 0.0
    right: float = 0.0
    up: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0

    def __neg__(self) -> "Action":
        """The control that undoes this one when held for the same time."""
        return Action(-self.fwd, -self.right, -self.up, -self.yaw, -self.pitch)

    def to_json(self) -> Dict[str, float]:
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != 0}


ACTIONS = {
    "noop": Action(),
    "W": Action(fwd=1),
    "S": Action(fwd=-1),
    "A": Action(right=-1),
    "D": Action(right=1),
    "left": Action(yaw=-1),
    "right": Action(yaw=1),
    "up": Action(pitch=1),
    "down": Action(pitch=-1),
    "W+left": Action(fwd=1, yaw=-1),
    "W+right": Action(fwd=1, yaw=1),
    "S+left": Action(fwd=-1, yaw=-1),
    "S+right": Action(fwd=-1, yaw=1),
}


def parse(action: Union[str, Dict[str, float]]) -> Action:
    """A script's action: a name from ACTIONS or a dict of components."""
    if isinstance(action, str):
        return ACTIONS[action]
    return Action(**action)
