"""World-model adapter contract.

A session is streamed chunk by chunk. For every frame it has to produce, the
adapter receives the control held while that frame is generated and the commanded
camera pose at that frame, so pose-conditioned and key-conditioned models are
driven by the same script.

Key-conditioned models take one input per group of `action_frames` frames. The
adapter averages the controls of the group and turns each component into how
much of the time its key is held: a model whose input is a key strength gets the
fraction directly, and a model whose keys are on or off holds them on that
fraction of its inputs (DutyCycle). Turn and tilt rates go straight to models
with a continuous mouse input. Vertical motion has no key.

Frame 0 is the conditioning image. Frame j shows t = (j + lead_frames) / fps:
models whose first chunk is shorter than the rest start `lead_frames` late, which
keeps every later chunk boundary on the action grid. Sessions open with a hold,
so no motion falls into the shortened first chunk.

A model with a hard length limit (max_frames) is restarted from the last frame
it generated whenever it reaches the limit (generate.py).

Adapters live in src/models/<name>.py and expose `Model`.
"""
import importlib
from dataclasses import astuple
from typing import List, Optional

import numpy as np

from src.control.actions import Action


class WorldModel:
    control: str         # "pose": steered by the commanded camera pose; "keys": by the held keys only
    fps: int             # output frames per second
    chunk_frames: int    # frames returned by one step()
    action_frames: int   # frames that share one model input
    lead_frames: int = 0  # the first step() returns chunk_frames - lead_frames frames
    max_frames: Optional[int] = None  # hard length limit of the released model (e.g. its positional encoding)

    def reset(self, image: str, prompt: str, hfov: float, seed: int) -> np.ndarray:
        """Start a session from `image`. Returns frame 0 as the model sees it, (H, W, 3) uint8 RGB."""
        raise NotImplementedError

    def step(self, actions: List[Action], poses: np.ndarray) -> np.ndarray:
        """Generate the next chunk.

        actions: commanded control per frame (src.control.actions.Action).
        poses:   commanded camera-to-world pose per frame, (n, 4, 4), OpenCV axes,
                 world = camera at t = 0, canonical units.
        Returns (n, H, W, 3) uint8 RGB.
        """
        raise NotImplementedError


def mean_action(actions: List[Action]) -> Action:
    return Action(*np.mean([astuple(a) for a in actions], axis=0))


def key_levels(a: Action) -> np.ndarray:
    """Share of the time each key is held: W, S, A, D, look up, look down, turn left, turn right."""
    if a.up:
        raise ValueError(f"{a}: vertical motion has no key")
    return np.clip([a.fwd, -a.fwd, -a.right, a.right, a.pitch, -a.pitch, -a.yaw, a.yaw], 0.0, 1.0)


class DutyCycle:
    """Holds each key on a share of the inputs equal to its level (sigma-delta, per session)."""

    def __init__(self):
        self.err = np.zeros(8)

    def __call__(self, levels: np.ndarray) -> np.ndarray:
        self.err += levels
        held = self.err >= 0.5
        self.err -= held
        return held


def load_model(name: str) -> WorldModel:
    return importlib.import_module(f"src.models.{name}").Model()
