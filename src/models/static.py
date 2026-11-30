"""Reference baseline: repeats the conditioning frame for the whole session.

It obeys every hold and nothing else, so it bounds what the control and revisit
metrics give a model that never moves.
"""
import numpy as np
from PIL import Image

from src.models.base import WorldModel


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = 16
    action_frames = 16

    def reset(self, image, prompt, hfov, seed):
        self.frame = np.asarray(Image.open(image).convert("RGB"))
        return self.frame

    def step(self, actions, poses):
        return np.repeat(self.frame[None], len(actions), axis=0)
