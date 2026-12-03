"""Waypoint-1.5-1B (Overworld, Wayfarer-Labs/world_engine) in bf16, no quantization, official 4-step sigmas.

Key-conditioned: one controller input per latent frame (4 frames at 60 fps),
buttons are Windows virtual-key codes (W=87, A=65, S=83, D=68) and mouse is the
raw pointer displacement (dx right, dy down) summed over the latent frame, as in
the Biome client. The model has no degrees-per-count mapping (it was trained on
hundreds of games) and its response saturates (20 and 33 counts/deg both give
about 9-10 deg/s of yaw), so YAW_COUNTS and PITCH_COUNTS were calibrated on L0
left/up cases (alpine_trail, downtown_avenue) to give about 15 deg/s. The seed
image is appended as 4 identical frames (examples/gen_sample.py); the model
works at 720p and its autoencoder squeezes 16:9 to 16:8 internally. No text
conditioning in this checkpoint, so the prompt and hfov are unused.

Deviation: world_engine pins torch 2.11; with torch 2.8 the
`compute_q_blocks=False` argument of BlockMask.from_kv_blocks is removed in
third_party/world_engine/src/model/kv_cache.py (it only skips the backward-pass
q-block indices, so the forward pass is unchanged).
"""
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from src.control.actions import PITCH_RATE, YAW_RATE
from .base import DutyCycle, WorldModel, key_levels, mean_action

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "weights", "Waypoint-1.5-1B")
AE = os.path.join(ROOT, "weights", "taehv1_5")
HEIGHT, WIDTH = 720, 1280
LATENT_HZ = 15
YAW_COUNTS, PITCH_COUNTS = 80.0, 100.0  # pointer counts per degree of yaw / pitch (calibrated)
W, A, S, D = 87, 65, 83, 68


def control(a, duty):
    """Buttons held by duty cycle and the mouse displacement of one latent frame at the commanded rate."""
    buttons = {key for key, on in zip((W, S, A, D), duty(key_levels(a))[:4]) if on}
    dx = YAW_COUNTS * YAW_RATE / LATENT_HZ * a.yaw
    dy = -PITCH_COUNTS * PITCH_RATE / LATENT_HZ * a.pitch
    return buttons, (dx, dy)


class Model(WorldModel):
    control = "keys"
    fps = 60
    chunk_frames = 4
    action_frames = 4
    lead_frames = 0
    # ring-buffer KV cache and RoPE computed on the fly: no hard limit (trained context is 512 latents, 34 s)
    max_frames = None

    def __init__(self):
        from world_engine import CtrlInput, WorldEngine

        self.ctrl = CtrlInput
        self.engine = WorldEngine(CKPT, model_config_overrides={"ae_uri": AE}, device="cuda")

    def reset(self, image, prompt, hfov, seed):
        torch.manual_seed(seed)
        self.engine.reset()
        self.duty = DutyCycle()
        frame = np.asarray(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.LANCZOS))
        self.engine.append_frame(torch.from_numpy(np.repeat(frame[None], 4, axis=0)))
        return frame

    def step(self, actions, poses):
        buttons, mouse = control(mean_action(actions), self.duty)
        return self.engine.gen_frame(ctrl=self.ctrl(button=buttons, mouse=mouse)).cpu().numpy()
