"""ABot-World-0 (amap-cvlab/ABot-World, 5B LongForcing student) in bf16, no quantization.

Key-conditioned: one on/off key combination per block of 3 latents (12 frames, 1 s
at 12 fps), so controls are averaged over each second and held by duty cycle.
The first block decodes 9 frames including the conditioning image.
"""
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageOps

from .base import DutyCycle, WorldModel, key_levels, mean_action

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "ABot-World")
HEIGHT, WIDTH = 704, 1280


KEYS = ["W", "S", "A", "D", "I", "K", "J", "L"]  # in key_levels order; I/K look up/down, J/L turn left/right


class Model(WorldModel):
    control = "keys"
    fps = 12
    chunk_frames = 12
    action_frames = 12
    lead_frames = 4

    def __init__(self):
        os.chdir(ROOT)  # the repository resolves configs/ and checkpoints/ against the working directory
        sys.path.insert(0, ROOT)
        from pipeline import CausalInferencePipeline
        from utils.wan_wrapper import create_vae_from_config
        from wan.modules.helios_kernels import replace_all_norms_with_flash_norms, replace_rope_with_flash_rope

        config = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"),
                                 OmegaConf.load("configs/long_forcing_dmd.yaml"))
        torch.set_grad_enabled(False)
        self.device = torch.device("cuda")
        pipe = CausalInferencePipeline(config, device=self.device, vae=create_vae_from_config(config))
        replace_all_norms_with_flash_norms(pipe.generator.model)
        replace_rope_with_flash_rope()
        self.pipe = pipe.to(dtype=torch.bfloat16).to(self.device)
        self.latent_shape = (1, pipe.num_frame_per_block, pipe.encoder.z_dim, HEIGHT // 16, WIDTH // 16)

    def set_prompt(self, prompt):
        # pipe.set_prompts, which would also drop the stream's image and reference entries: the text entry is replaced
        # and the cross-attention cache (the old text's K/V) is refilled at the next block; T5 stays on the GPU
        pipe = self.pipe
        pipe.conditional_dict.update(pipe.text_encoder(text_prompts=[f"| unknown | {prompt}"], device=self.device))
        for cache in pipe.crossattn_cache:
            cache["is_init"] = False

    def reset(self, image, prompt, hfov, seed):
        torch.manual_seed(seed)
        self.pipe.vae.model.clear_cache()
        self.pipe.conditional_dict = {}
        # no character reference images: first-person navigation only
        self.pipe.set_ref_latent_mask_from_exists_paths(ref_dir="", device=self.device)
        self.pipe.reset_stream(1, dtype=torch.bfloat16, device=self.device)
        self.set_prompt(prompt)
        self.pipe.set_first_frame_latent(image, height=HEIGHT, width=WIDTH, device=self.device)
        self.first = True
        self.duty = DutyCycle()
        return np.asarray(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.LANCZOS))

    def step(self, actions, poses):
        self.pipe.set_act(dict(zip(KEYS, self.duty(key_levels(mean_action(actions))).tolist())), height=HEIGHT, width=WIDTH,
                          num_frames=self.latent_shape[1], device=self.device)
        latents = self.pipe.generate_next_block(torch.randn(self.latent_shape, device=self.device, dtype=torch.bfloat16))
        video = self.pipe.vae.decode_to_pixel(latents, use_cache=True, return_in_cpu=True)
        frames = ((video[0].permute(0, 2, 3, 1).float() * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8).numpy()
        if self.first:  # the first block also decodes the conditioning image
            self.first = False
            return frames[1:]
        return frames
