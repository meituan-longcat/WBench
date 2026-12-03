"""Zing-0.5 (seedleap/zing-world-model, 5B causal 4-step DMD) in bf16 at 1248x704, the resolution of
its own WBench evaluation, with the default 97/9 sliding window and attention sink.

Key-conditioned: per-frame W/A/S/D/I/J/K/L strengths, averaged over each latent (4 frames at 24 fps);
the strength of a key is the commanded share of its canonical magnitude.
A causal block is 4 latents (16 frames); the conditioning image is a latent of its own, so the first
block already starts at frame 1. The released code indexes RoPE by absolute latent position, which
must stay below rope_max_seq_len = 1024.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

from .base import WorldModel, key_levels

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "zing-world-model")
WEIGHTS = os.path.join(PROJECT, "weights", "zing-0.5")
HEIGHT, WIDTH = 704, 1248
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # as run.sh; the sliding KV cache fragments memory


def keys(a):
    w, s, a_, d, up, down, left, right = key_levels(a)  # model order W A S D I J K L; I/K look up/down, J/L turn left/right
    return [w, a_, s, d, up, left, down, right]


class Model(WorldModel):
    control = "keys"
    fps = 24
    chunk_frames = 16
    action_frames = 4
    max_frames = 1 + 4 * (1024 - 1)

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "src"))
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
        from zing_v0_5.config import load_config
        from zing_v0_5.pipeline import InferencePipeline
        from zing_v0_5.scheduler import DmdScheduler

        torch.set_grad_enabled(False)
        self.config = load_config(os.path.join(ROOT, "config", "zing.yaml"))
        self.pipe = InferencePipeline(self.config, os.path.join(WEIGHTS, "pretrained"),
                                      os.path.join(WEIGHTS, "generator", "model.pt"))
        self.device = self.pipe.device
        self.pipe.vae.to(self.device)
        self.vae = self.pipe.vae.model
        self.mean = self.pipe.vae.mean.to(self.device, torch.bfloat16).view(1, -1, 1, 1, 1)
        self.std = self.pipe.vae.std.to(self.device, torch.bfloat16).view(1, -1, 1, 1, 1)
        self.unpatchify = unpatchify
        self.scheduler = DmdScheduler
        self.cache = None

    def decode(self, latents, first_chunk):
        # AutoencoderKLWan._decode one latent at a time, keeping its causal feature cache across blocks
        x = self.vae.post_quant_conv(latents.permute(0, 2, 1, 3, 4) * self.std + self.mean)
        frames = []
        for i in range(x.shape[2]):
            self.vae._conv_idx = [0]
            frames.append(self.vae.decoder(x[:, :, i:i + 1], feat_cache=self.vae._feat_map,
                                           feat_idx=self.vae._conv_idx, first_chunk=first_chunk))
        video = self.unpatchify(torch.cat(frames, 2), patch_size=self.vae.config.patch_size).clamp(-1, 1)
        return ((video[0].permute(1, 2, 3, 0).float() * 0.5 + 0.5).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()

    def flow(self, latents, timestep, mode, action, switch=False):
        time = timestep * torch.ones(latents.shape[:2], device=self.device, dtype=torch.float32)
        return self.pipe._model_flow(latents, time, self.context, self.cache, mode, action, switch)

    def set_prompt(self, prompt):
        encoder = self.pipe.text_encoder
        if self.cache is None:  # at reset the GPU is free: as in the repository pipeline, the encoder visits it
            encoder.to(self.device)
            context, lengths = encoder.encode([prompt])
            encoder.to("cpu")
        else:  # mid-session the sliding KV cache fills the GPU: the encoder stays on the CPU
            context, lengths = encoder.encode([prompt])
        self.context = (context.to(self.device, torch.bfloat16), lengths.to(self.device))
        # InferencePipeline.generate at a prompt boundary: the first denoising step of the next block clears the
        # cross-attention cache (the old text's K/V) and pins that block in the sliding window
        self.switch = self.cache is not None

    def reset(self, image, prompt, hfov, seed):
        torch.manual_seed(seed)
        frame = np.array(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.BICUBIC))
        clean = self.pipe.vae.encode(torch.from_numpy(frame).permute(2, 0, 1)[None, :, None]).to(torch.bfloat16)
        self.cache = None  # free the last session's cache before the encoder visits the GPU
        self.set_prompt(prompt)
        self.cache = self.pipe.generator.make_kv_cache()
        # the conditioning latent enters the cache as a clean block with no keys held
        self.flow(clean, 0, "final", torch.zeros((1, 1, 4, 8), device=self.device))
        self.vae.clear_cache()
        self.decode(clean, True)
        return frame

    def step(self, actions, poses):
        action = torch.tensor([keys(a) for a in actions], dtype=torch.float32, device=self.device).view(1, -1, 4, 8)
        latents = torch.randn((1, action.shape[1], 48, HEIGHT // 16, WIDTH // 16), device=self.device, dtype=torch.bfloat16)
        scheduler = self.scheduler(self.config.inference).to(self.device)
        for timestep in scheduler.timesteps:
            latents, _ = scheduler.step(self.flow(latents, timestep, "active", action, self.switch), latents)
            self.switch = False
        self.flow(latents, 0, "final", action)
        return self.decode(latents, False)
