"""SolarWM-5B Stage2 (junchaoh-cs/SolarWM-Wan2.2-5B, SolarWM-5B-sgf-stage2-81f, arXiv 2609.02886), the
autoregressive Wan2.2-TI2V-5B camera model distilled by DMD via self-gradient forcing, in bf16 at 864x480,
16 fps, with the release-default weights and the released infer_stage2_sgf_camera_length.yaml: chunks of 3
latents (12 frames) denoised in 4 warped steps [1000, 750, 500, 250] over one persistent rolling KV cache of
six chunks, each chunk then written to the cache at timestep 0 (_stage2_self_forcing_latents). The first
chunk holds the image latent and 2 generated latents (8 new frames), so lead_frames = 4. Text and VAE come
from Wan2.2-TI2V-5B.

Pose-conditioned through fused PRoPE in every layer. As build_camera_tokens does with a dataset camera,
latent k takes the camera-to-world pose of its first frame (Wan's 0, 1, 5, 9, ... alignment), relative to
the first frame (here the commanded world), inverted to a view matrix in float32, with the fixed
normalised intrinsics of the release (the case hfov is ignored). Training cameras are metric, so one
canonical unit is taken as one metre: 1 unit/s is a walking pace. The camera-length route sets no
translation guards, as here.

The query positions of the window RoPE are capped at the 21 training latents and the cache keeps six chunks,
so there is no length limit; the release runs camera tracks of any length this way.

The release generates a whole camera track known up front, but each chunk only reads the cameras of its
own latents and the cache, so this adapter runs the chunk loop one chunk per step. Deviations:
  * noise is drawn per chunk from the case seed, not as one track-sized tensor before the loop;
  * the VAE decodes chunk by chunk through cached_decode with one continuous cache, as
    decode_streaming_chunks does with 60-latent tiles;
  * the image is centre-cropped to 864x480 (bilinear) as the release's decode_video does with a video.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

from .base import WorldModel

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "SolarWM")
WEIGHTS = os.path.join(PROJECT, "weights", "SolarWM-Wan2.2-5B")
CONFIG = os.path.join(ROOT, "configs", "examples", "wan22_ti2v_5b", "infer_stage2_sgf_camera_length.yaml")
HEIGHT, WIDTH = 480, 864
BLOCK = 3            # latents per chunk (num_frame_per_block)
METRES_PER_UNIT = 1.0


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = 4 * BLOCK
    action_frames = 4  # one pose per latent
    lead_frames = 4    # the first chunk returns 8 new frames

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "src"))
        from solarwm.config import load_config
        from solarwm.backends.wan22.runtime.data import FX_NORM, FY_NORM, _torch_invert_se3_fp32
        from solarwm.backends.wan22.runtime.stage0p5 import expand_timesteps_to_tokens
        from solarwm.backends.wan22.runtime.stage2 import _generation_steps, build_stage2_generation_provider

        torch.set_grad_enabled(False)
        config = load_config(CONFIG, [f"model.base_path={WEIGHTS}/SolarWM-5B-base",
                                      f"checkpoint.path={WEIGHTS}/SolarWM-5B-sgf-stage2-81f"]).values
        self.p = build_stage2_generation_provider(config)
        self.role = "model"
        self.p._load_role(self.role)
        self.device = self.p.device
        self.tokens = int(config["model"]["frame_sequence_length"])
        self.steps = _generation_steps(self.p)
        self.expand, self.invert = expand_timesteps_to_tokens, _torch_invert_se3_fp32
        K = torch.tensor([[FX_NORM, 0, 0.5], [0, FY_NORM, 0.5], [0, 0, 1]], dtype=torch.float32)
        self.K = K.expand(1, BLOCK * self.tokens, 3, 3).contiguous().to(self.device)

    def set_prompt(self, prompt):
        # T5 stays on the GPU throughout; the cross-attention cache holds the old text's K/V, so it starts afresh
        self.cond = self.p.text_encoder([prompt])
        self.cross = self.p.allocate_crossattn_cache(1, dtype=torch.bfloat16, device=self.device)

    def reset(self, image, prompt, hfov, seed):
        p = self.p
        frame = np.array(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.BILINEAR))
        pixels = torch.from_numpy(frame).permute(2, 0, 1).float() / 127.5 - 1
        pixels = pixels[None, :, None].to(self.device, torch.bfloat16)  # (1, C, 1, H, W)
        self.first = p.vae.encode(pixels).to(torch.bfloat16)        # (1, 1, 48, 30, 54)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.kv = p.allocate_kv_cache(1, dtype=torch.bfloat16, device=self.device)
        self.set_prompt(prompt)
        p.vae.module.clear_cache()
        self.start = 0  # first latent of the next chunk
        return frame

    def camera(self, poses):
        c2w = poses[::4].astype(np.float32)  # first frame of each latent
        if self.start == 0:  # latent 0 is the image, at the origin
            c2w = np.concatenate([np.eye(4, dtype=np.float32)[None], c2w])
        c2w[:, :3, 3] *= METRES_PER_UNIT
        viewmats = self.invert(torch.from_numpy(c2w)).to(self.device)
        return {"viewmats": viewmats[:, None].expand(-1, self.tokens, -1, -1).reshape(1, -1, 4, 4), "K": self.K}

    def noise(self, shape):
        return torch.randn(shape, generator=self.gen, device=self.device, dtype=torch.bfloat16)

    def step(self, actions, poses):
        p, first, start = self.p, self.start == 0, self.start
        camera = self.camera(poses)
        shape = (1, BLOCK, *self.first.shape[2:])
        kwargs = dict(sequence_length=BLOCK * self.tokens, kv_cache=self.kv, crossattn_cache=self.cross,
                      current_start=start * self.tokens, cache_start=0)
        latents = self.noise(shape)
        if first:
            latents[:, 0] = self.first[:, 0]
        # _stage2_self_forcing_latents, one chunk
        for i, step in enumerate(self.steps):
            timestep = torch.full((1, BLOCK), float(step.item()), device=self.device, dtype=torch.bfloat16)
            if first:
                timestep[:, 0] = 0.0
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                flow = p.diffusion(latents, self.cond, camera, self.expand(timestep, self.tokens),
                                   cache_update_policy="none", **kwargs)
                x0 = p.diffusion.flow_to_x0(latents, flow, timestep)
            if first:
                x0 = x0.clone()
                x0[:, :1] = self.first
            if i + 1 < len(self.steps):
                next_t = torch.full((1, BLOCK), float(self.steps[i + 1].item()), device=self.device,
                                    dtype=torch.float32)
                if first:
                    next_t[:, 0] = 0.0
                renoise = self.noise(tuple(x0.shape))
                latents = p.diffusion.scheduler.add_noise(x0.flatten(0, 1).float(), renoise.flatten(0, 1).float(),
                                                          next_t.flatten(0, 1)).unflatten(0, (1, BLOCK))
                latents = latents.to(torch.bfloat16)
                if first:
                    latents = latents.clone()
                    latents[:, :1] = self.first
            else:
                latents = x0
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            commit = torch.zeros((1, BLOCK), device=self.device, dtype=torch.bfloat16)
            p.diffusion(latents, self.cond, camera, self.expand(commit, self.tokens),
                        cache_update_policy="commit_detached", **kwargs)
        self.start += BLOCK

        # decode_streaming_chunks, one chunk of the continuous cache
        clip = latents.permute(0, 2, 1, 3, 4).contiguous()  # (1, 48, 3, 30, 54)
        with torch.autocast(device_type="cuda", dtype=clip.dtype):
            video = p.vae.module.cached_decode(clip, p.vae._scale(clip[0]))
        video = video.float().clamp_(-1, 1)[0].permute(1, 2, 3, 0)  # (frames, H, W, 3)
        frames = ((video + 1.0) * 127.5).round().to(torch.uint8).cpu().numpy()
        return frames[1:] if first else frames  # the first chunk also decodes the image latent
