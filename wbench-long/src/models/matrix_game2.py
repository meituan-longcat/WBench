"""Matrix-Game 2.0 (SkyworkAI/Matrix-Game, Matrix-Game-2), universal base_distilled_model (1.8B causal
Wan DiT, 3-step distilled) in bf16 at 352x640, with the released inference_universal.yaml. The code is
a `git archive` of Matrix-Game-2 from the same commit as third_party/Matrix-Game (whose sparse
checkout holds only Matrix-Game-3), in third_party/Matrix-Game-2.

Key-conditioned: per-frame keyboard [W, S, A, D], held by duty cycle, and mouse [pitch, yaw]
(+ = up / right, as in the repository's I/K/J/L map). The mouse has no defined degrees per unit
(the interactive demo's 0.1 gave about 18 deg/s yaw and 11 deg/s pitch), so MOUSE_YAW and
MOUSE_PITCH were calibrated on L0 left/up cases (alpine_trail, downtown_avenue) to about 15 deg/s.
The released code exports video at 12 fps (utils/visualize.py), used as the native frame rate.
The model has no text branch, so prompt and hfov are unused.

Streaming follows CausalInferenceStreamingPipeline: blocks of 3 latents (12 frames, 1 s; the first
block decodes the conditioning-image latent too, so it adds 8 frames), 3 denoising steps, a clean
re-run that writes the rolling KV cache (local_attn_size 6 latents), and the cached causal VAE
decoder. Each block sees the commands of its own frames only. The self-attention RoPE table has
1024 latent positions; the last whole block ends at latent 1022, so a session stops at 4089 frames.

Deviations: the image conditioning (image + zero frames through the causal VAE, as the official
scripts build it for their whole length) is encoded for 32 latents and its last latent repeated to
1023; past latent 16 the encoded zero frames are bitwise identical, so this equals the full encode
(36 s per session otherwise). The VAE decoder is not torch.compile'd; the seed image is cropped and
resized with PIL (bilinear) instead of torchvision's Resize.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

from src.control.actions import Action
from .base import DutyCycle, WorldModel, key_levels

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(ROOT, "third_party", "Matrix-Game-2")
CKPT = os.path.join(ROOT, "weights", "Matrix-Game-2.0")
HEIGHT, WIDTH = 352, 640
BLOCK = 3  # latents per causal block (num_frame_per_block)
LATENTS = 1023  # 341 whole blocks inside the 1024-position RoPE table
ENCODED = 32  # image-conditioning latents encoded; from latent 17 on they are bitwise identical
MOUSE_YAW, MOUSE_PITCH = 0.083, 0.13  # mouse value per unit of commanded yaw / pitch rate (calibrated)


def condition(a, duty):
    """Per-frame keyboard [W, S, A, D] and mouse [pitch, yaw]."""
    return duty(key_levels(a))[:4].tolist(), [MOUSE_PITCH * a.pitch, MOUSE_YAW * a.yaw]


class Model(WorldModel):
    control = "keys"
    fps = 12
    chunk_frames = 4 * BLOCK
    action_frames = 1
    lead_frames = 4  # the first block returns 8 new frames
    max_frames = 1 + 4 * (LATENTS - 1)

    def __init__(self):
        sys.path.insert(0, CODE)
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from demo_utils.constant import ZERO_VAE_CACHE
        from demo_utils.vae_block3 import VAEDecoderWrapper
        from pipeline import CausalInferencePipeline
        from utils.wan_wrapper import WanDiffusionWrapper
        from wan.vae.wanx_vae import get_wanx_vae_wrapper

        torch.set_grad_enabled(False)
        self.device = torch.device("cuda")
        self.cache_len = len(ZERO_VAE_CACHE)
        config = OmegaConf.load(os.path.join(CODE, "configs", "inference_yaml", "inference_universal.yaml"))
        config.model_kwargs.model_config = os.path.join(CODE, config.model_kwargs.model_config)
        generator = WanDiffusionWrapper(**config.model_kwargs, is_causal=True)
        decoder = VAEDecoderWrapper()
        vae_state = torch.load(os.path.join(CKPT, "Wan2.1_VAE.pth"), map_location="cpu")
        decoder.load_state_dict({k: v for k, v in vae_state.items() if "decoder." in k or "conv2" in k})
        self.pipe = CausalInferencePipeline(config, generator=generator, vae_decoder=decoder)
        self.pipe.generator.load_state_dict(load_file(os.path.join(CKPT, "base_distilled_model", "base_distill.safetensors")))
        self.pipe.to(device=self.device, dtype=torch.bfloat16)
        self.pipe.vae_decoder.to(torch.float16).eval()
        self.vae = get_wanx_vae_wrapper(CKPT, torch.float16).to(self.device, torch.bfloat16)

    def reset(self, image, prompt, hfov, seed):
        torch.manual_seed(seed)
        frame = np.array(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.BILINEAR))
        pixels = torch.from_numpy(frame).permute(2, 0, 1)[None, :, None].to(self.device, torch.bfloat16) / 127.5 - 1.0
        video = torch.cat([pixels.cpu(), torch.zeros((1, 3, 4 * (ENCODED - 1), HEIGHT, WIDTH), dtype=torch.bfloat16)], dim=2)
        latent = self.vae.encode(video, device=self.device, tiled=True, tile_size=[44, 80], tile_stride=[23, 38]).to(self.device)
        latent = torch.cat([latent, latent[:, :, -1:].expand(-1, -1, LATENTS - ENCODED, -1, -1)], dim=2)
        mask = torch.zeros_like(latent[:, :4])
        mask[:, :, 0] = 1
        self.cond_concat = torch.cat([mask, latent], dim=1).to(torch.bfloat16)
        self.visual_context = self.vae.clip.encode_video(pixels).to(torch.bfloat16)
        self.pipe._initialize_kv_cache(batch_size=1, dtype=torch.bfloat16, device=self.device)
        self.pipe._initialize_kv_cache_mouse_and_keyboard(batch_size=1, dtype=torch.bfloat16, device=self.device)
        self.pipe._initialize_crossattn_cache(batch_size=1, dtype=torch.bfloat16, device=self.device)
        self.vae_cache = [None] * self.cache_len
        self.duty = DutyCycle()
        keyboard, mouse = condition(Action(), self.duty)
        self.keyboard, self.mouse = [keyboard], [mouse]  # per-frame commands so far
        self.start = 0  # first latent of the next block
        return frame

    def generate(self, noisy, cond, timestep):
        p = self.pipe
        return p.generator(noisy_image_or_video=noisy, conditional_dict=cond, timestep=timestep, kv_cache=p.kv_cache1,
                           kv_cache_mouse=p.kv_cache_mouse, kv_cache_keyboard=p.kv_cache_keyboard,
                           crossattn_cache=p.crossattn_cache, current_start=self.start * p.frame_seq_length)[1]

    def step(self, actions, poses):
        for a in actions:
            keyboard, mouse = condition(a, self.duty)
            self.keyboard.append(keyboard)
            self.mouse.append(mouse)
        cond = {"cond_concat": self.cond_concat[:, :, self.start:self.start + BLOCK], "visual_context": self.visual_context,
                "mouse_cond": torch.tensor(self.mouse, device=self.device, dtype=torch.bfloat16)[None],
                "keyboard_cond": torch.tensor(self.keyboard, device=self.device, dtype=torch.bfloat16)[None]}
        # CausalInferenceStreamingPipeline.inference, steps 3.1-3.3, for one block
        steps = self.pipe.denoising_step_list
        noisy = torch.randn((1, 16, BLOCK, HEIGHT // 8, WIDTH // 8), device=self.device, dtype=torch.bfloat16)
        for i, t in enumerate(steps):
            timestep = torch.full((1, BLOCK), t, device=self.device, dtype=torch.int64)
            denoised = self.generate(noisy, cond, timestep)
            if i < len(steps) - 1:
                flat = denoised.transpose(1, 2).flatten(0, 1)
                noisy = self.pipe.scheduler.add_noise(flat, torch.randn_like(flat),
                                                      steps[i + 1] * torch.ones(BLOCK, device=self.device, dtype=torch.long))
                noisy = noisy.unflatten(0, (1, BLOCK)).transpose(1, 2)
        self.generate(denoised, cond, torch.full((1, BLOCK), self.pipe.args.context_noise, device=self.device, dtype=torch.int64))
        video, self.vae_cache = self.pipe.vae_decoder(denoised.transpose(1, 2).half(), *self.vae_cache)
        frames = ((video[0].permute(0, 2, 3, 1).float() + 1) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
        first = self.start == 0
        self.start += BLOCK
        return frames[1:] if first else frames  # the first block also decodes the conditioning-image latent
