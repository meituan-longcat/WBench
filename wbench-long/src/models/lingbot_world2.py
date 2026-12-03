"""LingBot-World 2.0 1.3B causal fast (robbyant/lingbot-world-v2-1.3b-causal-fast) in bf16.

Pose-conditioned at 832x480, 16 fps. One step denoises a chunk of 4 latents
(16 frames) in 4 steps against a KV cache of 18 latents with 6 sink latents, as
the official causal_fast inference does. The first chunk decodes 13 frames
including the conditioning image, so lead_frames = 4. Absolute RoPE over 1024
latents limits a session to 1 + 4 * 1023 frames (4 min 16 s).

Each latent is conditioned on the camera pose at its last frame, given as the
relative pose to the previous latent (Pluecker rays, intrinsics from the case
hfov). Offline, the model divides those translations by the largest step of the
whole clip; a stream cannot see ahead, so they are scaled by the constant
STEP_SCALE instead: walking at 1 canonical unit/s steps 1 per latent, the
normalised step of a constant-speed training clip.
"""
import os
import sys

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageOps

from .base import WorldModel

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "lingbot-world-v2")
CKPT = os.path.join(PROJECT, "weights", "lingbot-world-v2-1.3b-causal-fast")
ASSETS = os.path.join(PROJECT, "weights", "lingbot-world-v2-14b-causal-fast")  # T5, VAE and tokenizer
HEIGHT, WIDTH = 480, 832
CHUNK = 4                       # latents per step
LOCAL_ATTN, SINK = 18, 6        # KV cache window and sink, in latents
TIMESTEPS = [0, 250, 500, 750]  # indices into the shifted 1000-step schedule (official default)
STEP_SCALE = 4.0                # model translation per canonical unit: 1 unit/s = 0.25 per latent -> 1
Y_LATENTS = 30                  # the VAE latent of the zero frames after the image is constant from here on


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = 16
    action_frames = 4  # one pose per latent
    lead_frames = 4
    max_frames = 1 + 4 * 1023
    task = "i2v-1.3B"
    ckpt = CKPT

    def __init__(self):
        sys.path.insert(0, ROOT)
        import wan
        from wan.configs import WAN_CONFIGS
        from wan.modules import attention
        from wan.utils.cam_utils import get_plucker_embeddings

        attention.FLASH_ATTN_3_AVAILABLE = False  # the installed FA3 beta returns (out, lse); the repo expects out
        torch.set_grad_enabled(False)
        self.cfg = WAN_CONFIGS[self.task]
        self.pipe = wan.WanI2VCausal(self.cfg, self.ckpt, local_attn_size=LOCAL_ATTN, sink_size=SINK, assets_dir=ASSETS)
        self.device = self.pipe.device
        self.pipe.scheduler.set_timesteps(self.cfg.num_train_timesteps, shift=self.cfg.sample_shift)
        self.timesteps = self.pipe.scheduler.timesteps[TIMESTEPS].to(self.device)
        self.plucker = get_plucker_embeddings
        self.frame_seqlen = HEIGHT // 16 * WIDTH // 16
        self.kv_size = self.frame_seqlen * LOCAL_ATTN
        self.kv_cache = self.cross_cache = None

    def set_prompt(self, prompt):
        t5 = self.pipe.text_encoder
        if self.kv_cache is None:  # at reset the GPU is free: T5 visits it
            t5.model.to(self.device)
            self.context = t5([prompt], self.device)
            t5.model.cpu()
        else:  # mid-session the 14B model (one GPU) and its KV cache leave no room for T5: it stays on the CPU
            self.context = [c.to(self.device) for c in t5([prompt], torch.device("cpu"))]
        self.new_text = True  # the next forward refills the cross-attention cache, which holds the old text's K/V

    def reset(self, image, prompt, hfov, seed):
        self.gen = torch.Generator(self.device).manual_seed(seed)
        img = ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.LANCZOS)
        self.kv_cache = self.cross_cache = None  # free the last segment's caches before T5 visits the GPU
        self.set_prompt(prompt)

        # image latent followed by the latents of zero frames; mask marks the image latent
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(127.5).sub(1)
        video = torch.cat([x[:, None], torch.zeros(3, 4 * (Y_LATENTS - 1), HEIGHT, WIDTH)], 1)
        latents = self.pipe.vae.encode([video.to(self.device)])[0]
        mask = torch.zeros(4, Y_LATENTS, HEIGHT // 8, WIDTH // 8, device=self.device)
        mask[:, 0] = 1
        self.y = torch.cat([mask, latents])

        f = WIDTH / (2 * np.tan(np.deg2rad(hfov) / 2))
        self.K = torch.tensor([[f, f, WIDTH / 2, HEIGHT / 2]], device=self.device)
        head_dim = self.cfg.dim // self.cfg.num_heads
        self.kv_cache = self.pipe._initialize_self_kv_cache(
            self.cfg.num_layers, [1, self.kv_size, self.cfg.num_heads, head_dim], torch.bfloat16, self.device)
        self.cross_cache = self.pipe._initialize_crossattn_cache(
            self.cfg.num_layers, [1, self.cfg.text_len, self.cfg.num_heads, head_dim], torch.bfloat16, self.device)
        self.pipe.vae.model.clear_cache()
        self.latent = 0
        self.pose = np.eye(4)
        return np.asarray(img)

    def step(self, actions, poses):
        start = self.latent
        c2w = poses[3::4]  # the last frame of each latent
        if start == 0:  # latent 0 is the conditioning image
            c2w = np.concatenate([np.eye(4)[None], c2w])
        rel = np.linalg.inv(np.concatenate([self.pose[None], c2w[:-1]])) @ c2w
        rel[:, :3, 3] *= STEP_SCALE
        self.pose = c2w[-1]
        emb = self.plucker(torch.from_numpy(rel).float().to(self.device), self.K, HEIGHT, WIDTH)
        emb = rearrange(emb, "f (h c1) (w c2) c -> 1 (c c1 c2) f h w", c1=8, c2=8).to(torch.bfloat16)

        y = self.y[:, torch.arange(start, start + CHUNK).clamp(max=Y_LATENTS - 1)]
        kwargs = dict(context=[self.context[0]], seq_len=CHUNK * self.frame_seqlen, y=[y],
                      dit_cond_dict={"c2ws_plucker_emb": (emb,)}, kv_cache=self.kv_cache,
                      crossattn_cache=self.cross_cache, current_start=start * self.frame_seqlen,
                      max_attention_size=self.kv_size, frame_seqlen=self.frame_seqlen)
        shape = (16, CHUNK, HEIGHT // 8, WIDTH // 8)
        latent = torch.randn(shape, generator=self.gen, device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i, t in enumerate(self.timesteps):
                flow = self.pipe.model(x=[latent], t=t[None], cross_attn_first_call=self.new_text and i == 0,
                                       **kwargs)[0]
                x0 = self.pipe._convert_flow_pred_to_x0(flow, latent, t, self.pipe.scheduler)
                if i < len(self.timesteps) - 1:
                    noise = torch.randn(shape, generator=self.gen, device=self.device)
                    latent = self.pipe.scheduler.add_noise(x0, noise, self.timesteps[i + 1])
            # write the clean chunk into the KV cache
            self.pipe.model(x=[x0], t=torch.zeros(1, device=self.device), cross_attn_first_call=False, **kwargs)
        self.latent += CHUNK
        self.new_text = False

        # causal VAE decode, latent by latent, keeping the decoder cache across chunks
        vae = self.pipe.vae
        z = x0[None] / vae.scale[1].view(1, 16, 1, 1, 1) + vae.scale[0].view(1, 16, 1, 1, 1)
        z = vae.model.conv2(z)
        video = []
        for i in range(CHUNK):
            vae.model._conv_idx = [0]
            video.append(vae.model.decoder(z[:, :, i:i + 1], feat_cache=vae.model._feat_map,
                                           feat_idx=vae.model._conv_idx))
        video = torch.cat(video, 2)[0].clamp(-1, 1)
        frames = ((video.permute(1, 2, 3, 0) * 0.5 + 0.5) * 255).to(torch.uint8).cpu().numpy()
        if start == 0:  # the first chunk also decodes the conditioning image
            return frames[1:]
        return frames
