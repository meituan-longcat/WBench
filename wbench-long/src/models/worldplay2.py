"""WorldPlay2-Fast (WorldPlay2/WorldPlay2, arXiv 2609.35560): the 4-step autoregressive model, a fixed-PDD
few-step distillation of Wan2.2 I2V-A14B with two 14B experts (high / low noise), each carrying its own
action encoder and memory compressor, in bf16 at 832x448, 16 fps.

Settings of run_few_step.sh and of the release's interactive runtime, reactor/worldplay2_model.py:
--inference_mode pdd (4 NFEs: two high-noise and two low-noise blocks of FixedPDD4Scheduler, shift 7,
CFG 1), --chunk_length 4 latents (16 frames), --sink_size 1, --temporal_size 1, --height 448
--width 832, attention backend flash, and the runtime's "num-equal" set: VAE in bf16, exact
conditioning reuse, windowed memory compressor (last 32 HR latents), per-chunk noise seeded with
seed * 1000003 + chunk, fp32 RoPE tables, TF32, rope_window, e0_slice and split prefill attention.

Key-conditioned, in the runtime's action format: one row per latent [pitch, yaw, forward, lateral,
perspective, space]. Pitch and yaw are continuous, in degrees per latent (the launcher default is yaw 3,
pitch 1; the runtime lets the user set 0.01-90), and get the commanded rate, 15 deg/s = 3.75 deg
per latent. Forward and lateral are the W/S and A/D keys in {-1, 0, 1}, held by duty cycle; perspective
is 1 (fps) and space 0. Latent 0 is the image with a stationary row (parse_action_string), so the
first chunk decodes 13 frames including the image: lead_frames = 4.

The DiT's temporal RoPE table has 1024 latent positions indexed by absolute latent, so a world ends
after 256 chunks (MAX_CHUNKS of the runtime): 4093 frames, 256 s.

Two GPUs: the high-noise expert and its KV cache on cuda:0 with the VAE and T5, the low-noise expert and
its KV cache on cuda:1. The KV cache of the compressed memory grows by 182 tokens per chunk, to 37.6 GiB
per expert at the length limit, so one expert with its cache fits an 80 GB GPU but not both.

Deviations from the released inference:
  * reactor's stream_world / _world_chunks and WorldPlay2Pipeline._run_pdd_chunk are reproduced here
    call for call instead of being called, because they keep both experts and both KV caches on one
    GPU (the runtime runs on 4 B200s); here inputs move to each expert's GPU;
  * the memory for chunk k is compressed and prefilled at the start of step k, low expert first,
    instead of at the end of step k-1, high expert first: the two experts read the same inputs, and the
    order does not change the result;
  * FlashAttention 2 instead of the FlashAttention 4 kernels the runtime installs for Blackwell;
  * the runtime samples one held action per chunk; this adapter gives one row per latent, as the
    offline CLI's action strings do;
  * the seed image is center-cropped to 832:448 instead of stretched;
  * the case prompt is put in the release's first-person template "The scene in the video is: ...".
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

from src.control.actions import PITCH_RATE, YAW_RATE
from .base import DutyCycle, WorldModel, key_levels, mean_action

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # the growing KV cache fragments memory

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "WorldPlay2")
WEIGHTS = os.path.join(PROJECT, "weights", "WorldPlay2")
FAST = os.path.join(WEIGHTS, "WorldPlay2-Fast")
HEIGHT, WIDTH = 448, 832
LATENTS = 4        # latents per chunk (--chunk_length)
MAX_CHUNKS = 208   # RoPE allows 256 (1024 positions / 4 latents), but the KV cache fills 2x80 GB at ~237 s
LATENT_S = 4 / 16  # seconds per latent


class Model(WorldModel):
    control = "keys"
    fps = 16
    chunk_frames = 16
    action_frames = 4  # one row per latent
    lead_frames = 4
    max_frames = 1 + 4 * (LATENTS * MAX_CHUNKS - 1)

    def __init__(self):
        sys.path.insert(0, ROOT)
        from configs import I2V_A14B_CONFIG
        from reactor.acceleration import install
        from reactor.inference import pipeline as wp2
        from reactor.inference.chunk_stream import _CausalY, _LatentWindow

        torch.set_grad_enabled(False)
        self.device = torch.device("cuda:0")
        self.causal_y, self.window, self.span, self.counts = _CausalY, _LatentWindow, wp2.COMPRESS_WINDOW, wp2._memory_counts
        # init_on_cpu: both experts are built on the host, then each moves to its GPU
        self.pipe = pipe = wp2.WorldPlay2Pipeline(
            config=I2V_A14B_CONFIG, checkpoint_dir=os.path.join(WEIGHTS, "Wan2.2-I2V-A14B"),
            low_noise_mem_ckpt=os.path.join(FAST, "low_noise_model", "diffusion_pytorch_model.safetensors"),
            high_noise_mem_ckpt=os.path.join(FAST, "high_noise_model", "diffusion_pytorch_model.safetensors"),
            device_id=0, init_on_cpu=True, inference_mode="pdd", attention_backend="flash", exact_optimizations=True)
        pipe.vae.set_dtype(torch.bfloat16)  # WorldPlay2Model._use_bf16_vae
        # the runtime's num-equal techniques that act inside the model; the windowed compressor and the
        # per-chunk noise are part of the loop below
        install(pipe, ("fp32_tables", "tf32", "rope_window", "e0_slice", "prefill_split"))
        pipe.text_encoder.model.cpu()  # visits the GPU in reset
        self.devices = {"high": self.device, "low": torch.device("cuda:1")}
        for name, dev in self.devices.items():
            self.module(name).to(dev)

    def module(self, name):
        return getattr(self.pipe, f"{name}_noise_model")

    def set_prompt(self, prompt):
        text = f"The scene in the video is: {prompt}"
        if self.kv is None:                  # at reset the GPUs are free: encode there
            self.pipe.text_encoder.model.to(self.device)
            context = self.pipe.encode_prompt(text)
            self.pipe.text_encoder.model.cpu()
        else:                                # mid-session the KV caches fill the GPUs: T5 stays on the CPU
            with torch.no_grad():
                context = self.pipe.text_encoder([text], torch.device("cpu"))
        self.context = {name: [context[0].to(dev)] for name, dev in self.devices.items()}

    def reset(self, image, prompt, hfov, seed):
        pipe, device = self.pipe, self.device
        img = ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.LANCZOS)
        # WorldPlay2Model.reset; the last world's KV caches go first, since T5 visits the GPU of the high expert
        self.kv = self.memory = self.latents = None
        pipe.clear_conditioning_cache()
        pipe.vae.model.clear_cache()
        self.set_prompt(prompt)

        # stream_world, up to its chunk loop
        pixel = F.interpolate(TF.to_tensor(img).sub_(0.5).div_(0.5)[None], size=(HEIGHT, WIDTH), mode="bicubic")[0]
        pixel_lr = pipe._build_lr_image_pixel(pixel.to(device), HEIGHT, WIDTH)
        first = lambda p, h, w: F.interpolate(p[None].cpu(), size=(h, w), mode="bilinear").transpose(0, 1).to(device)[None]
        hr_enc, lr_enc = pipe._y_encoder(HEIGHT // 8), pipe._y_encoder(HEIGHT // 32)
        self.hr_y = self.causal_y(hr_enc, first(pixel, HEIGHT, WIDTH), pipe._zero_tail(hr_enc, HEIGHT, WIDTH),
                                  pipe.param_dtype)
        self.lr_y = self.causal_y(lr_enc, first(pixel_lr, HEIGHT // 4, WIDTH // 4),
                                  pipe._zero_tail(lr_enc, HEIGHT // 4, WIDTH // 4), pipe.param_dtype)
        pipe.seq_len_chunk = LATENTS * (HEIGHT // 16) * (WIDTH // 16)
        self.kv = {"high": self.module("high").init_kv_cache(), "low": self.module("low").init_kv_cache()}
        buffers = [torch.empty(16, self.span + LATENTS, HEIGHT // 8, WIDTH // 8, device=device) for _ in range(2)]
        self.latents = self.window(buffers, LATENTS * MAX_CHUNKS)
        self.lr_cache = None
        self.memory = {"high": None, "low": None}
        self.hr_action = torch.zeros(0, 6, device=device)
        self.seed, self.index, self.duty = seed, 0, DutyCycle()
        return np.asarray(img)

    def rows(self, actions):
        """[pitch, yaw, forward, lateral, perspective, space] per latent."""
        rows = [[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]] if self.index == 0 else []  # latent 0: the image, stationary
        for k in range(0, len(actions), self.action_frames):
            a = mean_action(actions[k:k + self.action_frames])
            w, s, a_, d = self.duty(key_levels(a))[:4].astype(float)
            rows.append([PITCH_RATE * LATENT_S * a.pitch, YAW_RATE * LATENT_S * a.yaw, w - s, d - a_, 1.0, 0.0])
        return torch.tensor(rows, dtype=torch.float32, device=self.device)  # the runtime's action buffer is float32

    def compress(self):
        """_prepare_chunk_memory after the decode: the memory of every chunk before this one, low expert first."""
        pipe, end = self.pipe, LATENTS * self.index
        window = self.index > 1  # compress_window, after the first chunk
        hr_start = max(0, end - self.span) if window else 0
        lr_start = (end - LATENTS) // 2 if window else 0
        hr = self.latents[:, hr_start:end].contiguous()
        bf16 = pipe.param_dtype
        args = dict(
            forward_mode="compress_window" if window else "compress",
            hr_latents_input=torch.cat([hr, self.hr_y[:, hr_start:end]]).to(bf16)[None],
            lr_latents_input=torch.cat([self.lr_cache[:, lr_start:], self.lr_y[:, lr_start:end // 2]]).to(bf16)[None],
            lr_action=self.hr_action[::2][:end // 2],
            memory_t=torch.zeros(1, device=self.device, dtype=bf16),
            hr_temporal_latents_input=torch.cat([hr[:, -1:].to(bf16), self.hr_y[:, end - 1:end].to(bf16)])[None],
            hr_temporal_action=self.hr_action[end - 1:end])
        if window:
            args.update(hr_frames=end, sink_frames=1)
        else:
            args["sink_action"] = self.hr_action[:1]
        for name in ("low", "high"):
            dev, model = self.devices[name], self.module(name)
            with torch.cuda.device(dev):
                memory = model(**{k: v.to(dev) if torch.is_tensor(v) else v for k, v in args.items()})
                self.kv[name] = pipe._prefill_kv_cache(model, memory, self.kv[name], None, context=self.context[name],
                                                       context_null=None, use_cfg=False)[0]
            self.memory[name] = self.counts(memory)  # slim_memory

    def denoise(self, latent, y, action, start, gen):
        """WorldPlay2Pipeline._run_pdd_chunk with each block on its expert's GPU."""
        scheduler = self.pipe.pdd_scheduler
        for block in scheduler.ordered_blocks:
            dev, model = self.devices[block.expert], self.module(block.expert)
            with torch.cuda.device(dev):
                timestep, conditioning = model.prepare_time_conditioning(
                    scheduler.timesteps[block.start:block.start + 1], self.pipe.seq_len_chunk)
                displacement, velocity = model(
                    [latent.to(dev)], t=timestep, context=self.context[block.expert], seq_len=self.pipe.seq_len_chunk,
                    y=[y.to(dev)], hr_action=action.to(dev), forward_mode="pdd_denoise",
                    pdd_block_index=block.local_index, kv_cache=self.kv[block.expert], ar_chunk_start=start,
                    memory_dict=self.memory[block.expert], time_conditioning=conditioning)[0]
            displacement, velocity = displacement.to(self.device), velocity.to(self.device)
            endpoint = latent.float() + displacement.float()
            x0 = (endpoint - scheduler.sigmas[block.end - 1].to(self.device, torch.float32) * velocity.float()).to(latent.dtype)
            if block.end == scheduler.num_intervals:
                latent = x0
            else:
                sigma = scheduler.sigmas[block.end].to(self.device, torch.float32)
                noise = torch.randn(x0.shape, generator=gen, device=self.device, dtype=x0.dtype)
                latent = ((1.0 - sigma) * x0.float() + sigma * noise.float()).to(x0.dtype)
        return latent

    def step(self, actions, poses):
        pipe, device = self.pipe, self.device
        with torch.amp.autocast("cuda", dtype=pipe.param_dtype):
            if self.index:
                self.compress()
            # _world_chunks, one iteration
            s, e = LATENTS * self.index, LATENTS * (self.index + 1)
            self.hr_action = torch.cat([self.hr_action, self.rows(actions)])
            gen = torch.Generator(device=device).manual_seed((self.seed * 1_000_003 + self.index) % (1 << 63))
            latent = torch.randn(16, LATENTS, HEIGHT // 8, WIDTH // 8, generator=gen, device=device)
            latent = self.denoise(latent, self.hr_y[:, s:e], self.hr_action[s:e], s, gen)
            self.latents.write(s, latent.float())
            lr, rgb = pipe._decode_chunk_and_lr_encode(self.latents[:, s:e].contiguous(), is_first_vae_chunk=s == 0)
        self.lr_cache = lr if self.lr_cache is None else torch.cat([self.lr_cache, lr], dim=1)
        frames = rgb.float().clamp(-1, 1).add(1).mul(127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        self.index += 1
        return frames[1:] if s == 0 else frames
