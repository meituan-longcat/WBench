"""DreamX-World-5B (GD-ML/DreamX-World-5B, AMAP-ML/DreamX-World), the autoregressive Wan2.2-TI2V-5B
camera model, in bf16 at 1280x704, 16 fps, with the released inference_ar_forcing.sh settings:
configs/dreamx-ar (causal_camera_forcing_5b.yaml over default_config.yaml), blocks of 3 latents
(12 frames) denoised in 4 warped steps [1000, 750, 500, 250], a context-noise (0.1) re-run that writes
the KV cache, a rolling window of 12 latents with 3 sink latents, --chunk_relative poses and Lab colour
correction at strength 1.0. The first block holds the image latent and 2 generated latents (8 new
frames), so lead_frames = 4. Text and VAE come from Wan2.2-TI2V-5B, in the
weights' Wan2.2-TI2V-5B directory.

Pose-conditioned: the release's w/s/a/d/i/k/j/l keys are only a front end
(generate_trajectory_from_json) that builds camera poses, which enter all 30 layers through PRoPE.
So the commanded poses go in directly, as the release does with its own: latent k takes the pose of
its first frame (the release's 1 + 4(k-1) subsampling), poses are made relative to the last latent of
the previous block (chunk_relative), and the fixed normalised intrinsics of the release are used (the
case hfov is ignored, as the release ignores the image). Rotations are exact; translations are scaled
by STEP_SCALE: a release key moves 0.075 per frame (speed 1.5), 1.2 per second, which is taken as
walking pace (1 canonical unit/s). The release's camera axes are OpenCV (w = +z, look right = +x,
look up = -y), as here.

Self-attention uses Block-Relativistic RoPE (frame indices relative to the window), so there is no
length limit; the README's "up to 1 min" is the length of the released script (252 latents).

inference_ar_forcing.py generates a whole clip with the camera stream known up front, but each block
only reads poses up to its own last latent, so this adapter runs the block loop of
CausalCameraInferencePipeline.inference one block per step. Deviations:
  * noise is drawn per block after seeding with the case seed, not as one clip-sized tensor;
  * the VAE decodes block by block through the repository's cached_decode (the whole-clip causal
    decode split at block boundaries);
  * the colour correction (utils/postprocess.py) is applied block by block; it is already causal:
    every frame of a block is matched to the Lab statistics of the last corrected frame before the
    block (the decoded first frame for block 0), so this equals the whole-clip pass;
  * the image is centre-cropped to 1280x704 (bilinear) instead of resized to it;
  * relative poses are formed in float64 from the commanded poses (the release forms them in float32
    from its own trajectory), so the bf16 view matrices can differ in the last bit.
With identical view matrices the first block matches pipeline.inference + postprocess_video_frames
bit for bit. On the L0 calibration sessions the model turns at about a quarter of the commanded 15 deg/s
(yaw 4, pitch 2.3 deg/s); rotations are passed exactly and are not rescaled.
"""
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .base import WorldModel

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "DreamX-World")
WEIGHTS = os.path.join(PROJECT, "weights", "DreamX-World-5B")
WAN = os.path.join(WEIGHTS, "Wan2.2-TI2V-5B")
HEIGHT, WIDTH = 704, 1280
BLOCK = 3            # latents per block (num_frame_per_block)
TOKENS = 880         # tokens per latent (22 x 40 patches)
STEP_SCALE = 1.2     # model translation per canonical unit: a key moves 0.075 per frame at 16 fps
FX, FY = 969.6969696969696 / (960.0 * 2), 969.6969696969696 / (540.0 * 2)  # normalised intrinsics of the release


def lab_stats(frame):
    lab = cv2.cvtColor((frame / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    return lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))


def color_correct(frames, mean, std):
    """postprocess_video_frames at strength 1: match each frame's Lab mean/std to (mean, std)."""
    out = []
    for frame in frames:
        lab = cv2.cvtColor((frame / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB)
        lab = (lab - lab.mean(axis=(0, 1))) * (std / lab.std(axis=(0, 1))) + mean
        out.append(np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0.0, 1.0) * 255.0)
    return np.stack(out)


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = 4 * BLOCK
    action_frames = 4  # one pose per latent
    lead_frames = 4    # the first block returns 8 new frames

    def __init__(self):
        sys.path.insert(0, ROOT)
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from pipeline.pipeline_causal_camera import CausalCameraInferencePipeline

        torch.set_grad_enabled(False)
        self.device = torch.device("cuda")
        config = OmegaConf.merge(OmegaConf.load(os.path.join(ROOT, "configs", "dreamx-ar", "default_config.yaml")),
                                 OmegaConf.load(os.path.join(ROOT, "configs", "dreamx-ar", "causal_camera_forcing_5b.yaml")))
        self.pipe = CausalCameraInferencePipeline(
            config, device=self.device, num_output_frames=252,
            model_config_path=os.path.join(ROOT, "configs", "dreamx-ar", "config.json"),
            text_encoder_path=os.path.join(WAN, "models_t5_umt5-xxl-enc-bf16.pth"),
            tokenizer_path=os.path.join(WAN, "google", "umt5-xxl"),
            vae_path=os.path.join(WAN, "Wan2.2_VAE.pth"))
        state = load_file(os.path.join(WEIGHTS, "model.safetensors"))
        self.pipe.generator.load_state_dict({"model." + k: v for k, v in state.items()})
        self.pipe = self.pipe.to(device=self.device, dtype=torch.bfloat16)
        K = torch.tensor([[FX, 0, 0.5], [0, FY, 0.5], [0, 0, 1]], dtype=torch.bfloat16, device=self.device)
        self.K = K.expand(1, BLOCK * TOKENS, 3, 3)

    def set_prompt(self, prompt):
        # the cross-attention cache holds the keys and values of the old text
        self.cond = self.pipe.text_encoder(text_prompts=[prompt])
        self.pipe._initialize_crossattn_cache(1, torch.bfloat16, self.device)

    def reset(self, image, prompt, hfov, seed):
        torch.manual_seed(seed)
        frame = np.array(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.BILINEAR))
        pixels = (torch.from_numpy(frame).permute(2, 0, 1).float() / 255 - 0.5) / 0.5  # ToTensor + Normalize, in fp32
        pixels = pixels[None, :, None].to(self.device, torch.bfloat16)
        self.image_latent = self.pipe.vae.encode_to_latent(pixels).to(self.device, torch.bfloat16)  # (1, 1, 48, 44, 80)
        self.pipe._initialize_kv_cache(1, torch.bfloat16, self.device)
        self.set_prompt(prompt)
        self.pipe.vae.model.clear_cache()
        self.ref = np.eye(4)  # pose of the last latent of the previous block
        self.start = 0        # first latent of the next block
        self.lab = None       # Lab statistics the next block is matched to
        return frame

    def camera(self, poses):
        c2w = poses[::4].astype(np.float64)  # first frame of each latent
        c2w[:, :3, 3] *= STEP_SCALE
        if self.start == 0:  # latent 0 is the image, at the origin
            c2w = np.concatenate([np.eye(4)[None], c2w])
        rel = np.linalg.inv(self.ref) @ c2w
        self.ref = c2w[-1]
        viewmats = torch.linalg.inv(torch.from_numpy(rel).float()).to(self.device, torch.bfloat16)
        return {"viewmats": viewmats[:, None].expand(-1, TOKENS, -1, -1).reshape(1, -1, 4, 4), "K": self.K}

    def step(self, actions, poses):
        p = self.pipe
        first = self.start == 0
        y_camera = self.camera(poses)
        noise = torch.randn((1, BLOCK, 48, HEIGHT // 16, WIDTH // 16), device=self.device, dtype=torch.bfloat16)
        mask = torch.ones((1, BLOCK, 1, 1, 1), device=self.device, dtype=torch.bfloat16)  # first_frame_mask
        if first:
            noise[:, 0] = self.image_latent[:, 0]
            mask[:, 0] = 0
        kwargs = dict(conditional_dict=self.cond, y=None, y_camera=y_camera, kv_cache=p.kv_cache1,
                      crossattn_cache=p.crossattn_cache, current_start=self.start * TOKENS)
        # CausalCameraInferencePipeline.inference, spatial denoising loop for one block
        latents = noise
        steps = p.denoising_step_list
        for i, t in enumerate(steps):
            timestep = (mask[0, :, 0].expand(BLOCK, HEIGHT // 32, WIDTH // 32) * t).flatten()[None]
            _, denoised = p.generator(noisy_image_or_video=latents, timestep=timestep, **kwargs)
            if i < len(steps) - 1:
                next_t = steps[i + 1] * torch.ones((1, BLOCK), device=self.device, dtype=torch.long)
                if first:
                    next_t[:, 0] = 0
                latents = p.scheduler.add_noise(denoised.flatten(0, 1), torch.randn_like(denoised.flatten(0, 1)),
                                                next_t.flatten()).unflatten(0, denoised.shape[:2])
                latents = latents * mask + noise * (1 - mask)
            else:
                denoised = denoised * mask + noise * (1 - mask)
        p.generator(noisy_image_or_video=denoised, timestep=torch.ones_like(timestep) * p.args.context_noise, **kwargs)
        self.start += BLOCK

        video = p.vae.decode_to_pixel(denoised, use_cache=True)
        video = ((video * 0.5 + 0.5).clamp(0, 1) * 255.0)[0].permute(0, 2, 3, 1).cpu().numpy()
        if first:  # the colour reference is the decoded first frame
            self.lab = lab_stats(video[0])
        video = color_correct(video, *self.lab)
        self.lab = lab_stats(video[-1])
        frames = video.astype(np.uint8)  # truncated, as write_video does
        return frames[1:] if first else frames  # the first block also decodes the image latent
