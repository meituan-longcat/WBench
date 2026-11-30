"""Echo-WM Flash Preview (Echo-Team/Echo-WM, JoyAI-Echo/echo_wm): the 4-step autoregressive LTX-2
audio-video world model with pure-UCPE camera attention, in bf16 at 1280x704, 24 fps, with the settings
of configs/inference_wm_causal.yaml: timesteps [1000, 750, 500, 250] (CFG distilled away), blocks of 3
latents (24 frames), a bounded sink-plus-FIFO cache of 19 latents with 7 sink latents (the image latent
and the first two blocks) and RoPE / camera anchors rebased to the window, so there is no length limit.
Latent 0 is the image alone and every block adds 24 new frames, so lead_frames = 0. Audio is generated
jointly, as the model requires, and discarded.

Pose-conditioned: the release's w/s/a/d/i/k/j/l DSL (helpers/action_camera.py) is only a front end that
builds OpenCV camera-to-world poses (x right, y down, z forward), as here. Latent k takes the pose of
frame 8k (the release's c2ws[::8]), relative to the first camera, with translations divided by the
internal calibration of 30. Rotations are exact; translations are scaled by STEP_SCALE: a release key
moves translation_speed 0.05 per frame, 1.2 per second at 24 fps, which is taken as walking pace (1
canonical unit/s). Intrinsics are the release's default_k_pix with the case hfov after the centre crop
(the release uses 70 deg or a MoGe estimate). The case prompt is passed verbatim, as the release does
with its WBench captions.

CausalTI2VidPipeline/causal_rollout know the whole camera path up front, but each block only reads
poses up to its own last latent, so this adapter runs the rollout one block per step. Deviations:
  * noise is drawn per block from one generator seeded with the case seed, not as clip-sized tensors;
  * the camera path, token positions and cross-modal RoPE slices are extended block by block
    instead of being built for the whole clip (same values);
  * the VAE decoder is not causal and the release decodes the whole clip with 64-frame temporal tiles;
    here every block is decoded as the last 3 latents of an 8-latent (64-frame) window ending at the
    block, with the release's tiling (TilingConfig.default), so it sees no future latents;
  * frame 0 is the conditioning image as the model sees it (CRF-compressed, centre-cropped).
"""
import math
import os
import sys

import numpy as np
import torch
import yaml

from .base import WorldModel

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "JoyAI-Echo", "echo_wm")
WEIGHTS = os.path.join(PROJECT, "weights", "Echo-WM", "echo-wm-flash.safetensors")
GEMMA = os.path.join(PROJECT, "weights", "gemma-3-12b-it-qat-q4_0-unquantized")
HEIGHT, WIDTH = 704, 1280
PPF = (HEIGHT // 32) * (WIDTH // 32)  # tokens per latent
BLOCK = 3            # latents per block
AUDIO_BLOCK = 25     # audio latents per block (AUDIO_FRAMES_PER_VIDEO_BLOCK)
DECODE_WINDOW = 8    # latents per decode window: the release's 64-frame temporal tile


class Model(WorldModel):
    control = "pose"
    fps = 24
    chunk_frames = 8 * BLOCK
    action_frames = 8  # one pose per latent

    def __init__(self):
        for package in ("ltx-core/src", "ltx-causal/src", "ltx-pipelines/src", ""):
            sys.path.insert(0, os.path.join(ROOT, package))
        from helpers.action_camera import default_k_pix
        from helpers.action_condition import _INTERNAL_TRANSLATION_CALIBRATION, action_config
        from ltx_causal import CausalCacheConfig, CausalModelWrapper, resolve_causal_sigmas
        from ltx_causal.cache import configure_bounded_caches
        from ltx_causal.rollout import _advance_sample, _denoise_audio_prefix, _modality, _random_like
        from ltx_core.model.video_vae.tiling import TilingConfig
        from ltx_core.tools import DEFAULT_SCALE_FACTORS
        from ltx_core.components.patchifiers import get_pixel_coords
        from ltx_core.types import AudioLatentShape, VideoLatentShape
        from ltx_pipelines.utils import ModelLedger, encode_prompts
        from ltx_pipelines.utils.media_io import decode_image, normalize_latent, preprocess, resize_and_center_crop
        from ltx_pipelines.utils.types import PipelineComponents

        torch.set_grad_enabled(False)
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "inference_wm_causal.yaml")))
        self.default_k_pix, self.configure, self.encode_prompts = default_k_pix, configure_bounded_caches, encode_prompts
        self.advance, self.audio_prefix, self.modality, self.randn = _advance_sample, _denoise_audio_prefix, _modality, _random_like
        self.pixel_coords, self.scale_factors = get_pixel_coords, DEFAULT_SCALE_FACTORS
        self.video_shape, self.audio_shape = VideoLatentShape, AudioLatentShape
        self.image_ops = decode_image, preprocess, resize_and_center_crop, normalize_latent
        self.tiling = TilingConfig.default()  # a decode window fits in one of its temporal tiles
        self.step_scale = cfg["action"]["translation_speed"] * self.fps / _INTERNAL_TRANSLATION_CALIBRATION
        self.sigmas = resolve_causal_sigmas(cfg["causal"]["timesteps"])

        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.cache = CausalCacheConfig(video_local_attn_size=cfg["causal"]["video_local_attn_size"],
                                       video_sink_size=cfg["causal"]["video_sink_size"],
                                       video_chunk_size=cfg["causal"]["video_chunk_size"])
        self.ledger = ModelLedger(dtype=self.dtype, device=self.device, checkpoint_path=WEIGHTS, gemma_root_path=GEMMA)
        self.cpu_ledger = ModelLedger(dtype=self.dtype, device=torch.device("cpu"), checkpoint_path=WEIGHTS,
                                      gemma_root_path=GEMMA)
        self.components = PipelineComponents(dtype=self.dtype, device=self.device)
        x0_model = self.ledger.transformer(action_config=action_config(WIDTH, HEIGHT))
        self.wrapper = CausalModelWrapper(x0_model.velocity_model, patches_per_frame=PPF, cache=self.cache)
        self.decoder = self.ledger.video_decoder()

    def video_positions(self, start, end):
        """VideoLatentTools.create_initial_state positions of latents [start, end)."""
        coords = self.components.video_patchifier.get_patch_grid_bounds(
            self.video_shape(1, 128, end - start, HEIGHT // 32, WIDTH // 32), device=self.device)
        coords[:, 0] += start
        positions = self.pixel_coords(coords, self.scale_factors, causal_fix=True).float()
        positions[:, 0] = positions[:, 0] / self.fps
        return positions.to(self.dtype)

    def audio_positions(self, start, end):
        return self.components.audio_patchifier.get_patch_grid_bounds(
            self.audio_shape(1, 8, end, 16), device=self.device)[:, :, start:end]

    def forward(self, video, video_block, video_sigma, audio=None, audio_block=(0, 0), audio_sigma=None):
        """rollout._BlockForward.__call__ on the streamed camera path and positions."""
        (vs, ve), (as_, ae) = video_block, audio_block
        video = self.modality(video, self.video_positions(vs, ve), self.text.video_encoding, video_sigma,
                              context_mask=self.text.attention_mask)
        if audio is not None:
            audio = self.modality(audio, self.audio_positions(as_, ae), self.text.audio_encoding,
                                  video_sigma if audio_sigma is None else audio_sigma, context_mask=self.text.attention_mask)
        action = {"ucpe_viewmats": self.viewmats[:, vs:ve], "ucpe_Ks": self.Ks[:, vs:ve]}
        return self.wrapper(video, audio, action, self.caches, vs, as_)

    def set_prompt(self, prompt):
        # mid-session the transformer and its caches leave no room for Gemma 3 12B: it encodes on the CPU
        text, = self.encode_prompts([prompt], self.cpu_ledger if self.caches else self.ledger)
        self.text = type(text)(*(t.to(self.device) for t in text))
        torch.cuda.empty_cache()
        for layer in self.caches:  # the next forward refills the text K/V of every layer from self.text
            layer["video_text"]["is_init"] = layer["audio_text"]["is_init"] = False

    def reset(self, image, prompt, hfov, seed):
        decode_image, preprocess, resize_and_center_crop, normalize_latent = self.image_ops
        # load_image_conditioning, keeping the cropped pixels for frame 0
        pixels = torch.tensor(preprocess(decode_image(image)), dtype=torch.float32, device=self.device)
        h, w = pixels.shape[:2]
        kept = min(1.0, h * WIDTH / HEIGHT / w)  # share of the width the crop keeps
        x_fov = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * kept))
        pixels = resize_and_center_crop(pixels, HEIGHT, WIDTH)
        frame = pixels[0, :, 0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        encoder = self.ledger.video_encoder()
        latent = encoder(normalize_latent(pixels, self.device, self.dtype))
        del encoder
        self.image = self.components.video_patchifier.patchify(latent)
        self.latents = latent
        self.caches = []  # free the last session's caches before Gemma visits the GPU
        self.set_prompt(prompt)

        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.viewmats = torch.eye(4, device=self.device)[None, None]
        self.Ks = self.default_k_pix(WIDTH, HEIGHT, x_fov).to(self.device)[None, None]
        # bounded caches: RoPE templates of one window, image-sink slices, then the audio prefix
        window, audio_window = self.cache.video_local_attn_size, self.cache.audio_local_attn_size
        self.caches = self.wrapper.init_caches(batch_size=1, video_frames=window, audio_frames=audio_window,
                                               text_seq_len=self.text.video_encoding.shape[1], device=self.device,
                                               dtype=self.dtype)
        self.configure(self.wrapper, self.caches, self.video_positions(0, window), self.audio_positions(0, audio_window),
                       {"ucpe_viewmats": self.viewmats, "ucpe_Ks": self.Ks}, self.dtype)
        self.a2v = self.caches[0]["a2v"]["local_cross_q_slices"]  # shared by all layers
        self.v2a = self.caches[0]["v2a"]["local_cross_q_slices"]
        self.set_camera()
        # rollout._generate_audio_prefix
        audio_block = (0, 2)
        self.forward(self.image, (0, 1), 0.0)
        audio = self.audio_prefix(self.forward, self.image, self.randn(self.image.new_empty(1, 2, 128), self.gen),
                                  (0, 1), audio_block, self.sigmas, self.gen)
        self.forward(self.image, (0, 1), 0.0, audio, audio_block, 0.0)
        self.start, self.audio_start = 1, 2
        return frame

    def set_camera(self):
        for layer in self.caches:
            layer["video_ucpe"].update(full_ucpe_viewmats=self.viewmats, full_ucpe_Ks=self.Ks)

    def step(self, actions, poses):
        vs, as_ = self.start, self.audio_start
        ve, ae = vs + BLOCK, as_ + AUDIO_BLOCK
        c2w = torch.from_numpy(poses[7::8]).float().to(self.device)  # frame 8k of latent k
        c2w[:, :3, 3] *= self.step_scale
        self.viewmats = torch.cat([self.viewmats, c2w[None]], dim=1)
        self.Ks = torch.cat([self.Ks, self.Ks[:, -1:].expand(-1, BLOCK, -1, -1)], dim=1)
        self.set_camera()
        # cache.configure_bounded_caches slices for this block
        video_end = min(ve, self.cache.video_local_attn_size) * PPF
        self.a2v[(as_, ae)] = (video_end - BLOCK * PPF, video_end)
        audio_end = min(ae, self.cache.audio_local_attn_size)
        self.v2a[(vs * PPF, ve * PPF)] = (audio_end - AUDIO_BLOCK, audio_end)

        # rollout._denoise_av_block, then the clean cache refresh
        video = self.randn(self.image.new_empty(1, BLOCK * PPF, 128), self.gen)
        audio = self.randn(self.image.new_empty(1, AUDIO_BLOCK, 128), self.gen)
        for i, sigma in enumerate(self.sigmas):
            video, audio = self.forward(video, (vs, ve), sigma, audio, (as_, ae), sigma)
            if i < len(self.sigmas) - 1:
                video = self.advance(video, self.sigmas[i + 1], self.gen)
                audio = self.advance(audio, self.sigmas[i + 1], self.gen)
        self.forward(video, (vs, ve), 0.0, audio, (as_, ae), 0.0)
        self.start, self.audio_start = ve, ae

        latent = self.components.video_patchifier.unpatchify(video, self.video_shape(1, 128, BLOCK, HEIGHT // 32, WIDTH // 32))
        self.latents = torch.cat([self.latents, latent], dim=2)[:, :, -DECODE_WINDOW:]
        pixels = torch.cat(list(self.decoder.tiled_decode(self.latents, self.tiling)), dim=2)[:, :, -8 * BLOCK:]
        pixels = ((pixels + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0
        return pixels.to(torch.uint8)[0].permute(1, 2, 3, 0).cpu().numpy()  # decode_video's convert_to_uint8
