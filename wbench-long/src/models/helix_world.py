"""HelixWorld Preview v1 (NoizAI/HelixWorld-preview, arXiv 2609.38123): the ~22B LTX-2.3 joint audio-video
world model with PRoPE camera attention and discrete action embeddings, in bf16 at 768x512, 24 fps, with the
settings of the release's runtime (scripts/infer_model.py, generation_core.generate_sequence): 4 steps on the
nodes 1.0/0.9/0.7/0.4, blocks of 4 latents (32 frames), and before every block a fresh KV cache rebuilt from
1 sink block and the 2 latest blocks placed on a local timeline (history_limit 3, fixed_prefix 1), the
sdpa_flash attention backend, per-step noise from seed + 1000003, and the release's decode tiling. Audio is
generated jointly, as the model requires, and discarded. Latent 0 is the image and the first block holds it
with 3 new latents (24 frames), so lead_frames = 8. Positions are rebased to the local timeline of every
block, so there is no length limit.

Key-conditioned: the release takes keys only (W/A/S/D, left/right/up/down, combined with "+", one set per
latent; scripts/controls.py) and turns them into an action id (9 x 9 translation / rotation directions) and
a first-person camera path of 0.08 forward or sideways and 3 deg of yaw or pitch per latent, whose
translation it rescales per clip so that the 75th percentile of the latent steps is 0.03 (with the camera
kept within a radius of 1.5). Here the keys of each latent are key_levels of the mean action over its 8
frames, held by duty cycle, and the ids and path come from the release's action_id and camera_poses. A held
key moves at the release's own speed: 3 deg per latent (9 deg/s) and 0.03 per latent, the rescaled step of
every clip in which walking keys are held on at least a quarter of the latents. Intrinsics are the
release's default, so hfov is unused.

The caption has to follow the release's three-part contract (video, audio and joint audio-visual
description); the case prompt is rewritten into it by the release's local-Gemma rewriter, as infer_model.py
does with any caption not already in that form (caption_rewrite_mode auto, cached per prompt).

generate_sequence knows the whole clip up front, but each block only reads keys up to its own last latent,
so this adapter runs its block loop one block per step. Deviations:
  * the translation scale is fixed at the step above instead of being computed from the whole clip;
  * cameras are relative to frame 0, as in the release, while the first camera of the block is within the
    release's radius of 1.5 of it; farther away they are taken relative to that camera's position, a change
    of world origin that PRoPE does not see, which keeps the bf16 camera tokens as precise as in the release;
  * the initial noise is drawn per block (video, then audio) from one generator seeded with the case seed,
    not as clip-sized tensors; the per-step noise is the release's;
  * the VAE decoder is not causal and the release decodes the whole clip with 48-frame temporal tiles; here
    every block is decoded as the last latents of a 6-latent (48-frame) window ending at the block, with the
    release's tiling, so it sees no future latents;
  * frame 0 is the conditioning image as the model sees it (resized and centre-cropped).
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .base import DutyCycle, WorldModel, key_levels, mean_action

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"  # as infer.py

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "HelixWorld")
WEIGHTS = os.path.join(PROJECT, "weights", "HelixWorld-preview", "weights", "model.safetensors")
GEMMA = os.path.join(PROJECT, "weights", "gemma-3-12b-it-qat-q4_0-unquantized")
HEIGHT, WIDTH = 512, 768
PPF = (HEIGHT // 32) * (WIDTH // 32)  # tokens per latent
BLOCK = 4           # latents per block
DECODE_WINDOW = 6   # latents per decode window: the release's 48-frame temporal tile
AUDIO_HZ = 25       # audio latents per second (16 kHz, hop 160, 4x downsampling)
KEYS = ("W", "S", "A", "D", "up", "down", "left", "right")  # release names, in the order of key_levels


class Model(WorldModel):
    control = "keys"
    fps = 24
    chunk_frames = 8 * BLOCK
    action_frames = 8  # one key set per latent
    lead_frames = 8    # the first block returns 24 new frames

    def __init__(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import controls  # installs the release's source paths
        from caption_pipeline import DEFAULT_PROMPT_PATH, LocalGemmaCaptionRewriter
        from context_cache import KVCachePolicy, install_context_attention, use_kv_cache
        from context_runtime import AVModalityBlock, prepare_context
        from generation_core import _at_sigma, _masked_clean
        from infer_model import RUNTIME_POLICY
        from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier, get_pixel_coords
        from ltx_core.model.transformer.modality import Modality
        from ltx_core.model.transformer.video_control import VideoControlCondition
        from ltx_core.types import AudioLatentShape, VideoLatentShape
        from ltx_runtime.inference_runner import DECODE_TILING, VIDEO_SCALE_FACTORS, InferenceRunner
        from ltx_runtime.model_loader import (load_embeddings_processor, load_text_encoder, load_video_decoder,
                                              load_video_encoder)
        from ltx_runtime.video_controls import compute_spatial_transform_metadata, transform_camera_intrinsics
        from release_model import load_release_model
        from sample_runtime import derive_sampling_seed, predict_clean_state, sample_next_state
        from schedule_runtime import RELEASE_NODES

        torch.set_grad_enabled(False)
        self.controls, self.runner = controls, InferenceRunner
        self.modality, self.control_condition, self.av_block = Modality, VideoControlCondition, AVModalityBlock
        self.prepare_context, self.use_kv_cache, self.at_sigma, self.masked_clean = (
            prepare_context, use_kv_cache, _at_sigma, _masked_clean)
        self.predict_clean, self.sample_next, self.sampling_seed = predict_clean_state, sample_next_state, derive_sampling_seed
        self.pixel_coords, self.scale_factors = get_pixel_coords, VIDEO_SCALE_FACTORS
        self.video_shape, self.audio_shape, self.tiling = VideoLatentShape, AudioLatentShape, DECODE_TILING
        self.spatial_transform, self.transform_intrinsics = compute_spatial_transform_metadata, transform_camera_intrinsics
        # a held key's translation, rescaled as in a clip where walking is common
        self.scale = controls.NORMALIZATION.target_step / controls.FORWARD_SPEED

        self.device = torch.device("cuda")
        self.policy = KVCachePolicy(max_history_blocks=RUNTIME_POLICY.history_limit,
                                    sink_blocks=RUNTIME_POLICY.fixed_prefix, cache_text_context=True)
        self.sigmas = torch.tensor(RELEASE_NODES, device=self.device, dtype=torch.float32)
        self.video_patchifier, self.audio_patchifier = VideoLatentPatchifier(patch_size=1), AudioPatchifier(patch_size=1)
        self.text_encoder = load_text_encoder(GEMMA, device="cpu", dtype=torch.bfloat16)  # visits the GPU in reset
        self.rewriter = LocalGemmaCaptionRewriter(model_path=Path(GEMMA), prompt=DEFAULT_PROMPT_PATH.read_text().strip(),
                                                  device="cuda", max_new_tokens=640)
        self.rewriter._torch, self.rewriter._encoder = torch, self.text_encoder  # the loaded encoder, not a second copy
        self.captions = {}
        self.processor = load_embeddings_processor(WEIGHTS, device=self.device, dtype=torch.bfloat16)
        self.encoder = load_video_encoder(WEIGHTS, device="cpu", dtype=torch.bfloat16)
        self.decoder = load_video_decoder(WEIGHTS, device=self.device, dtype=torch.bfloat16).requires_grad_(False)
        self.transformer = load_release_model(model_path=Path(WEIGHTS), device=self.device, attention_backend="sdpa_flash")
        install_context_attention(self.transformer)

    def video_positions(self, start, end):
        """VideoLatentTools.create_initial_state positions of latents [start, end)."""
        coords = self.video_patchifier.get_patch_grid_bounds(
            self.video_shape(1, 128, end - start, HEIGHT // 32, WIDTH // 32), device=self.device)
        coords[:, 0] += start
        positions = self.pixel_coords(coords, self.scale_factors, causal_fix=True).float()
        positions[:, 0] = positions[:, 0] / self.fps
        return positions

    def audio_positions(self, start, end):
        return self.audio_patchifier.get_patch_grid_bounds(self.audio_shape(1, 8, end, 16), device=self.device)[:, :, start:end]

    def audio_end(self, time):
        """Number of audio latents whose midpoint is at or before `time` (plan_av_blocks' bucketize)."""
        mids = self.audio_positions(0, int(time * AUDIO_HZ) + 3)[0, 0].mean(dim=-1)
        return int((mids <= time).sum())

    def camera(self, c2w, ids, origin):
        """VideoControlCondition of latents with release camera-to-world poses c2w, taken relative to `origin`."""
        c2w = c2w.copy()
        c2w[:, :3, 3] -= origin
        w2c = torch.linalg.inv(torch.from_numpy(c2w).float())  # controls._write_control
        w2c[:, :3, 3] *= self.scale  # normalize_relative_w2c_translation
        tokens = lambda x: x.repeat_interleave(PPF, dim=0)[None].to(self.device)
        valid = torch.ones(1, len(ids) * PPF, dtype=torch.bool, device=self.device)
        return self.control_condition(
            camera_intrinsics=tokens(self.intrinsics.expand(len(ids), 3, 3)).to(torch.bfloat16),
            camera_w2c=tokens(w2c).to(torch.bfloat16), camera_valid_mask=valid, camera_key_mask=valid,
            action_ids=tokens(torch.tensor(ids)), action_valid_mask=valid)

    def set_prompt(self, prompt):
        # InferenceRunner._cache_prompt_embeddings, on the rewritten caption
        self.text_encoder.to(self.device)
        if prompt not in self.captions:
            self.captions[prompt] = self.rewriter.rewrite(prompt)[0]
        hidden, mask = self.text_encoder.encode([self.captions[prompt]])[0]
        self.text_encoder.to("cpu")
        encoded = self.processor.process_hidden_states(hidden, mask)
        self.video_context, self.audio_context = encoded.video_encoding, encoded.audio_encoding
        torch.cuda.empty_cache()

    def reset(self, image, prompt, hfov, seed):
        self.set_prompt(prompt)
        # InferenceRunner._encode_first_frame, keeping the cropped pixels for frame 0
        pixels = self.runner._load_first_frame(Path(image))
        latent = self.runner._encode_image(pixels, HEIGHT, WIDTH, self.encoder, self.device).to(self.device)
        self.image = self.video_patchifier.patchify(latent)
        frame = self.runner._resize_and_center_crop(pixels[None], HEIGHT, WIDTH)[0] * 255
        # controls._write_control: the release's default intrinsics through this image's resize and crop
        width, height = Image.open(image).size
        transform = self.spatial_transform(source_height=height, source_width=width, target_height=HEIGHT,
                                           target_width=WIDTH)
        self.intrinsics = self.transform_intrinsics(torch.tensor(self.controls.DEFAULT_INTRINSIC), calibration_size=(1080, 1920),
                                                    spatial_transform=transform).normalized_intrinsics

        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.state_gen = torch.Generator(device=self.device).manual_seed(self.sampling_seed(seed))
        self.duty = DutyCycle()
        self.pose = np.eye(4)
        self.history = []  # (video, audio, c2w, action ids) of the sink block and the 2 latest, as generated
        self.block, self.audio_start = 0, 0
        self.latents = torch.empty(1, 128, 0, HEIGHT // 32, WIDTH // 32, device=self.device, dtype=torch.bfloat16)
        return frame.permute(1, 2, 0).to(torch.uint8).numpy()

    def step(self, actions, poses):
        keys = []
        for k in range(0, len(actions), 8):
            held = self.duty(key_levels(mean_action(actions[k:k + 8])))
            keys.append("+".join(key for key, on in zip(KEYS, held) if on) or "stop")
        c2w = self.pose @ np.stack(self.controls.camera_poses(keys, perspective="first_person")[1:])
        ids = [self.controls.action_id(key) for key in keys]
        self.pose = c2w[-1]
        new = BLOCK * PPF
        video_mask = torch.ones(1, new, 1, device=self.device)
        # video tokens are stored channel-major, as the release's patchified views of (1, 128, T, H, W) latents;
        # the transformer's bf16 matmuls round differently on a contiguous layout
        video_clean = torch.zeros(1, 128, new, device=self.device, dtype=torch.bfloat16).mT
        video = torch.randn(1, new, 128, device=self.device, dtype=torch.bfloat16, generator=self.gen).mT.contiguous().mT
        if self.block == 0:  # VideoConditionByLatentIndex: latent 0 is the clean image
            c2w, ids = np.concatenate([np.eye(4)[None], c2w]), [0] + ids
            video_mask[:, :PPF] = 0.0
            video_clean[:, :PPF] = self.image
            video[:, :PPF] = self.image
        vs = BLOCK * self.block
        video_positions = self.video_positions(vs, vs + BLOCK)
        as_, ae = self.audio_start, self.audio_end(video_positions[0, 0, -1, 1])
        audio_mask = torch.ones(1, ae - as_, 1, device=self.device)
        audio_clean = torch.zeros(1, ae - as_, 128, device=self.device, dtype=torch.bfloat16)
        audio = torch.randn(1, ae - as_, 128, device=self.device, dtype=torch.bfloat16, generator=self.gen)

        # one iteration of generate_sequence's block loop
        origin = c2w[0, :3, 3] if self.scale * np.linalg.norm(c2w[0, :3, 3]) > self.controls.NORMALIZATION.max_radius \
            else np.zeros(3)
        sigma = self.sigmas[:1]
        target = self.av_block(
            video=self.modality(latent=video, sigma=sigma, timesteps=video_mask[..., 0], positions=video_positions,
                                context=self.video_context, video_control=self.camera(c2w, ids, origin)),
            audio=self.modality(latent=audio, sigma=sigma, timesteps=audio_mask[..., 0],
                                positions=self.audio_positions(as_, ae), context=self.audio_context))
        history = [self.av_block(video=replace(v, video_control=self.camera(c, i, origin)), audio=a)
                   for v, a, c, i in self.history]
        rebuilt = self.prepare_context(transformer=self.transformer, history=history, target=target, policy=self.policy,
                                       static_context_id=("rebuild", self.block))
        for i in range(len(self.sigmas) - 1):
            sigma, sigma_next = self.sigmas[i:i + 1], self.sigmas[i + 1:i + 2]
            with self.use_kv_cache(rebuilt.cache, phase="read", block_index=rebuilt.local_target_index,
                                   static_context_id=("denoise", i)):
                video_velocity, audio_velocity = self.transformer(
                    video=self.at_sigma(rebuilt.target.video, latent=video, sigma=sigma, denoise_mask=video_mask),
                    audio=self.at_sigma(rebuilt.target.audio, latent=audio, sigma=sigma, denoise_mask=audio_mask),
                    perturbations=None)
            video = self.sample_next(
                self.masked_clean(self.predict_clean(video, video_velocity, sigma), video_clean, video_mask), sigma_next,
                generation_mask=video_mask, condition_latent=video_clean, generator=self.state_gen)
            audio = self.sample_next(
                self.masked_clean(self.predict_clean(audio, audio_velocity, sigma), audio_clean, audio_mask), sigma_next,
                generation_mask=audio_mask, condition_latent=audio_clean, generator=self.state_gen)
        video = self.masked_clean(video, video_clean, video_mask)
        audio = self.masked_clean(audio, audio_clean, audio_mask)
        clean = torch.zeros(1, device=self.device)
        self.history.append((self.at_sigma(target.video, latent=video, sigma=clean, denoise_mask=video_mask),
                             self.at_sigma(target.audio, latent=audio, sigma=clean, denoise_mask=audio_mask), c2w, ids))
        self.history = self.history[:1] + self.history[1:][-2:]  # select_history_indices keeps no others
        self.block, self.audio_start = self.block + 1, ae

        # InferenceRunner._decode_video over the window ending at this block, and save_video's uint8 conversion
        latent = self.video_patchifier.unpatchify(video, self.video_shape(1, 128, BLOCK, HEIGHT // 32, WIDTH // 32))
        self.latents = torch.cat([self.latents, latent], dim=2)[:, :, -DECODE_WINDOW:]
        pixels = torch.cat(list(self.decoder.tiled_decode(self.latents, tiling_config=self.tiling)), dim=2)[:, :, -len(actions):]
        pixels = ((pixels + 1.0) / 2.0).clamp(0.0, 1.0)[0].float() * 255
        return pixels.to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
