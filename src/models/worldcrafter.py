"""WorldCrafter-Fast (TencentARC/WorldCrafter, arXiv 2609.24984): Helios-style 14B chunked DiT with two
DMD-distilled branches (high / low noise), UCPE camera attention and a RepEncoder 3D-aware memory, in bf16
at 640x384, 16 fps, loaded by the released WorldCrafter.from_pretrained(model_type="fast") with its
inference_config.json (I2V: 3 pyramid stages x 2 steps, 5 high-noise + 1 low-noise forward, CFG 1).

Pose-conditioned: one chunk is 9 latents = 33 frames, each with its camera-to-world pose (OpenCV axes,
the convention of the repository: x right, y down, z forward). UCPE reads the poses relative to the
chunk's first frame; the memory retrieves 8 past latents by trajectory field-of-view coverage of the
global poses and renders 4 memory latents for the chunk with the RepEncoder. One canonical unit is one
model unit: the interactive demo's default control moves 2 units and turns 30 deg per chunk (0.97 units/s,
14.5 deg/s), the benchmark's canonical rates.

Streaming follows worldcrafter/streaming.py:stream_chunks, which the interactive demo drives chunk by
chunk with an append-only memory provider that refuses future poses; each chunk sees only its own and
earlier poses. The first chunk starts at the conditioning view: its model frame 0 re-renders the image at
the start pose and is dropped, so lead_frames = 1 (sessions open with a hold, so that pose is the
identity). Every chunk is decoded on its own, as in the official pipeline.

Deviations:
  * stream_chunks is reproduced here call for call (same functions, same RNG order) instead of being
    called, because it caps a session at 50 chunks (103 s), a limit of the demo service. The offline
    inference.py accepts trajectories of any length and the model has no positional limit (every chunk
    uses the same history indices 0..16), so max_frames is None;
  * the seed image is center-cropped to 5:3 instead of stretched, and the UCPE camera fov (the CLI's
    --camera-x-fov, default 100) and the retrieval frustum (--memory-fov-h-deg / --memory-fov-v-deg) are
    set from the case hfov after the crop; the RepEncoder's own ray intrinsics are fixed in the release;
  * the case prompt is used as given (the release suggests 80-120 word prompts); torch.compile is off,
    as in inference.py (the demo turns it on);
  * when the RepEncoder's float32 camera normalization fails its own identity check, it is redone in float64.
    Retrieved views that nearly coincide (a turn in place) more than about 100 units from the start leave a
    float32 residual above its zero-baseline threshold, which the scene scale then amplifies; journeys reach
    such distances. Every chunk that passes the check is unchanged.
"""
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

from .base import WorldModel

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "WorldCrafter")
WEIGHTS = os.path.join(PROJECT, "weights", "WorldCrafter-Fast")
HEIGHT, WIDTH = 384, 640
LATENTS = 9  # latents per chunk
CHUNK = 33   # frames per chunk


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = CHUNK
    action_frames = 1
    lead_frames = 1  # model frame 0 of the first chunk is the conditioning view

    def __init__(self):
        sys.path.insert(0, ROOT)
        from diffusers.utils.torch_utils import randn_tensor
        from worldcrafter import WorldCrafter
        from worldcrafter.camera import relative_poses
        from worldcrafter.diffusers.pipeline import _render_repencoder_memory_latents
        from worldcrafter.fast.sampling import sample_fast
        from worldcrafter.repencoder import RepEncoderInferenceMemoryProvider, RepEncoderInferenceProviderConfig
        import worldcrafter.repencoder.camera as repencoder_camera

        released = repencoder_camera.normalize_source_target_cameras

        def normalize(source, target, **kwargs):
            try:
                return released(source, target, **kwargs)
            except RuntimeError:  # float32 identity check, see the module docstring
                return tuple(t.float() for t in released(source.double(), target.double(), **kwargs))
        repencoder_camera.normalize_source_target_cameras = normalize

        self.randn, self.relative_poses, self.render_memory = randn_tensor, relative_poses, _render_repencoder_memory_latents
        self.sample_fast, self.provider_cls, self.provider_cfg = sample_fast, RepEncoderInferenceMemoryProvider, RepEncoderInferenceProviderConfig
        self.device = torch.device("cuda:0")
        self.model = WorldCrafter.from_pretrained(WEIGHTS, model_type="fast", device=self.device,
                                                  attention_backend="native", enable_compile=False)
        self.pipe = self.model.pipeline
        self.pipe.set_progress_bar_config(disable=True)
        vae = self.pipe.vae
        self.mean = torch.tensor(vae.config.latents_mean, device=self.device, dtype=vae.dtype).view(1, 16, 1, 1, 1)
        self.std = 1.0 / torch.tensor(vae.config.latents_std, device=self.device, dtype=vae.dtype).view(1, 16, 1, 1, 1)
        ids = torch.arange(17).split([1, 4, 2, 1, 9])  # image 0, memory 1..4, mid 5..6, recent 7, chunk 8..16
        self.ids = dict(indices_hidden_states=ids[4][None], indices_latents_history_short=torch.cat([ids[0], ids[3]])[None],
                        indices_latents_history_mid=ids[2][None], indices_latents_history_long=ids[1][None])

    def noised(self, latents):
        sigma = torch.rand(1, device=self.device, generator=self.gen) * (0.135 - 0.111) + 0.111
        return sigma * self.randn(latents.shape, generator=self.gen, device=self.device) + (1 - sigma) * latents

    @torch.inference_mode()
    def reset(self, image, prompt, hfov, seed):
        img = Image.open(image).convert("RGB")
        kept = min(1.0, img.height * WIDTH / HEIGHT / img.width)  # share of the width the crop keeps
        half = math.atan(math.tan(math.radians(hfov) / 2) * kept)
        self.x_fov = math.degrees(2 * half)
        img = ImageOps.fit(img, (WIDTH, HEIGHT), method=Image.LANCZOS)

        self.configure()
        pipe = self.pipe
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.provider = self.provider_cls(self.model.memory_provider.runtime, self.provider_cfg(
            seed=seed, trajectory_fov_horizontal_fov_degrees=self.x_fov,
            trajectory_fov_vertical_fov_degrees=math.degrees(2 * math.atan(math.tan(half) * HEIGHT / WIDTH))),
            append_only=True)

        # stream_chunks, up to its first yield
        self.set_prompt(prompt)
        pixels = pipe.video_processor.preprocess(img, height=HEIGHT, width=WIDTH)
        prefix, fake = pipe.prepare_image_latents(pixels, latents_mean=self.mean, latents_std=self.std,
                                                  num_latent_frames_per_chunk=LATENTS, dtype=torch.float32,
                                                  device=self.device, generator=self.gen)
        self.prefix = self.noised(prefix)
        fake = self.noised(fake)
        self.history = torch.cat([torch.zeros(1, 16, 3, HEIGHT // 8, WIDTH // 8, device=self.device), fake], dim=2)
        self.generated = self.history[:, :, :0]
        self.local, self.world = [], []
        self.index = 0
        return np.asarray(img)

    @torch.inference_mode()
    def set_prompt(self, prompt):
        # every chunk is sampled afresh against these embeds; the text encoder stays on the GPU throughout
        embeds, _ = self.pipe.encode_prompt(prompt=prompt, negative_prompt="", do_classifier_free_guidance=False,
                                            num_videos_per_prompt=1, device=self.device, max_sequence_length=512)
        self.embeds = embeds.to(self.pipe.transformer.dtype)

    def configure(self):
        """The pipeline's session settings: demo/engine.py initialize_session and stream_chunks up to its first yield."""
        pipe = self.pipe
        pipe.stage_model_trace.clear()
        pipe.resident_branches.switch("equal")
        pipe.fast_inference_mode = "i2v"
        pipe._guidance_scale = 1.0
        pipe._attention_kwargs = None
        pipe._interrupt = False
        pipe._current_timestep = None

    @torch.inference_mode()
    def step(self, actions, poses):
        first = self.index == 0
        if first:  # model frame 0 sits at the start pose
            poses = np.concatenate([np.eye(4)[None], poses])
        # demo/engine.py next_chunk: chunk-relative poses for UCPE, global poses for retrieval
        world = poses[:, :3].astype(np.float32)
        self.world.append(world)
        self.local.append(self.relative_poses(world))
        tensor = lambda chunks: torch.from_numpy(np.concatenate(chunks)[None]).to(self.device)
        camera = dict(pose=tensor(self.local), retrieval_pose=tensor(self.world),
                      x_fov=torch.tensor([self.x_fov], device=self.device), xi=torch.tensor([0.0], device=self.device))
        self.provider.append_trajectory(camera["retrieval_pose"], self.index)

        # stream_chunks, one iteration of its chunk loop
        pipe = self.pipe
        camera = dict(camera, c2w=camera["retrieval_pose"])
        memory = (self.generated.new_zeros(1, 16, 4, HEIGHT // 8, WIDTH // 8) if first else self.render_memory(
            memory_provider=self.provider, generated_latents=self.generated, camera_trajectory=camera,
            chunk_index=self.index, num_latent_frames_per_chunk=LATENTS, vae_scale_factor_temporal=4,
            generator=self.gen))
        mid, recent = self.history[:, :, -3:].split([2, 1], dim=2)
        latents = pipe.prepare_latents(1, 16, HEIGHT, WIDTH, CHUNK, dtype=torch.float32, device=self.device,
                                       generator=self.gen, latents=None)
        with pipe.progress_bar(total=6) as progress:
            latents = self.sample_fast(
                pipe, latents=latents, pyramid_num_stages=3, prompt_embeds=self.embeds, guidance_scale=1.0,
                latents_history_short=torch.cat([self.prefix, recent], dim=2), latents_history_mid=mid,
                latents_history_long=memory, attention_kwargs={}, camera_trajectory=camera,
                num_latent_frames_per_chunk=LATENTS, chunk_index=self.index, camera_restart_each_chunk=False,
                ucpe_pixel_center=True, device=self.device, transformer_dtype=pipe.transformer.dtype,
                callback_on_step_end_tensor_inputs=[], progress_bar=progress, **self.ids)
        self.generated = torch.cat([self.generated, latents], dim=2)
        self.history = latents[:, :, -3:].clone()
        video = pipe.vae.decode(latents.to(pipe.vae.dtype) / self.std + self.mean, return_dict=False)[0]
        frames = (pipe.video_processor.postprocess_video(video, output_type="np")[0] * 255).astype(np.uint8)
        self.index += 1
        return frames[1:] if first else frames
