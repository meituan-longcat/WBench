"""SANA-WM streaming (Efficient-Large-Model/SANA-WM_streaming, arXiv 2605.15178) in bf16.

Pose-conditioned at 1280x704, 16 fps, with the canonical recipe of
inference_video_scripts/wm/inference_sana_wm_streaming.py: the chunk-causal distilled
stage-1 DiT (hybrid Gated DeltaNet / softmax) samples chunks of 3 latents (24 frames,
temporal VAE stride 8) in 4 steps (1000/960/889/727, cfg 1, flow shift 8) with the sink
chunk and a 2-chunk softmax KV window; the chunk-causal LTX-2 refiner refines each chunk
as one 3-latent block in 3 steps against the source sink and a sliding KV window of 11
latents; the causal LTX-2 VAE decodes each refined block, carrying its cache. The
refiner transformer is torch.compiled as the script does. The first chunk also covers the
image latent, whose decoded frame is dropped, so every step returns 24 frames.

Each latent is conditioned on the camera at its last frame (raymap) and on Pluecker rays
of its 8 frames, built with the release's _pack_camera_conditions from the commanded
camera-to-world poses (OpenCV, world = first camera) and intrinsics from the case hfov.
Training poses are metric (each clip's translations are multiplied by its metric scale),
so one canonical unit is taken as one metre: 1 unit/s is a walking pace.

The official script builds the camera tensors of the whole clip up front and runs stage 1,
the refiner and the decoder on three CUDA streams. Stage 1 only reads the camera tensors
of the chunk it is generating and every stage depends only on its own chunk and the past,
so this adapter writes each chunk's camera tensors as its poses arrive and runs the three
stages one after another per step: the same computation, without the stream overlap.
Deviations:
  * the noise and camera buffers are allocated for the 1024-latent limit, not the clip
    length (the clip length is unknown when a session starts);
  * the stage-1 and refiner seeds are the case seed, not the script's 42;
  * the stage-1 text encoder gemma-2-2b-it is loaded from weights/ instead of the Hub;
  * no blank-frame guard (it replaces all-uniform frames from multi-stream decode glitches).
Stage-1 RoPE has 1024 temporal positions, so a session ends at 1 + 8 * 1023 frames
(8 min 31 s); the refiner's RoPE is continuous in seconds and has no table limit.
"""
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

from .base import WorldModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(ROOT, "third_party", "Sana")
WEIGHTS = os.path.join(ROOT, "weights", "SANA-WM_streaming")
GEMMA2 = os.path.join(ROOT, "weights", "gemma-2-2b-it")
LATENTS = 1024           # stage-1 RoPE table length
CHUNK = 3                # latents per stage-1 chunk and refiner block
STRIDE = 8               # frames per latent
METRES_PER_UNIT = 1.0


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = CHUNK * STRIDE
    action_frames = 1
    max_frames = 1 + STRIDE * (LATENTS - 1)

    def __init__(self):
        sys.path.insert(0, CODE)
        from inference_video_scripts.wm import inference_sana_wm as wm  # noqa: E402
        from inference_video_scripts.wm import inference_sana_wm_streaming as script  # sets the script's env knobs
        import pyrallis
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from diffusion.model.ltx2 import CausalVaeStreamingDecoder
        from diffusion.refiner.diffusers_ltx2_refiner import STAGE_2_DISTILLED_SIGMA_VALUES, RefinerChunkRunner

        def gemma2(name, device):  # builder.get_tokenizer_and_text_encoder with the local copy of the Hub repo
            tokenizer = AutoTokenizer.from_pretrained(GEMMA2)
            tokenizer.padding_side = "right"
            encoder = AutoModelForCausalLM.from_pretrained(GEMMA2, torch_dtype=torch.bfloat16).get_decoder().to(device)
            return tokenizer, encoder

        wm.get_tokenizer_and_text_encoder = gemma2
        self.wm, self.Decoder, self.Runner = wm, CausalVaeStreamingDecoder, RefinerChunkRunner
        self.device = torch.device("cuda")
        script._apply_fast_defaults()

        config = pyrallis.parse(config_class=wm.InferenceConfig, config_path=str(script.DEFAULT_CONFIG), args=[])
        config.vae.vae_type = "LTX2VAE_diffusers_causal"
        config.vae.vae_pretrained = os.path.join(WEIGHTS, "ltx2_causal_vae")
        self.refiner_settings = wm.RefinerSettings(
            root=os.path.join(WEIGHTS, "refiner_diffusers"), gemma_root=os.path.join(WEIGHTS, "gemma3_12b"),
            sink_size=1, block_size=CHUNK, kv_max_frames=script.DEFAULT_REFINER_KV_MAX_FRAMES)
        self.pipe = wm.SanaWMPipeline(config=config, model_path=os.path.join(WEIGHTS, "sana_dit", "model.pt"),
                                      device=self.device, refiner=self.refiner_settings)
        self.pipe.refiner.transformer = torch.compile(self.pipe.refiner.transformer,
                                                      mode="max-autotune-no-cudagraphs", dynamic=True)
        self.steps = [int(t) for t in script.DEFAULT_DENOISING_STEP_LIST.split(",")]
        self.flow_shift = config.scheduler.inference_flow_shift
        self.sigmas = torch.tensor(STAGE_2_DISTILLED_SIGMA_VALUES, dtype=torch.float32, device=self.device)
        self.H, self.W = wm.TARGET_HEIGHT, wm.TARGET_WIDTH
        self.lat_h, self.lat_w = self.H // config.vae.vae_stride[-1], self.W // config.vae.vae_stride[-1]
        self.refiner = None

    @torch.inference_mode()
    def set_prompt(self, prompt):
        """Stage 1 reads its text per chunk from the solver's per-chunk conditions, the refiner per block from its
        runner; neither caches the text's K/V (SANA_WM_REFINER_CROSS_ATTN_KV_CACHE is off)."""
        pipe = self.pipe
        # generate_streaming's order: the refiner prompt first, for which Gemma-3 visits the GPU while the video
        # models wait on the CPU (the session's caches and buffers stay), then they come back
        self.refiner_text = pipe._get_streaming_refiner_prompt(prompt)
        pipe.refiner.move_video_modules(self.device)
        pipe.refiner.offload_video_unused_audio_modules("cpu")
        pipe.model.to(self.device)
        pipe._move_vae_decoder_for_streaming(self.device)
        self.cond, self.cond_mask, self.neg, _ = pipe._get_streaming_stage1_prompt(prompt, "")
        if self.refiner is not None:  # mid-session (reset builds the solver and the runner from the above)
            self.solver.condition[self.chunk:] = self.cond
            self.solver.mask[self.chunk:] = self.cond_mask
            self.refiner._prompt_embeds, self.refiner._prompt_attention_mask = self.refiner_text

    @torch.inference_mode()
    def reset(self, image, prompt, hfov, seed):
        wm, pipe = self.wm, self.pipe
        src = Image.open(image).convert("RGB")
        img, src_size, resized_size, crop = wm.resize_and_center_crop(src)
        f = src.width / (2 * math.tan(math.radians(hfov) / 2))
        intr = wm.transform_intrinsics_for_crop(
            np.array([[f, f, src.width / 2, src.height / 2]], dtype=np.float32), src_size, resized_size, crop)
        intr[:, [0, 2]] *= self.lat_w / self.W
        intr[:, [1, 3]] *= self.lat_h / self.H
        self.intr = torch.from_numpy(intr).float().repeat(CHUNK * STRIDE + 1, 1)

        self.stage1 = self.refiner = None  # free the last session's caches before Gemma-3 visits the GPU
        self.set_prompt(prompt)
        pipe.vae.encoder.to(self.device)  # generate_streaming parks the encoder on the CPU after each encode
        x = (torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 127.5 - 1)[None, :, None]
        first = wm.vae_encode(pipe.config.vae.vae_type, pipe.vae, x.to(self.device, pipe.vae_dtype),
                              device=self.device).to(pipe.weight_dtype)
        pipe._offload_vae_encoder_for_streaming()

        gen = torch.Generator(self.device).manual_seed(seed)
        z = torch.randn(1, first.shape[1], LATENTS, self.lat_h, self.lat_w, dtype=pipe.weight_dtype,
                        device=self.device, generator=gen)
        z[:, :, :1] = first
        self.sink = first
        self.raymap = torch.zeros(1, LATENTS, 20, dtype=pipe.weight_dtype, device=self.device)
        self.plucker = torch.zeros(1, 6 * STRIDE, LATENTS, self.lat_h, self.lat_w, dtype=pipe.weight_dtype,
                                   device=self.device)
        pipe.model.__dict__.pop("forward_long", None)  # drop the previous session's camera-slicing patch
        self.solver = wm.SelfForcingFlowEulerCamCtrl(
            pipe.model, condition=self.cond, uncondition=self.neg, cfg_scale=1.0, flow_shift=self.flow_shift,
            model_kwargs=dict(data_info={"img_hw": torch.tensor([[self.H, self.W]], dtype=torch.float,
                                                                device=self.device),
                                         "condition_frame_info": {0: 0.0}},
                              mask=self.cond_mask, camera_conditions=self.raymap, chunk_plucker=self.plucker),
            base_chunk_frames=CHUNK, num_cached_blocks=2, sink_token=True, use_softmax_attention=True)
        self.stage1 = self.solver.sample_chunks(z, generator=gen, denoising_step_list=self.steps)

        embeds, mask = self.refiner_text
        self.refiner = self.Runner(
            pipe.refiner, prompt_embeds=embeds, prompt_attention_mask=mask, fps=float(self.fps),
            sigmas=self.sigmas, source_sink_frames=1, block_size=CHUNK,
            kv_max_frames=self.refiner_settings.kv_max_frames, seed=seed,
            spatial_shape=(self.lat_h, self.lat_w), latent_channels=first.shape[1])
        self.decoder = self.Decoder(pipe.vae)
        self.decoder.reset()
        self.chunk = 0
        self.pose = np.eye(4)
        return np.asarray(img)

    @torch.inference_mode()
    def step(self, actions, poses):
        k = self.chunk
        # frames 24k .. 24k+24 give the latents of this chunk (the window's latent 0 is the previous chunk's last)
        window = np.concatenate([self.pose[None], poses]).astype(np.float32)
        window[:, :3, 3] *= METRES_PER_UNIT
        self.pose = poses[-1]
        cam = self.wm._pack_camera_conditions(torch.from_numpy(window), self.intr, len(window), CHUNK + 1,
                                              self.lat_h, self.lat_w, STRIDE)
        lo = 0 if k == 0 else 1
        first_latent = 0 if k == 0 else CHUNK * k + 1
        self.raymap[0, first_latent:CHUNK * (k + 1) + 1] = cam["raymap"][lo:].to(self.device, self.raymap.dtype)
        self.plucker[0, :, first_latent:CHUNK * (k + 1) + 1] = cam["chunk_plucker"][:, lo:].to(self.device,
                                                                                                self.plucker.dtype)

        _, latents, start, end = next(self.stage1)
        if k == 0:  # the first chunk holds the image latent, the refiner's source sink
            refined = self.refiner.refine_block(block_idx=0, clean_block=latents[:, :, 1:], block_start=1,
                                                block_end=end, sink_seed_frames=self.sink)
            refined = torch.cat([self.sink, refined], 2)
        else:
            refined = self.refiner.refine_block(block_idx=k, clean_block=latents, block_start=start, block_end=end)
        video = self.decoder.decode_chunk(refined)
        frames = ((video + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 3, 0).cpu().numpy()
        self.chunk += 1
        return frames[1:] if k == 0 else frames
