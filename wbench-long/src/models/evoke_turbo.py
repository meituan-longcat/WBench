"""Alaya-EVOKE-Turbo (AlayaLab/Evoke-Turbo, arXiv 2608.13546), 14B distilled DiT in bf16.

Pose-conditioned at 640x384, 24 fps, with the released post-distill i2v recipe
(scripts/inference/infer_post_distill.sh MODE=i2v, TRANSFORMER_PATH=models/evoke-turbo):
chunks of 9 latents (36 frames, 1.5 s) sampled with a 3-stage pyramid at one step per
stage and no CFG, history tiers [16, 2, 1], and the camera given only through the world
state bank: ViGeo depth of every generated chunk is unprojected at its commanded poses
into a point cloud, which is rendered into the next chunk's views (backward z-buffer) and
fed to the model as the warp tier. i2v is zero-shot for this v2v-distilled model; the
release supports it and builds chunk 0's warp from the reference image.

Streaming follows the release's own live path (InteractiveUI, pipe._evoke_live): the
pipeline runs in a worker thread and, at the start of chunk k, waits for that chunk's 36
poses (pixel indices 36k..36k+35), which is all chunk k reads; the frames come back from
the per-chunk persistent VAE decode. Pixel index 36k+o is the pose at the end of output
frame o of chunk k, so a chunk ends on 1.5 s boundaries and never sees a later pose.
Chunk 0 decodes 36 frames, the first being the reference view at pixel index 0 (replaced
by the image itself, lead_frames = 1). Sessions open with a hold, so chunk 0 is static.
Poses are absolute OpenCV camera-to-world matrices with the first camera as world, as the release expects (its live controller uses the same axes); one canonical
unit is one pose unit. The release defines the pose unit through the depth scale: the
reference image's median ViGeo depth is 5 units (VIGEO_DEPTH_MEDIAN_TARGET), so walking
at 1 unit/s covers a fifth of the median scene depth per second (the live UI offers
0.5-6 units/s and 10-60 deg/s). Intrinsics: a pinhole with the case hfov at the image's
resolution, mapped to 640x384 by the release's resize + centre-crop rule; the image
itself is resized without crop, as infer_single.py does.

Deviations from the release:
  * the per-chunk motion clamp (10 deg / 3 units per chunk) and the 5-frame pose smoothing
    of the offline launcher are not applied; both preprocess a whole pose file (the
    smoothing is centred, so it reads ahead), and the live path does not use them either;
  * output is streamed per chunk (STREAM_LONG=1 semantics; the pixels are identical) and
    the depth estimator's weights stay loaded across sessions as in the release's batch mode;
  * torch 2.8 / flash-attn 2.8.1 instead of the pinned torch 2.4 / flash-attn 2.8.3, with
    the FA2 backend forced as in the reference environment; diffusers 0.39.0 for the
    0.39.0.dev0 fork.
The point cloud keeps the last GEO_HIST_MAX_FRAMES frames (the release's sliding window,
off by default, "required beyond ~10 min"). The unbounded cloud adds about 0.15 GB per chunk
(35 GB at the start, about 95 GB at 10 min), so the window is set to the longest span that
fits on an 80 GB GPU: sessions up to 5 min are identical to the default recipe, and longer
ones see only the last ~5 min of the cloud. No length limit (3000 chunks are reserved, 75 min).
"""
import atexit
import os
import queue
import sys
import threading

import numpy as np
import torch
from PIL import Image

from .base import WorldModel

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "Evoke")
HEIGHT, WIDTH = 384, 640
CHUNK = 36                  # pixel indices per chunk (9 latents x 4)
MAX_CHUNKS = 3000
GEO_HIST_MAX_FRAMES = 7500  # a little over 5 min of pixel frames
# scripts/inference/infer_batch.py argv for MODE=i2v under infer_post_distill.sh, minus the per-case
# inputs, the pose-file preprocessing and the output side files
ARGV = [
    "--ckpt_path", "models/evoke-base", "--transformer_path", "models/evoke-turbo",
    "--is_enable_stage2", "--stage2_num_stages", "3", "--stage2_steps", "1", "1", "1",
    "--stage2_stage_range", "0", "0.3333333333333333", "0.6666666666666666", "1",
    "--stage2_warp_compression_mode", "fixed_mem",
    "--height", str(HEIGHT), "--width", str(WIDTH), "--num_frames", str(33 * MAX_CHUNKS), "--fps", "24",
    "--num_inference_steps", "3", "--guidance_scale", "1.0", "--vae_decode_type", "persistent",
    "--start_seconds", "0.0", "--ref_seconds", "0.0", "--no_raw_sink_frames",
    "--use_geometric_state", "--visibility_aware_noise",
    "--warp_noise_sigma_invisible", "1.0", "--warp_noise_sigma_min", "0.0", "--warp_noise_sigma_max", "0.135",
    "--visible_token_threshold", "0.5", "--prefix_idx_mode", "zero", "--warp_rope_mode", "overlap_noise",
    "--warp_lag_chunks", "0", "--geo_recon_backend", "da3", "--geo_cloud_update_n", "12",
    "--geo_da3_weights", "models/DA3", "--geo_da3_process_res", "644", "--geo_depth_backend", "vigeo",
    "--geo_vigeo_weights", "models/ViGeo1.1", "--geo_vigeo_mode", "chunk", "--geo_vigeo_scale_mode", "auto",
    "--geo_vigeo_scale_value", "0.0", "--geo_vigeo_depth_median_target", "5", "--geo_vigeo_anchor_windows", "4",
    "--geo_vigeo_cache_keep_frames", "6", "--geo_vigeo_intr_source", "gt",
    "--geo_da3_render_mode", "backward_zbuf", "--geo_bw_fill_iters", "12", "--geo_warp_stage0_only",
    "--geo_hist_max_frames", str(GEO_HIST_MAX_FRAMES),
    "--sample_type", "i2v", "--image_noise_sigma_min", "0.0", "--image_noise_sigma_max", "0.0",
    "--joystick_hud", "off", "--prompt", "", "--output_folder", "unused",
]
NEGATIVE = ("oversaturated, garish colors, color shift, hue shift, color drift, inconsistent colors, color cast, "
            "color banding, flickering, jittery motion, abrupt transitions, sudden scene changes, temporal "
            "inconsistency, static, still picture, blurred details, subtitles, style, works, paintings, images, "
            "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused "
            "fingers, three legs, many people in the background, walking backwards, messy background")


class Stop(BaseException):
    """Ends the worker's rollout; BaseException because the pipeline swallows Exception from callbacks."""


class Model(WorldModel):
    control = "pose"
    fps = 24
    chunk_frames = 36
    action_frames = 1
    lead_frames = 1

    def __init__(self):
        os.environ["EVOKE_FORCE_FA2"] = "1"
        os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
        os.chdir(ROOT)
        sys.path.insert(0, ROOT)
        sys.path.insert(0, os.path.join(ROOT, "scripts", "inference"))
        import infer_single
        from evoke.dataset.evoke_data.operators import transform_intrinsic_for_crop_resize

        self.crop_intrinsics = transform_intrinsic_for_crop_resize
        self.args = infer_single.parse_args(ARGV)
        self.pipe, _, _, self.device = infer_single.build_pipe(self.args)
        self.pipe._evoke_offload_text_encoder = True
        self.pipe._evoke_progress_callback = self.on_progress
        decode = self.pipe._decode_chunk_persistent_cache

        def decode_and_emit(*args, **kwargs):
            out = decode(*args, **kwargs)  # [1, 3, T, H, W] in [-1, 1]
            frames = ((out[0].float().permute(1, 2, 3, 0).clamp(-1, 1) * 0.5 + 0.5) * 255).round()
            self.outbox.put(frames.to(torch.uint8).cpu().numpy())
            return out

        self.pipe._decode_chunk_persistent_cache = decode_and_emit
        # the pipeline's prompt encoding returns the embeds of set_prompt (no CFG: no negative embeds); it reads them
        # afresh for every chunk, so set_prompt can replace them in place
        self.pipe.encode_prompt = lambda **_: (self.text, None, None, None)
        self.worker = None
        atexit.register(self.stop)

    def on_progress(self, phase, chunk_index=0, **_):
        if phase == "geometry" and not self.inbox.get():  # chunk_index's poses are in the buffer
            raise Stop

    def run(self, kwargs):
        try:
            self.pipe(**kwargs)
        except Stop:
            pass
        except BaseException as error:
            self.outbox.put(error)

    def stop(self):
        if self.worker is not None:
            self.inbox.put(False)
            self.worker.join()
            self.worker = None
            torch.cuda.empty_cache()

    @torch.no_grad()  # as the pipeline's __call__, which encoded the prompt before
    def set_prompt(self, prompt):
        if self.worker is None:  # at reset the GPU is free: keep text_encoder on GPU until pipe.__call__ captures _execution_device (pipe._evoke_offload_text_encoder=True then offloads it to CPU)
            self.pipe.text_encoder.to(self.device)
            self.text = self.encode(prompt, self.device)
        else:  # mid-session the point cloud fills the GPU: the text encoder stays on the CPU; the worker waits for
            # the next chunk's poses, so it reads the new text from that chunk on
            self.text.copy_(self.encode(prompt, torch.device("cpu")))

    def encode(self, prompt, device):
        embeds, _ = self.pipe._get_t5_prompt_embeds(prompt=prompt, max_sequence_length=512, device=device)
        return embeds.to(self.device, self.pipe.transformer.dtype)

    def reset(self, image, prompt, hfov, seed):
        self.stop()
        self.set_prompt(prompt)
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        img = Image.open(image).convert("RGB")
        w, h = img.size
        f = w / 2 / np.tan(np.deg2rad(hfov) / 2)
        K = torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        Ks = self.crop_intrinsics(K, h, w, HEIGHT, WIDTH)
        img = img.resize((WIDTH, HEIGHT), Image.LANCZOS)
        self.c2w = torch.eye(4, device=self.device).repeat(CHUNK * MAX_CHUNKS, 1, 1)
        self.chunk = 0

        self.pipe._geo_vsnoise_cfg["warp_patch_drop_seed"] = seed
        a = self.args
        kwargs = dict(
            prompt=prompt, negative_prompt=NEGATIVE, height=HEIGHT, width=WIDTH, num_frames=a.num_frames,
            num_inference_steps=a.num_inference_steps, guidance_scale=a.guidance_scale, image=img,
            image_noise_sigma_min=0.0, image_noise_sigma_max=0.0, video=None,
            video_noise_sigma_min=a.video_noise_sigma_min, video_noise_sigma_max=a.video_noise_sigma_max,
            use_dynamic_shifting=not a.no_dynamic_shifting, time_shift_type="exponential", is_keep_x0=True,
            history_sizes=[16, 2, 1], is_enable_stage2=True, vae_decode_type="persistent", output_type="np",
            return_dict=True, generator=torch.Generator(device=self.device).manual_seed(seed), use_kv_cache=False,
            stream_output=True, stage2_num_stages=3, stage2_num_inference_steps_list=[1, 1, 1], use_dmd=False,
            is_amplify_first_chunk=False,
            attention_kwargs={"stage2_warp_compression_mode": "fixed_mem", "history_visible_token_threshold": 0.1},
            chunk_prompts={}, use_geometric_state=True, geo_disable_prev_short=a.geo_disable_prev_short,
            geo_lora_path=a.geo_lora_path, geo_score=a.geo_score, geo_nearby_k=a.geo_nearby_k,
            geo_select_k=a.geo_select_k, geo_top_k=a.geo_select_k,
            geo_bank_max=a.geo_bank_max if a.geo_bank_max > 0 else None, geo_init_k=a.geo_init_k,
            geo_score_kwargs={}, lingbot_c2ws=self.c2w, lingbot_Ks=Ks, event_chunks=[], event_prompt=a.event_prompt,
        )
        self.worker = threading.Thread(target=self.run, args=(kwargs,), daemon=True)
        self.worker.start()
        return np.asarray(img)

    def step(self, actions, poses):
        end = CHUNK * (self.chunk + 1)
        self.c2w[end - len(poses):end] = torch.from_numpy(poses).float()
        self.inbox.put(True)
        frames = self.outbox.get()
        if isinstance(frames, BaseException):
            raise frames
        if self.chunk == 0:
            frames = frames[1:]  # the reference view
        self.chunk += 1
        return frames
