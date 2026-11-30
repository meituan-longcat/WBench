"""Matrix-Game 3.5 (Riemann-Dynamics/Matrix-Game-3.5, arXiv 2608.29910), distilled 5B first-person DiT in bf16.

Pose-conditioned at 1280x704, 16 fps, with the released configs/infer_distilled.yaml
unchanged: chunks of 3 latents (12 frames) denoised in 3 steps (schedule 1000/667/333,
which the shifted scheduler turns into timesteps 1000/908/712; x0 + renoise), student
CFG 3 with the config's negative prompt, a rolling KV cache of a moving anchor latent
plus the last 6 chunks, one pose-nearest generated context latent per chunk, and Patch
Memory: every generated frame is registered with Depth-Anything-3
(DA3NESTED-GIANT-LARGE-1.1) depth at its commanded pose and warped into the next
chunk's views. Poses enter PRoPE as metric world-to-camera matrices; one canonical unit
is taken as one metre (1 unit/s is a walking pace, the scale of the bundled first-person
trajectories). Intrinsics come from the case hfov.

The official script reads the whole trajectory up front and runs
causal_rollout._run_causal_kv_rollout, but that loop only ever reads the poses of the
chunk being generated, so this adapter streams the same loop (its standard-profile
branch) chunk by chunk with the repository's own functions for every model, memory and
VAE step. On a shared reference trajectory it reproduces the official latents up to
bf16 rounding. Deviations:
  * the video is the per-chunk decode the rollout itself uses for memory registration
    (one latent of VAE context), not one decode of all latents at the end;
  * the image is encoded directly, not after the CLI's round trip through an mp4v video;
  * the rollout seed is the case seed, not the config's 3407;
  * memory only: T5 waits on the CPU between sessions, and the KV window is rebuilt block
    by block so it never exists twice (the official loop peaks above 46 GB, this at 33 GB);
  * speed only: Depth-Anything-3 stays on the GPU instead of moving there and back to the CPU
    around every chunk's registration, and the RoPE table of a list of positions, rebuilt on the
    CPU for each DiT call, is reused by the calls of a chunk (same values, read only).
RoPE has 1024 temporal positions and the anchor takes position 1, so a session ends at
1 + 4 * 1022 frames (4 min 15 s).
"""
import json
import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps

from .base import WorldModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(ROOT, "third_party", "Matrix-Game-3.5")
CKPT = os.path.join(ROOT, "weights", "Matrix-Game-3.5-Distilled", "first-person.safetensors")
WAN = os.path.join(ROOT, "weights", "Matrix-Game-3.0")  # Wan2.2-TI2V-5B T5, VAE and tokenizer
DA3 = os.path.join(ROOT, "weights", "DA3NESTED-GIANT-LARGE-1.1")
HEIGHT, WIDTH = 704, 1280
LAT_H, LAT_W = HEIGHT // 16, WIDTH // 16
METRES_PER_UNIT = 1.0
G = 1  # the official input pipeline starts generating at frame 1, right after the anchor image


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = 12
    action_frames = 1
    max_frames = 1 + 4 * 1022

    def __init__(self):
        sys.path.insert(0, CODE)
        os.environ["DA3_MODEL_PATH"] = DA3
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # infer_distilled.py sets it as PYTORCH_ALLOC_CONF, which torch 2.8 does not read
        from distilled_config import load_inference_config
        from diffsynth.inference.causal_schedule import prepare_causal_dmd_eval_scheduler
        from diffsynth.pipelines import wan_video
        from diffsynth.pipelines.wan_video import (WAN_VIDEO_PROPE_CAMERA_UNIT, init_causal_kv_caches,
                                                   model_fn_causal_kv)
        from examples.wanvideo.pipeline.mosaic import causal_memory, causal_rollout, video_io
        from examples.wanvideo.pipeline.mosaic.causal_config import build_runtime_args
        from examples.wanvideo.pipeline.mosaic.causal_inference import _build_handler
        # loaded by path: the repo's tools/ is a namespace package, which the benchmark's own tools/ package shadows
        spec = importlib.util.spec_from_file_location("mg35_run_distilled_inference",
                                                      os.path.join(CODE, "tools", "run_distilled_inference.py"))
        run_distilled = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_distilled)
        build_model = run_distilled.build_model

        self.camera_unit, self.init_caches, self.model_fn = WAN_VIDEO_PROPE_CAMERA_UNIT, init_causal_kv_caches, model_fn_causal_kv
        self.mem, self.roll, self.vio, self.build_handler = causal_memory, causal_rollout, video_io, _build_handler
        torch.set_grad_enabled(False)
        self.device = torch.device("cuda")
        config = load_inference_config(os.path.join(CODE, "configs", "infer_distilled.yaml"))
        # the dataset/workspace arguments only feed the official file-based input pipeline, which is not used
        args = build_runtime_args(config, checkpoint=CKPT, dataset_index="", workspace="", wan_dir=WAN,
                                  tokenizer_dir=os.path.join(WAN, "google", "umt5-xxl"), memory_cache_dir="")
        # the distilled checkpoint is a full DiT state dict, so it stands in for the Wan2.2 DiT shards it replaces
        args.model_id_with_origin_paths = None
        args.model_paths = json.dumps([CKPT, os.path.join(WAN, "models_t5_umt5-xxl-enc-bf16.pth"),
                                       os.path.join(WAN, "Wan2.2_VAE.pth")])
        self.args = args
        self.module = build_model(args, SimpleNamespace(device=self.device))
        self.module.eval()
        self.pipe = self.module.pipe
        self.dit = self.pipe.dit
        self.dtype = self.pipe.torch_dtype
        self.estimator = video_io._init_registration_estimator(args, device=self.device)
        self.estimator.to(self.device)
        self.estimator.to = lambda *args, **kwargs: self.estimator  # register_source_sequence moves it every chunk
        build, tables = wan_video._kv_freqs, {}

        def kv_freqs(dit, positions, h, w, device):
            key = (tuple(int(p) for p in positions), h, w, device)
            if key not in tables:
                if len(tables) == 8:
                    tables.pop(next(iter(tables)))
                tables[key] = build(dit, positions, h, w, device)
            return tables[key]
        wan_video._kv_freqs = kv_freqs  # read by model_fn_causal_kv
        timesteps, sigmas = prepare_causal_dmd_eval_scheduler(
            self.pipe.scheduler, args.causal_dmd_denoising_step_list, timestep_wrap=args.causal_dmd_timestep_wrap,
            device=self.device, model_dtype=self.dtype)
        self.pipe.scheduler.timesteps = timesteps.to(device="cpu", dtype=torch.float32)
        self.pipe.scheduler.sigmas = sigmas.to(device="cpu", dtype=torch.float32)
        self.pipe.scheduler.training = False
        self.cs = args.causal_chunk_size
        self.ccc = args.causal_context_chunks
        self.cfg_scale = args.validation_cfg_scale
        self.query_kwargs = causal_memory._generated_memory_query_kwargs_from_args(args)
        self.negative = self.encode_prompt(args.validation_negative_prompt)

    def encode_prompt(self, text):
        # causal_rollout._run_causal_kv_rollout._enc; the 11 GB T5 waits on the CPU between sessions
        ids, mask = self.pipe.tokenizer(text, return_mask=True, add_special_tokens=True)
        self.pipe.text_encoder.to(self.device)
        emb = self.pipe.text_encoder(ids.to(self.device), mask.to(self.device))
        self.pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        emb[:, mask.gt(0).sum(dim=1).long()[0]:] = 0
        return emb.to(self.dtype)

    def set_prompt(self, prompt):
        self.context = torch.cat([self.negative, self.encode_prompt(prompt)], dim=0)

    def reset(self, image, prompt, hfov, seed):
        self.seed = seed
        self.set_prompt(prompt)
        frame = np.asarray(ImageOps.fit(Image.open(image).convert("RGB"), (WIDTH, HEIGHT), method=Image.LANCZOS))
        pixels = torch.from_numpy(frame).permute(2, 0, 1)[:, None].to(self.device, self.dtype) / 127.5 - 1.0
        # untiled, as _materialize_data encodes the anchor
        self.anchor = self.pipe.vae.encode([pixels], device=self.device, tiled=False).to(self.device, self.dtype)
        fx = WIDTH / 2 / np.tan(np.radians(hfov) / 2)
        self.K = np.array([[fx, 0, WIDTH / 2], [0, fx, HEIGHT / 2], [0, 0, 1]], dtype=np.float32)
        self.clean_extr = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)  # w2c of frame 0, one per latent sub-frame
        self.clean_intr = np.repeat(self.K[None], 4, axis=0)
        self.extr = np.zeros((0, 4, 4), dtype=np.float32)  # w2c of the generated frames
        self.intr = np.zeros((0, 3, 3), dtype=np.float32)
        self.chunk = 0
        self.last_latent = self.anchor

        c0_frames = self.vio._decode_latents_to_numpy_frames(self.pipe, self.anchor, self.device,
                                                              tiled=self.module.vae_decode_tiled)
        # _build_initial_causal_kv_dynamic_context_pool, bootstrap c0_only
        anchor_time = self.mem._history_actual_latent_time(max(0, G - 4))
        bias = 1 - anchor_time
        self.pool = self.mem._CausalKVDynamicContextPool(
            anchor_position=anchor_time + bias, anchor_camera_frame=0,
            noisy_position_offset=self.mem._causal_kv_first_noisy_actual_time(G, anchor_time) + bias - 1,
            noisy_camera_offset=0, anchor_latent=self.anchor, generated_context_publish_interval=1,
            memory_context_selection_policy="legacy",
            dynamic_context_selection_policy=self.args.causal_dynamic_context_selection_policy,
            context_pose_pool_size=self.args.causal_dynamic_context_pose_pool_size)
        self.pool.force_context_original_anchor = False
        self.pool.last_rgb_frame = np.ascontiguousarray(c0_frames[-1])

        self.handler = self.build_handler(
            {"clean_latent_indices_prope_intrinsic": torch.from_numpy(self.clean_intr),
             "clean_latent_indices_prope_extrinsic": torch.from_numpy(self.clean_extr)},
            self.args, height=HEIGHT, width=WIDTH, latent_h=LAT_H, latent_w=LAT_W, estimator=self.estimator)
        self.handler.register_source_sequence(self.device, c0_frames, extrinsics=self.clean_extr[-1:],
                                              intrinsics=self.clean_intr[-1:], depths=None, start_index=0,
                                              force_using_input_extrinics=True)
        self.memory = self.vio._encode_frames_per_frame(self.pipe, c0_frames, self.device,
                                                        tiled=self.module.vae_decode_tiled)
        self.published = 0  # generated frames registered in memory

        self.rolling = self.init_caches(len(self.dit.blocks))
        self.model_fn(self.dit, latents_chunk=self.anchor, timestep_frames=torch.zeros(1, device=self.device, dtype=self.dtype),
                      context=self.context, camera_info=self.camera_info(), cur_positions=[self.pool.anchor_position],
                      cur_frames=[self.pool.anchor_camera_frame], caches=self.rolling, write_cache=True,
                      cur_cache_chunk_ids=[-1])
        return frame

    def camera_info(self):
        # PRoPE camera of the anchor and of every generated frame so far; each slot depends only on its own pose
        intr = self.intr if len(self.intr) else self.clean_intr  # before the first chunk only the anchor slot is read
        extr = self.extr if len(self.extr) else self.clean_extr
        return self.camera_unit.process(
            pipe=None, use_prope=True, h=LAT_H // 2, w=LAT_W // 2, dtype=self.dtype, device=self.device,
            first_frame_count=1, mosaic_frame_count=0,
            clean_latent_indices_prope_intrinsic=torch.from_numpy(self.clean_intr),
            clean_latent_indices_prope_extrinsic=torch.from_numpy(self.clean_extr),
            noisy_latent_indices_prope_intrinsic=torch.from_numpy(intr),
            noisy_latent_indices_prope_extrinsic=torch.from_numpy(extr),
            trans_scale=self.dit.trans_scale)["camera_info"]

    def step(self, actions, poses):
        # causal_rollout._run_causal_kv_rollout, one iteration of the chunk loop (standard profile)
        i, cs, device, dtype, tiled = self.chunk, self.cs, self.device, self.dtype, self.module.vae_decode_tiled
        c2w = poses.astype(np.float64)
        c2w[:, :3, 3] *= METRES_PER_UNIT
        self.extr = np.concatenate([self.extr, np.linalg.inv(c2w).astype(np.float32)])
        self.intr = np.concatenate([self.intr, np.repeat(self.K[None], len(poses), axis=0)])
        camera_info = self.camera_info()
        rgb_start, rgb_end = i * cs * 4, (i + 1) * cs * 4
        chunk_extr = self.extr[rgb_start:rgb_end]

        anchor_position, anchor_frame = self.rolling[0]["positions"][0], self.rolling[0]["frames"][0]
        noisy = range(1 + i * cs, 1 + (i + 1) * cs)
        cur_positions = [self.pool.position_for_noisy_index(k) for k in noisy]
        cur_frames = [self.pool.camera_frame_for_noisy_index(k) for k in noisy]

        # Patch Memory: warp the registered frames into this chunk's views
        query_anchor = self.clean_extr[-1:] if self.published == 0 else self.extr[self.published - 1:self.published]
        query = np.concatenate([np.repeat(query_anchor, 4, axis=0), self.extr[self.published:rgb_end]])
        query = self.handler.align_w2c_trajectory(query[3:])[1:]
        source = self.memory[0].clone()
        queried = self.handler.query_hits_mode_new(
            device, query[rgb_start - self.published:], source, w2c=None, depths=None, **self.query_kwargs,
            memory_K=self.mem._registered_memory_K_for_query(self.handler, source, context="[matrix_game35]"),
            query_K=self.intr[rgb_start:rgb_end], return_candidate_frame_ids=False)
        mosaic = queried.unsqueeze(0).to(device=device, dtype=dtype)

        selected = self.pool.select_for_chunk(i, chunk_extr, exclude_positions={anchor_position},
                                              exclude_camera_frames={anchor_frame})
        context_cache = None
        if selected:
            context_cache = self.init_caches(len(self.dit.blocks))
            self.model_fn(self.dit, latents_chunk=torch.cat([e["latent"].to(device=device, dtype=dtype) for e in selected], dim=2),
                          timestep_frames=torch.zeros(len(selected), device=device, dtype=dtype), context=self.context,
                          camera_info=camera_info, cur_positions=[e["position"] for e in selected],
                          cur_frames=[e["camera_frame"] for e in selected], caches=context_cache, write_cache=True,
                          cur_cache_chunk_ids=[i] * len(selected))
        # read cache [C_i | rolling]; built block by block, releasing the rolling cache as it goes, so that the
        # ~14 GB KV window never exists twice (the official loop holds both copies; values are identical)
        cache = []
        for b in range(len(self.rolling)):
            cache += self.roll._causal_kv_concat_caches(context_cache and context_cache[b:b + 1], self.rolling[b:b + 1])
            self.rolling[b] = None
        del context_cache

        def predict(latents, timesteps, write):
            return self.model_fn(self.dit, latents_chunk=latents, timestep_frames=timesteps, context=self.context,
                                 camera_info=camera_info, cur_positions=cur_positions, cur_frames=cur_frames, caches=cache,
                                 mosaic_latent=mosaic, mosaic_positions=cur_positions, mosaic_frames=cur_frames,
                                 cache_positions=cache[0]["positions"], cache_frames=cache[0]["frames"],
                                 cache_read_chunk_id=i, write_cache=write)

        scheduler = self.pipe.scheduler
        latents = torch.randn(1, self.anchor.shape[1], cs, LAT_H, LAT_W,
                              generator=torch.Generator().manual_seed(self.seed + i)).to(device=device, dtype=dtype)
        renoise = torch.Generator().manual_seed(self.seed + i + 50000)
        steps = scheduler.timesteps
        for j, t in enumerate(steps):
            negative, positive = predict(latents, torch.cat([torch.zeros(cs, device=device, dtype=dtype),
                                                             torch.full((cs,), float(t), device=device, dtype=dtype)]),
                                         False).chunk(2, dim=0)
            v = negative + self.cfg_scale * (positive - negative)
            if j < len(steps) - 1:
                noise = torch.randn(latents.shape, generator=renoise).to(device=device, dtype=dtype)
                latents = self.roll._causal_dmd_validation_transition(scheduler, v, t, latents,
                                                                     next_timestep=steps[j + 1], renoise=noise)
            else:
                latents = self.roll._causal_dmd_validation_transition(scheduler, v, t, latents)
        predict(latents, torch.zeros(2 * cs, device=device, dtype=dtype), True)  # cache fill
        # new rolling cache = trim(old rolling + this chunk) = trim(cache without C_i), again block by block
        keep = range(len(selected), len(cache[0]["frames"]))
        for b in range(len(cache)):
            block = self.roll._causal_kv_slice_cache_frames(cache[b:b + 1], keep, context="[matrix_game35]")
            cache[b] = None
            self.rolling[b] = self.roll._causal_kv_trim_rolling_window(
                block, frames_per_chunk=cs, window_chunks=self.ccc, fixed_initial_anchor=False)[0]
        del cache, mosaic

        frames = self.mem._decode_generated_chunk_from_prefix_latents(
            self.pipe, torch.cat([self.last_latent.cpu(), latents.cpu()], dim=2), noisy_start=0, noisy_count=cs,
            device=device, tiled=tiled)
        self.last_latent = latents[:, :, -1:]
        self.pool.add_generated_chunk(pipe=self.pipe, generated_frames=frames, chunk_idx=i, frames_per_chunk=cs,
                                      rgb_start=rgb_start, full_noisy_extr=self.extr, full_noisy_intr=self.intr,
                                      device=device, tiled=tiled)
        self.handler.register_source_sequence(device, frames, extrinsics=self.extr[rgb_start:rgb_end],
                                              intrinsics=self.intr[rgb_start:rgb_end], depths=None,
                                              force_using_input_extrinics=True)
        self.memory = torch.cat([self.memory, self.vio._encode_frames_per_frame(self.pipe, frames, device, tiled=tiled)], dim=2)
        self.published = rgb_end
        self.chunk += 1
        return frames
