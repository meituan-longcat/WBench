"""AlayaWorld (AlayaLab/AlayaWorld, arXiv 2607.06291), the da3 release (merged_infer.safetensors) in bf16.

Pose-conditioned at 960x544, 24 fps, with the released configs/infer.yaml unchanged: chunks of
4 latents (32 frames, 1.33 s) denoised in 4 uniform steps without CFG, conditioned on a sink
latent, a 16-latent history window (compressed by the history encoder), the last latent as
nearby context, per-latent camera actions (AdaLN, relative pose between consecutive latents)
and the spatial memory: every generated frame is stored with its Depth-Anything-3
(DA3NESTED-GIANT-LARGE-1.1) depth at its commanded pose, and the frames that best cover the
chunk's last view are forward-warped into the chunk's views.

The chunk loop is the release's own streaming form, reactor/alayaworld.py (the interactive
demo): the image is replicated to seed the history, every turn writes the poses of its 32
frames into the trajectory, runs FlashAlayaPipeline.generate/finalize, bounds the spatial bank
at 320 frames (160 recent plus 160 keyframes over the older trajectory, its
compact_rollout_cache) and decodes the chunk with 6 history latents of left context. RoPE
positions are local to the window and the bank is bounded, so a session has no length limit.

Poses enter as OpenCV camera-to-world matrices, the release's convention; the history window
holds the identity pose. Translations are scaled by UNITS: the release walks at 1.905
units/s, the step of its bundled cases and the full-scale forward speed of the demo, and a
canonical unit is a second of walking. Intrinsics come from the case hfov.

Deviations from the release:
  * the full-VAE bank decode, the repository's own attention selection and torch.compile
    "reduce-overhead" of configs/infer.yaml and inference/run.py instead of the demo's TAEHV bank
    decode, FlashAttention 4 and compile "default"; dynamo's recompile limit is raised (see
    __init__) and the allocator keeps its default segments (with run.sh's expandable segments
    the first streamed run failed inside the CUDA-graph pool; not isolated further);
  * the trajectory ends at the chunk being generated; the demo extends each turn's constant
    velocity seven frames past it, poses the model never reads;
  * no rebuild after 512 turns, which the demo does only to bound its camera tensor;
  * the rollout seed is the case seed, not the demo's 1234.
"""
import os
import sys

import numpy as np
import torch
from torchvision.io import read_image

from .base import WorldModel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.path.join(ROOT, "third_party", "AlayaWorld")
CKPT = os.path.join(ROOT, "weights", "AlayaWorld", "merged_infer.safetensors")
GEMMA = os.path.join(ROOT, "weights", "gemma-3-12b-it-qat-q4_0-unquantized")
DA3_REPO = os.path.join(ROOT, "third_party", "depth-anything-3")
DA3 = os.path.join(ROOT, "weights", "DA3NESTED-GIANT-LARGE-1.1")
HEIGHT, WIDTH = 544, 960
UNITS = 0.079375 * 24  # release translation per canonical unit (1.905 units/s walking)
BANK, RECENT = 320, 160  # reactor/alayaworld.yaml memory.max_spatial_frames / recent_spatial_frames
OVERLAP = 6  # reactor/alayaworld.yaml decode.overlap_latents


class Model(WorldModel):
    control = "pose"
    fps = 24
    chunk_frames = 32
    action_frames = 8  # one action per latent
    max_frames = None

    def __init__(self):
        sys.path.insert(0, CODE)
        from alaya.config.loader import load_config
        from alaya.inference.pipeline import FlashAlayaPipeline
        from alaya.inference.rollout_utils import _fit_image_to, build_engine
        from inference.da3_patch import apply_da3_robust_scale

        cfg = load_config(os.path.join(CODE, "configs", "infer.yaml"))
        cfg.paths.model, cfg.paths.gemma = CKPT, GEMMA
        cfg.paths.da3_repo, cfg.paths.da3_model, cfg.paths.da3_cache = DA3_REPO, DA3, None
        self.cfg = cfg
        self.fit = _fit_image_to
        self.engine = build_engine(cfg, compile_mode="reduce-overhead", compile_aux=False, bank_taehv=False,
                                   verbose=True)
        # each block's masked-attention frame is compiled per block index and per spatial-coverage branch;
        # build_engine's limit of 64 sends the second branch to eager flex attention, which needs 6 GB a call
        torch._dynamo.config.cache_size_limit = 512
        torch._dynamo.config.accumulated_cache_size_limit = 4096
        apply_da3_robust_scale()
        mode = next(iter(cfg.validation.modes.values()))
        self.K = int(mode.layout.output_latent_frames)
        self.cond_end = int(mode.layout.condition_latent_frames)
        self.pipe = FlashAlayaPipeline(
            self.engine, control_modes=list(mode.control), use_memory=bool(mode.use_memory),
            action_cfg_scale=float(mode.action_cfg_scale), flex_attn=True, seed=0, ttc=False)
        self.stride = int(cfg.sample.temporal_stride)
        # latents of one rollout of a single chunk (plan_rollout with rounds=1)
        self.needed = int(cfg.layout.sink_latent_frames) + int(cfg.layout.history_latent_frames) + self.K + 1
        self.cache = None

    def reset(self, image, prompt, hfov, seed):
        self.cache = None
        torch.cuda.empty_cache()
        img = self.fit(read_image(image)[:3].float() / 127.5 - 1.0, (HEIGHT, WIDTH))
        pixels = (self.needed - 1) * self.stride + 1
        f = 0.5 / np.tan(np.deg2rad(hfov) / 2)  # focal length / width
        intrinsic = torch.tensor([[f, 0, 0.5], [0, f * WIDTH / HEIGHT, 0.5], [0, 0, 1]], dtype=torch.float32)
        metadata = {"cam_c2w": torch.eye(4).repeat(pixels, 1, 1), "intrinsic": intrinsic, "has_camera": True}
        self.pipe.seed = seed
        self.cache = self.pipe.initialize_cache(img[None].expand(pixels, -1, -1, -1).contiguous(), prompt, metadata,
                                                rounds=1, K=self.K, cond_end=self.cond_end, needed_latents=self.needed)
        # session frame 0 is the last history frame, the last frame of latent target_base_start - 1
        self.origin = (self.cache.target_base_start - 1) * self.stride
        self.chunk = 0
        return ((img.permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).numpy()

    def step(self, actions, poses):
        c, i = self.cache, self.chunk
        c2w = poses.copy()
        c2w[:, :3, 3] *= UNITS
        cam = c.metadata["cam_c2w"][: self.origin + 1 + i * self.chunk_frames]
        c.metadata["cam_c2w"] = torch.cat([cam, torch.from_numpy(c2w).float()])
        history = c.history
        pred = self.pipe.generate(i, c)
        self.pipe.finalize(i, c, pred)
        self.compact()
        # reactor/alayaworld.py _decode_new_frames
        latent = torch.cat([history[:, :, -OVERLAP:], pred.to(history.dtype)], dim=2)
        frames = self.engine.decode_latent_to_video_frames(latent)[(OVERLAP - 1) * self.stride + 1:]
        self.chunk += 1
        return frames.numpy()

    def compact(self):
        # reactor/alayaworld_utils.py compact_rollout_cache
        c, bank = self.cache, self.cache.spatial_bank
        c.preds[:] = c.preds[-1:]
        total = len(bank.frame_indices)
        if total <= BANK:
            return
        old = total - RECENT
        keep = [k * (old - 1) // (BANK - RECENT - 1) for k in range(BANK - RECENT)] + list(range(old, total))
        bank.pixels = [bank.pixels[k] for k in keep]
        bank.frame_indices = [bank.frame_indices[k] for k in keep]
        bank.depths = [bank.depths[k] for k in keep]
        bank.world_points = {new: bank.world_points[k] for new, k in enumerate(keep) if k in bank.world_points}
