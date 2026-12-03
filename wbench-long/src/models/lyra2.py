"""Lyra 2.0 (nvidia/Lyra-2.0, nv-tlabs/lyra Lyra-2, arXiv 2604.13036), the 14B Wan2.1-I2V camera model in bf16
with the released 4-step DMD distillation LoRA.

Settings of lyra2_custom_traj_inference.py --experiment lyra2 --use_dmd at its defaults: 480x832, 16 fps,
chunks of 20 latents (80 frames) denoised in the DMD schedule [1000, 750, 500, 250] without CFG
(dmd_distillation.safetensors at weight 1), a FramePack history of 25 latents (20 temporal plus 5 spatial
latents retrieved from the 3D cache by coverage of the chunk's last view), the buffer frame forward-warped into
all 80 target views, Pluecker rays per latent, and DA3 (DA3NESTED-GIANT-LARGE-1.1) depth of every 8th of the
last 80 frames added to the cache after each chunk. MOGE_SCALE is the script's --use_moge_scale (its default),
which aligns the first frame's DA3 depth to MoGe (Ruicheng/moge-vitl, read through the link Ruicheng/moge-vitl
in the repository to weights/moge-vitl/model.pt, as DA3 is through depth-anything/).

Pose-conditioned: every frame of a chunk takes its commanded pose as an OpenCV world-to-camera matrix (the
release's convention; frame 0, the image, is the identity) and pinhole intrinsics from the case hfov at the
image's size, rescaled to 832x480 as load_trajectory does; the image itself is resized to 832x480 without
crop, as the script does (16:9 images are squeezed slightly). The release's poses are in the units of the
first frame's depth, here DA3's depth at MoGe's metric scale, so a release unit is a metre; its training trajectories are ViPE
metric reconstructions and its GUI flies at 1 unit/s, so 1 canonical unit (1 s of walking) is 1 m (UNITS = 1).
Translations then get the script's default --pose_scale 1.1.

One step is one iteration of run_lyra2_sample's chunk loop, Lyra2InferencePipeline.autoregressive_step, which
reads only the 80 poses of its chunk; chunk 0 returns frames 1-80, so lead_frames = 0. The prompt is the one
caption of every chunk (the script's --prompt). The session seed is the script's --seed: it seeds the global
generators before the first frame's depth and the per-chunk noise (seed + chunk index).

Deviations from the released inference:
  * the UMT5 encoder is built when the model loads, before any seed is set; the script builds it at its first
    prompt, after seeding, so only the first image of its batch draws differently (its later images match);
  * the depth cache is also updated after what turns out to be the last chunk (the stream cannot know it is
    the last); nothing reads that update;
  * the T5 encoder waits on the CPU between prompts (the script's --offload_when_prompt), which frees 11 GB;
  * a cache window whose Sim(3) alignment of DA3's poses to the commanded ones is degenerate (a camera that only
    turns, tens of metres from the segment's first pose, where float32 rounds away the offsets the release adds to
    break the degeneracy) is aligned again in float64 instead of failing the session (vendored api.py); every
    window the release aligns keeps its scale;
  * torch 2.8 / flash-attn 2.8.1 under Python 3.12 instead of the pinned torch 2.7.1 / flash-attn 2.6.3 under
    3.10; the ViPE extension (not used by this path) and tensorstore are not installed.
The length is bounded by GPU memory: the release keeps every generated frame on the GPU and builds the Pluecker
rays of the whole timeline (one per latent, float32, full resolution) before picking the latents it conditions
on. On an 80 GB GPU the peak of a chunk grows by 0.38 GiB per chunk, and by 0.74 GiB once the rays dominate
(about 110 s), plus about 4 GiB in chunks that warp views retrieved from the cache; a 600 s session ran out of
memory in its 33rd chunk (frames 2561-2640, peak 75.9 GiB). max_frames stops at 30 chunks (150 s, peak 73.7 GiB).
"""
import gc
import os
import sys
from argparse import Namespace

import cv2
import numpy as np
import torch

from .base import WorldModel

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # as the README's inference commands
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.join(PROJECT, "third_party", "lyra", "Lyra-2")  # checkpoints/ links to weights/Lyra-2.0/checkpoints
HEIGHT, WIDTH = 480, 832
CHUNK = 80          # new frames per autoregressive step (20 latents)
MOGE_SCALE = True   # --use_moge_scale (the script's default)
UNITS = 1.0         # release pose units (metres of MoGe-scaled depth) per canonical unit
POSE_SCALE = 1.1    # --pose_scale default of lyra2_custom_traj_inference
# lyra2_custom_traj_inference argument defaults with --experiment lyra2 --use_dmd --offload_when_prompt, as far
# as Lyra2InferencePipeline reads them
ARGS = dict(experiment="lyra2", guidance=5.0, shift=5.0, num_sampling_step=35, use_dmd_scheduler=True, offload=False,
            depth_backend="da3", da3_model_name="depth-anything/DA3NESTED-GIANT-LARGE-1.1", da3_model_path_custom=None,
            da3_frame_interval=8, da3_max_history_frames=10, da3_include_ar_chunk_last_frames=False,
            da3_use_predicted_pose=False, da3_predicted_pose_continuation=False, num_retrieval_views=1,
            disable_cache_update=False, multiview_ids=None, offload_da3_diffusion=False)


class Model(WorldModel):
    control = "pose"
    fps = 16
    chunk_frames = CHUNK
    action_frames = 1  # every frame's pose is warped to and enters the Pluecker rays
    lead_frames = 0
    max_frames = 1 + CHUNK * 30  # GPU memory on 80 GB, see above

    def __init__(self):
        os.chdir(ROOT)  # the release resolves checkpoints/ and its tokenizers relative to the repository
        sys.path.insert(0, ROOT)
        from lyra_2._ext.imaginaire.utils import misc
        from lyra_2._src.inference import get_t5_emb
        from lyra_2._src.inference.depth_utils import load_da3_model, load_moge_model, moge_infer_depth_intrinsics
        from lyra_2._src.inference.lyra2_ar_inference import Lyra2InferencePipeline, safe_to
        # importing the script also sets its global torch state (cuDNN off)
        from lyra_2._src.inference.lyra2_custom_traj_inference import DMD_LORA_PATH, DMD_LORA_WEIGHT
        from lyra_2._src.inference.lyra2_zoomgs_inference import _da3_infer_depth_intrinsics_single
        from lyra_2._src.utils.model_loader import load_model_from_checkpoint

        torch.set_grad_enabled(False)
        self.misc, self.safe_to, self.pipeline_cls = misc, safe_to, Lyra2InferencePipeline
        self.t5_emb, self.da3_depth, self.moge_depth = (get_t5_emb.get_umt5_embedding_offloaded,
                                                        _da3_infer_depth_intrinsics_single, moge_infer_depth_intrinsics)
        self.args = Namespace(seed=0, **ARGS)

        # the script's model setup with the DMD LoRA
        model, _ = load_model_from_checkpoint(
            config_file="lyra_2/_src/configs/config.py", experiment_name="lyra2", checkpoint_path="checkpoints/model",
            enable_fsdp=False, instantiate_ema=False, load_ema_to_reg=False,
            experiment_opts=["model.config.use_mp_policy_fsdp=False", "model.config.keep_original_net_dtype=False",
                             "model.config.net.postpone_checkpoint=True"])
        model.set_weights_and_activate_adapters([model.load_lora_weights(DMD_LORA_PATH)], [DMD_LORA_WEIGHT])
        model.net.enable_selective_checkpoint(model.net.sac_config, model.net.blocks)
        self.device, self.dtype = model.tensor_kwargs["device"], model.tensor_kwargs["dtype"]
        model.net = model.net.to(device=self.device, dtype=self.dtype)
        self.model = model.eval()
        negative = torch.load("checkpoints/text_encoder/negative_prompt.pt", map_location="cpu", weights_only=False)
        self.neg_t5 = misc.to(negative["t5_text_embeddings"], **model.tensor_kwargs)
        self.da3 = load_da3_model(da3_model_name=self.args.da3_model_name, da3_model_path_custom=None,
                                  device=self.device).eval()
        if MOGE_SCALE:
            self.moge = load_moge_model(self.device).eval()
        self.t5 = get_t5_emb._t5_offloaded = get_t5_emb.UMT5EncoderModel(device="cpu", load_on_cpu=True)
        self.pipeline = None

    def frames(self, video):
        """(1, 3, T, H, W) in [-1, 1] to (T, H, W, 3) uint8, as the script writes its video."""
        video = (video[0].float().cpu().clamp(-1, 1) * 0.5 + 0.5).clamp(0, 1)
        return (video.permute(1, 2, 3, 0).numpy() * 255).astype(np.uint8)

    def set_prompt(self, prompt):
        """As the release's per-chunk captions: each chunk is denoised against the text passed to it, uncached."""
        if self.pipeline is None:  # at reset the GPU is free: T5 visits it
            self.text = self.t5_emb(prompt, device=self.device).to(dtype=self.dtype)
        else:  # mid-session the history fills the GPU: T5 stays on the CPU
            self.text = self.t5(prompt, device="cpu").to(self.device, self.dtype)
            self.pipeline.base_t5_text_embeddings = self.text

    def reset(self, image, prompt, hfov, seed):
        self.pipeline = None  # free the last session's history before the depth models run
        gc.collect()
        torch.cuda.empty_cache()
        self.args.seed = seed
        self.misc.set_random_seed(seed=seed, by_rank=True)
        rgb = torch.from_numpy(cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB))

        # first-frame depth: DA3, with MOGE_SCALE aligned to MoGe scale by least squares on inverse depth
        image_chw01, depth, _, mask = self.da3_depth(self.da3, rgb, (HEIGHT, WIDTH))
        if MOGE_SCALE:
            self.moge.to(self.device)
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
                _, moge_depth, _, moge_mask = self.moge_depth(self.moge, rgb, depth_pred_hw=(HEIGHT, WIDTH),
                                                              target_hw=(HEIGHT, WIDTH))
            valid = (mask.to(moge_mask.device) > 0.5) & (moge_mask > 0.5)
            inv_da3 = 1.0 / (depth.to(moge_depth.device)[valid] + 1e-6)
            inv_moge = 1.0 / (moge_depth[valid] + 1e-6)
            depth = depth / ((inv_da3 * inv_moge).sum() / (inv_da3 * inv_da3).sum()).to(depth.device)
            self.moge.cpu()
            del moge_depth, moge_mask, valid, inv_da3, inv_moge
            torch.cuda.empty_cache()
            gc.collect()

        self.set_prompt(prompt)
        h0, w0 = rgb.shape[:2]
        f = w0 / (2 * np.tan(np.deg2rad(hfov) / 2))
        self.K = torch.tensor([[f * WIDTH / w0, 0, WIDTH / 2], [0, f * HEIGHT / h0, HEIGHT / 2], [0, 0, 1]],
                              dtype=torch.float32, device=self.device)
        batch = {
            "video": (image_chw01.to(device=self.device) * 2.0 - 1.0).unsqueeze(2),
            "t5_text_embeddings": self.text,
            "neg_t5_text_embeddings": self.neg_t5,
            "fps": torch.tensor([self.fps], dtype=torch.int32, device=self.device),
            "padding_mask": torch.zeros((1, 1, HEIGHT, WIDTH), dtype=self.dtype, device=self.device),
            "is_preprocessed": torch.tensor([True], dtype=torch.bool, device=self.device),
            "camera_w2c": torch.eye(4, device=self.device)[None, None],
            "intrinsics": self.K[None, None],
            "depth": depth[None, None].to(device=self.device),
        }
        batch = self.safe_to(batch, device=self.device, dtype=self.dtype,
                             skip_keys={"camera_w2c", "intrinsics", "depth", "t5_chunk_keys", "sample_frame_indices"})
        self.neg = batch["neg_t5_text_embeddings"]

        # run_lyra2_sample up to its chunk loop
        self.model._normalize_video_databatch_inplace(batch)
        self.pipeline = self.pipeline_cls(
            model=self.model, args=self.args, first_frame=batch["video"][:, :, :1], first_depth=batch["depth"][:, 0],
            first_cam_w2c=batch["camera_w2c"][:, 0], first_intrinsics=batch["intrinsics"][:, 0], da3_model=self.da3,
            cp_group=None, base_t5_text_embeddings=batch["t5_text_embeddings"],
            base_neg_t5_text_embeddings=batch["neg_t5_text_embeddings"], padding_mask=batch["padding_mask"],
            fps=batch["fps"], vipe_input_dump_dir=None, vipe_input_dump_prefix=None, multiview_data=None)
        p = self.pipeline
        return self.frames(p.history_frames[:, :, p.start_index:p.start_index + 1])[0]

    def step(self, actions, poses):
        c2w = poses.copy()
        c2w[:, :3, 3] *= UNITS
        w2c = torch.from_numpy(np.linalg.inv(c2w).astype(np.float32))  # load_trajectory: float32, then pose_scale
        w2c[:, :3, 3] *= POSE_SCALE
        # the release resets the peak memory statistics before each VAE decode only to log the decoder's own peak;
        # skipping that reset keeps the session peak generate.py records
        reset, torch.cuda.reset_peak_memory_stats = torch.cuda.reset_peak_memory_stats, lambda *args, **kwargs: None
        try:
            self.pipeline.autoregressive_step(
                cam_w2c_chunk=w2c[None].to(self.device), intrinsics_chunk=self.K.expand(1, len(poses), 3, 3),
                t5_text_embeddings=self.text, neg_t5_text_embeddings=self.neg)
        finally:
            torch.cuda.reset_peak_memory_stats = reset
        return self.frames(self.pipeline.history_frames[:, :, -CHUNK:])
