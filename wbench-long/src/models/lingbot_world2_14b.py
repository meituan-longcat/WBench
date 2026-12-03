"""LingBot-World 2.0 14B causal fast (robbyant/lingbot-world-v2-14b-causal-fast) on one GPU in bf16.

Same pipeline as the 1.3B adapter (lingbot_world2.py): 832x480, 16 fps, chunks of
4 latents (16 frames) denoised in 4 steps against a KV cache of 18 latents with
6 sink latents, lead_frames = 4, Pluecker pose conditioning with the same
STEP_SCALE. The 14B config differs only in its sizes and flow shift (10 instead
of 5). The DiT uses the same absolute RoPE over 1024 latents, so a session is
again limited to 1 + 4 * 1023 frames (4 min 16 s).

Deviation from the release: the official command shards the model over 8 GPUs
(FSDP + Ulysses). Here the FP32 checkpoint is cast to bf16 at load (as the
release's own loader does) and runs on a single GPU; T5 visits the GPU only to
encode the prompt.
"""
import os

from . import lingbot_world2


class Model(lingbot_world2.Model):
    task = "i2v-A14B"
    ckpt = os.path.join(lingbot_world2.PROJECT, "weights", "lingbot-world-v2-14b-causal-fast")
