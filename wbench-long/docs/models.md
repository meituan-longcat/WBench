# Installing the Evaluated Models

WBench-Long does not vendor model code. Every adapter in `src/models/<name>.py` imports the official
repository from `third_party/<repo>` and reads weights from `weights/<dir>` (paths relative to the repository
root), and its docstring lists the settings it uses and every deviation from the official inference.

For each model:

1. clone the official repository into `third_party/` at the commit below (`git clone <url> third_party/<dir>` then
   `git -C third_party/<dir> checkout <commit>`) and apply the patch if one is listed;
2. create the model's own environment as its README describes, then add `numpy` and `pillow` and make `ffmpeg`
   available (`generate.py` writes videos through it);
3. download the weights as its README describes into the listed directory;
4. run `python generate.py --model <name>` from the repository root inside that environment.

Commits marked "not recorded" were evaluated from a snapshot without git metadata; use the latest commit and
check the adapter's docstring against the repository.

## Action-Conditioned Models

| Adapter | Model | Repository (`third_party/`) | Commit | Weights (`weights/`) |
|---|---|---|---|---|
| `worldplay2` | WorldPlay2-Fast | [WorldPlay2/WorldPlay2](https://github.com/WorldPlay2/WorldPlay2) → `WorldPlay2` | `c5d83e3209` | `WorldPlay2/WorldPlay2-Fast`, `WorldPlay2/Wan2.2-I2V-A14B` |
| `zing` | Zing-0.5 | [seedleap/zing-world-model](https://github.com/seedleap/zing-world-model) → `zing-world-model` | `11212da06f` | `zing-0.5/{pretrained,generator/model.pt}` |
| `helix_world` | HelixWorld Preview | [NoizAI/HelixWorld](https://github.com/NoizAI/HelixWorld) → `HelixWorld` | `0755c7ab7d` | `HelixWorld-preview` ([NoizAI/HelixWorld-preview](https://huggingface.co/NoizAI/HelixWorld-preview)), `gemma-3-12b-it-qat-q4_0-unquantized` ([google](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized)) |
| `abot_world` | ABot-World-0 | [amap-cvlab/ABot-World](https://github.com/amap-cvlab/ABot-World) → `ABot-World` | not recorded | the repository's `checkpoints/` (we link it to `weights/`), with `ABot-World-0-5B-LF` |
| `matrix_game2` | Matrix-Game 2.0 | `Matrix-Game-2/` of [SkyworkAI/Matrix-Game](https://github.com/SkyworkAI/Matrix-Game) → `Matrix-Game-2` | `756776d516` | `Matrix-Game-2.0` ([Skywork/Matrix-Game-2.0](https://huggingface.co/Skywork/Matrix-Game-2.0)) |
| `waypoint` | Waypoint-1.5-1B | [Wayfarer-Labs/world_engine](https://github.com/Wayfarer-Labs/world_engine) → `world_engine`, installed with `pip install -e` | `68b316390d` | `Waypoint-1.5-1B`, `taehv1_5` |

`waypoint`: world_engine pins torch 2.11. With an older torch, apply `patches/world_engine_torch28.patch`
(`git -C third_party/world_engine apply ../../patches/world_engine_torch28.patch`), which drops an argument that
only affects the backward pass.

## Pose-Conditioned Models

| Adapter | Model | Repository (`third_party/`) | Commit | Weights (`weights/`) |
|---|---|---|---|---|
| `worldcrafter` | WorldCrafter-Fast | [TencentARC/WorldCrafter](https://github.com/TencentARC/WorldCrafter) → `WorldCrafter` | `12b9c217fa` | `WorldCrafter-Fast` |
| `alayaworld` | AlayaWorld | [AlayaLab/AlayaWorld](https://github.com/AlayaLab/AlayaWorld) → `AlayaWorld`, and [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) → `depth-anything-3` | `7e7dcfe5b8` | `AlayaWorld/merged_infer.safetensors`, `gemma-3-12b-it-qat-q4_0-unquantized`, `DA3NESTED-GIANT-LARGE-1.1` ([depth-anything](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1)) |
| `evoke_turbo` | Alaya-EVOKE-Turbo | [AlayaLab/Evoke](https://github.com/AlayaLab/Evoke) → `Evoke` | `1d271be451` | the repository's `models/{evoke-base,evoke-turbo,ViGeo1.1,DA3}` ([AlayaLab/Evoke-Turbo](https://huggingface.co/AlayaLab/Evoke-Turbo)) |
| `lyra2` | Lyra 2.0 | `Lyra-2/` of [nv-tlabs/lyra](https://github.com/nv-tlabs/lyra) → `lyra`, with submodules | `9fffc9adc3` | the repository's `Lyra-2/checkpoints` ([nvidia/Lyra-2.0](https://huggingface.co/nvidia/Lyra-2.0)), MoGe and DA3 as its README describes |
| `matrix_game35` | Matrix-Game 3.5 | [Riemann-Dynamics/Matrix-Game-3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5) → `Matrix-Game-3.5` | `fbf7def069` | `Matrix-Game-3.5-Distilled/first-person.safetensors`, `Matrix-Game-3.0` (Wan2.2-TI2V-5B T5, VAE and tokenizer), `DA3NESTED-GIANT-LARGE-1.1` |
| `echo_wm` | Echo-WM Flash Preview | `echo_wm/` of [jd-opensource/JoyAI-Echo](https://github.com/jd-opensource/JoyAI-Echo) → `JoyAI-Echo` | `a08f127457` | `Echo-WM/echo-wm-flash.safetensors`, `gemma-3-12b-it-qat-q4_0-unquantized` |
| `lingbot_world2` | LingBot-World 2.0 1.3B | [Robbyant/lingbot-world-v2](https://github.com/Robbyant/lingbot-world-v2) → `lingbot-world-v2` | not recorded | `lingbot-world-v2-1.3b-causal-fast` ([robbyant](https://huggingface.co/robbyant/lingbot-world-v2-1.3b-causal-fast)), and the T5, VAE and tokenizer of `lingbot-world-v2-14b-causal-fast` |
| `lingbot_world2_14b` | LingBot-World 2.0 14B | as above | not recorded | `lingbot-world-v2-14b-causal-fast` ([robbyant](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast)) |
| `sana_wm` | SANA-WM streaming | [NVlabs/Sana](https://github.com/NVlabs/Sana) → `Sana` | not recorded | `SANA-WM_streaming` ([Efficient-Large-Model](https://huggingface.co/Efficient-Large-Model/SANA-WM_streaming)), `gemma-2-2b-it` ([google](https://huggingface.co/google/gemma-2-2b-it)) |
| `dreamx_world` | DreamX-World-5B | [AMAP-ML/DreamX-World](https://github.com/AMAP-ML/DreamX-World) → `DreamX-World` | `a1f4c6e5e4` | `DreamX-World-5B` ([GD-ML](https://huggingface.co/GD-ML/DreamX-World-5B)) with Wan2.2-TI2V-5B in `DreamX-World-5B/Wan2.2-TI2V-5B` |
| `solarwm` | SolarWM-5B Stage2 | [Junchao-cs/SolarWM](https://github.com/Junchao-cs/SolarWM) → `SolarWM` | `96b92a082a` | `SolarWM-Wan2.2-5B` ([junchaoh-cs](https://huggingface.co/junchaoh-cs/SolarWM-Wan2.2-5B)) |

`lyra2`: apply `patches/lyra2_depth_anything_3.patch` to the Depth Anything 3 submodule
(`git -C third_party/lyra/Lyra-2/lyra_2/_src/inference/depth_anything_3 apply ../../../../../../../patches/lyra2_depth_anything_3.patch`).
It redoes a degenerate pose alignment in float64 instead of failing, and skips the sky alignment of a frame
without sky, so long sessions far from the start do not crash.

## Baseline

`static` repeats the input image for the whole session and needs no external code.

## Two GPUs

`worldplay2` keeps its two 14B experts on `cuda:0` and `cuda:1`; run it with two visible GPUs. All other models
run on one 80 GB GPU.
