<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/longcat-combine-dark.svg">
    <img src="assets/longcat-combine.svg" width="250">
  </picture>
</div>

<div align="center">
  <h1>WBench-Long: Benchmarking Interactive World Models<br>from Minute to Hour</h1>
</div>

<div align="center">

[![Homepage](https://img.shields.io/badge/Homepage-blue?style=for-the-badge&logo=google-chrome&logoColor=white)](https://meituan-longcat.github.io/WBench/long/)
[![Paper](https://img.shields.io/badge/Paper-red?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.05396)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-32CD32?style=for-the-badge&logo=google-chrome&logoColor=white)](https://meituan-longcat.github.io/WBench/long/#leaderboard)
[![Datasets](https://img.shields.io/badge/Datasets-4285F4?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/meituan-longcat/WBench-Long)
[![Weights](https://img.shields.io/badge/Weights-4285F4?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/meituan-longcat/WBench-Long-weights)
[![ModelScope](https://img.shields.io/badge/ModelScope-6B4EFF?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyBmaWxsPSJ3aGl0ZSIgZmlsbC1ydWxlPSJldmVub2RkIiBoZWlnaHQ9IjFlbSIgc3R5bGU9ImZsZXg6bm9uZTtsaW5lLWhlaWdodDoxIiB2aWV3Qm94PSIwIDAgMjQgMjQiIHdpZHRoPSIxZW0iIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+PHRpdGxlPk1vZGVsU2NvcGU8L3RpdGxlPjxwYXRoIGQ9Ik0yLjY2NyA1LjNIOHYyLjY2N0g1LjMzM3YyLjY2NkgyLjY2N1Y4LjQ2N0guNXYyLjE2NmgyLjE2N1YxMy4zSDBWNy45NjdoMi42NjdWNS4zek0yLjY2NyAxMy4zaDIuNjY2djIuNjY3SDh2Mi42NjZIMi42NjdWMTMuM3pNOCAxMC42MzNoMi42NjdWMTMuM0g4di0yLjY2N3pNMTMuMzMzIDEzLjN2Mi42NjdoLTIuNjY2VjEzLjNoMi42NjZ6TTEzLjMzMyAxMy4zdi0yLjY2N0gxNlYxMy4zaC0yLjY2N3oiPjwvcGF0aD48cGF0aCBjbGlwLXJ1bGU9ImV2ZW5vZGQiIGQ9Ik0yMS4zMzMgMTMuM3YtMi42NjdoLTIuNjY2VjcuOTY3SDE2VjUuM2g1LjMzM3YyLjY2N0gyNFYxMy4zaC0yLjY2N3ptMC0yLjY2N0gyMy41VjguNDY3aC0yLjE2N3YyLjE2NnoiPjwvcGF0aD48cGF0aCBkPSJNMjEuMzMzIDEzLjN2NS4zMzNIMTZ2LTIuNjY2aDIuNjY3VjEzLjNoMi42NjZ6Ij48L3BhdGg+PC9zdmc+&logoColor=white)](https://modelscope.cn/datasets/meituan-longcat/WBench-Long)
[![WeChat Group](https://img.shields.io/badge/WeChat_Group-07C160?style=for-the-badge&logo=wechat&logoColor=white)](../wbench/assets/wx_qr.png)

</div>

---

<div align="center">
  <img src="assets/teaser.png" width="90%">
</div>

<p align="center" style="color: grey;">
<b>TL;DR</b> — WBench-Long evaluates interactive world models on first-person navigation sessions from 1 minute to 1 hour.
</p>

## ✨ Contributions

- **840 navigation sessions** in seven duration tiers (1, 3, 5, 10, 20, 40 and 60 minutes) over 120 scenes,
  278 hours of commanded video per model, plus 120 short calibration sessions.
- **Online control**: a model receives an initial image, a prompt and a causal stream of commands, and generates
  the session chunk by chunk without seeing future inputs. Key-conditioned and pose-conditioned models are driven
  by the same script.
- **Scheduled revisits**: return paths use equal-duration inverse actions, so every model is asked to show the same
  views again at the same times, from seconds to an hour apart.
- **15 metrics in 4 dimensions**, computed from the generated videos alone.

| Dimension | Metric | What it measures | Better |
|---|---|---|---|
| Control Fidelity | RRE | Relative rotation error against the commanded rotation (degrees) | lower |
| | RTE | Angle between measured and commanded displacement directions (degrees) | lower |
| | Speed | Absolute log2 error of the speed ratio between adjacent walks | lower |
| | Idle | Unintended rotation per second while the command holds still | lower |
| World Consistency | Revisit Success | Share of planned revisits that clear the departure and validity gates and match the earlier view within DreamSim 0.1 | higher |
| | Revisit Excess | Revisit pass rate minus that of off-view pairs under the same gates, the ranking metric | higher |
| | Closed | Revisit Success that also requires the measured camera to return | higher |
| | Geometry | MEt3R multi-view inconsistency of frames 0.5 s apart while moving | lower |
| | Drift | Probability that a segment drifted from the setting or style of the input image (d3-mini judge) | lower |
| Visual Quality | Quality | Normalized 5-level quality rating of each segment (d3-mini judge) | higher |
| | Degradation | Drop in Quality from the first to the last fifth of a session | lower |
| | Collapse | Share of segments that no longer depict a coherent place | lower |
| Efficiency | Runtime | Computation time per generated second on one H800 GPU | lower |
| | Latency | 95th-percentile chunk time (s) | lower |
| | Memory | Peak GPU memory during generation (GB) | lower |

## 🚀 Quick Start

```bash
git clone https://github.com/meituan-longcat/WBench.git
cd WBench/wbench-long   # every command below runs from this folder

# Dataset: session scripts, first frames and the dev list
pip install huggingface_hub
hf download meituan-longcat/WBench-Long --repo-type dataset --local-dir data/ --exclude "splits/*"

# Download all six evaluators once (19.63 GB)
hf download meituan-longcat/WBench-Long-weights --local-dir weights/

# Evaluation environment: camera motion, revisits and scoring
conda create -n wbl-eval python=3.12 -y && conda activate wbl-eval
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git third_party/depth-anything-3
git -C third_party/depth-anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
pip install --no-deps -e third_party/depth-anything-3

# Judge environment: d3-mini (Quality, Degradation, Collapse, Drift)
conda create -n wbl-judge python=3.12 -y && conda activate wbl-judge
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow "transformers==5.17.0" "accelerate>=1.10" einops "flash-linear-attention==0.5.2"

# MEt3R environment: Geometry (MEt3R pulls in PyTorch3D and FeatUp)
conda create -n wbl-met3r python=3.12 -y && conda activate wbl-met3r
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow
pip install git+https://github.com/mohammadasim98/met3r@ee0e1752898559e1a3e85e2e151d3edeb9b55f73
```

`ffmpeg` must be on the `PATH`, built with CUDA for `tools/judge_sessions.py`, which decodes on the GPU.

### Evaluation Weights

The [evaluation bundle](https://huggingface.co/meituan-longcat/WBench-Long-weights) contains Depth Anything 3
Giant 1.1, DreamSim, DINOv2 ViT-B/14, d3-mini, MASt3R and FeatUp with DINO ViT-S/16. Keep the downloaded
directory structure intact. If you store it elsewhere, pass `--weights /path/to/bundle` to `measure.py`,
`excess.py`, `judge_sessions.py` and `stability_sessions.py`. See [model setup](docs/models.md) for the
world models that generate videos.

The archived judge weights and runtime match [vllm-sr/d3-mini at bd0090d](https://huggingface.co/vllm-sr/d3-mini/tree/bd0090dd758d32ba59ef5c749910a8e87fc4391f).
The [judge manifest](https://huggingface.co/meituan-longcat/WBench-Long-weights/blob/main/d3-mini/MODEL_MANIFEST.json)
identifies `851bf6e` as the revision of its Qwen3.5-4B base model.

## 🎮 Evaluate a Model

Every step skips sessions it has already done, so it can be stopped and rerun, and `--shard i/n` splits a step over
`n` processes (one per GPU). `--split` is `full` (L1 to H, 840 sessions), `dev` (168 sessions, see below), one
tier (`L0` to `L6`, `H`), or a text file of session ids.

**1. Generate.** Run the model over the calibration sessions, the benchmark sessions and, alone on one GPU, the five
timing sessions (in the model's own environment, see [Implement Your Model](#-implement-your-model)):

```bash
python generate.py --model helix_world --split L0
python generate.py --model helix_world --split full --shard 0/8   # ... --shard 7/8 on the other GPUs
python generate.py --model helix_world --split timing.txt --seed 100
```

Sessions go to `work_dirs/<model>/seed<k>/<session_id>/{video.mp4,log.json}`. `log.json` records the compute time
and GPU memory of every chunk, from which the efficiency metrics are taken (`seed100`).

**2. Measure** (evaluation environment). Camera motion from Depth Anything 3 and the return pairs with DreamSim;
`main.py` then measures the model's native turn and walk rates on the L0 sessions (`calibration.json`) and scores
the control and revisits of every session (`full_results.json`); `tools/excess.py` measures the off-view pairs of
Revisit Excess:

```bash
python tools/measure.py --model helix_world --split L0
python tools/measure.py --model helix_world --split full --shard 0/8
python main.py --model helix_world --split full
python tools/excess.py --model helix_world --split full --shard 0/8
```

**3. Judge.** d3-mini rates 10 s segments every 30 s (judge environment), and MEt3R scores moving frame pairs in the
same segments (MEt3R environment, after `main.py`, whose calibration it reads):

```bash
python tools/judge_sessions.py --model helix_world --split full --shard 0/8
python tools/stability_sessions.py --model helix_world --split full --shard 0/8
```

**4. Score** (evaluation environment). `tools/score.py` pools the sessions into the 15 metrics, overall and per
tier, and writes `full_scores.json`:

```bash
python tools/score.py --model helix_world --split full
```

### Dev Split

For daily development, `--split dev` runs 168 sessions (24 per tier, 55.6 hours per model) that keep the tier,
session type, scene category and style proportions of `full`. Model rankings on `dev` keep a Spearman correlation
of at least 0.96 with those on all 840 sessions for every metric. Report final results on `full`.

## 🔌 Implement Your Model

An adapter is a file `src/models/<name>.py` that defines `Model`, a subclass of `WorldModel`
([src/models/base.py](src/models/base.py)):

```python
from src.models.base import WorldModel

class Model(WorldModel):
    control = "pose"     # "pose": follows the commanded camera poses, "keys": the held keys only
    fps = 16             # output frames per second
    chunk_frames = 16    # frames returned by one step()
    action_frames = 16   # frames that share one model input
    lead_frames = 0      # the first step() returns chunk_frames - lead_frames frames
    max_frames = None    # length limit; the session restarts from the last frame when it is reached

    def reset(self, image, prompt, hfov, seed):
        """Start a session from `image`; return frame 0 as (H, W, 3) uint8 RGB."""

    def step(self, actions, poses):
        """actions: the commanded control of each frame of the chunk (src.control.actions.Action);
        poses: (n, 4, 4) commanded camera-to-world poses, OpenCV axes, world = the first camera.
        Return (n, H, W, 3) uint8 RGB."""
```

`step` only ever receives the commands of the chunk being generated. Key-conditioned models map each `Action` to
key levels with `key_levels` and `DutyCycle` from `base.py`. The commands are body-frame velocities of a canonical
walk (1 unit/s) and turn (15°/s), defined in [src/control/actions.py](src/control/actions.py).
[src/models/static.py](src/models/static.py) is the minimal adapter.

The repository includes the adapters of the 17 models evaluated in the paper. They import the official model code
from `third_party/` and weights from `weights/`; [docs/models.md](docs/models.md) lists the repository, commit and
weights of each.

| Action-conditioned | Pose-conditioned |
|---|---|
| `worldplay2` WorldPlay2, `zing` Zing-0.5, `helix_world` HelixWorld, `abot_world` ABot-World-0, `matrix_game2` Matrix-Game 2.0, `waypoint` Waypoint-1.5 | `worldcrafter` WorldCrafter, `alayaworld` AlayaWorld, `evoke_turbo` Alaya-EVOKE, `lyra2` Lyra 2.0, `matrix_game35` Matrix-Game 3.5, `echo_wm` Echo-WM, `lingbot_world2` / `lingbot_world2_14b` LingBot-World 2.0, `sana_wm` SANA-WM, `dreamx_world` DreamX-World, `solarwm` SolarWM |

## 📂 Repository Layout

```
generate.py            run a model over a split
main.py                calibrate and score each session from its measurements
tools/measure.py       camera motion (Depth Anything 3) and revisit distances (DreamSim, DINOv2)
tools/excess.py        off-view control pairs of Revisit Excess
tools/judge_sessions.py      d3-mini Quality, Collapse and Drift of 10 s segments
tools/stability_sessions.py  MEt3R Geometry and frame validity of the same segments
tools/score.py         the 15 metrics, overall and per tier
src/control/           command representation, session scripts and commanded trajectories
src/metrics/           control, revisit and pose-estimation code
src/models/            model adapters
patches/               fixes to third-party code (docs/models.md)
timing.txt             the five sessions of the efficiency runs
```

## 📝 Citation

If you find our work useful, please consider citing:

```bibtex
@article{ying2026wbenchlong,
  title={WBench-Long: Benchmarking Interactive World Models from Minute to Hour},
  author={Ying, Kaining and Hu, Hengrui and Ren, Siyu and Chen, Fengjiao and Cao, Xuezhi and Ding, Henghui},
  journal={arXiv preprint arXiv:2612.05396},
  year={2026}
}
```

## 🙏 Acknowledgement

- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) — camera motion estimation
- [DreamSim](https://github.com/ssundaram21/dreamsim) — perceptual distance of revisits
- [DINOv2](https://github.com/facebookresearch/dinov2) — frame validity and covisibility
- [d3-mini](https://huggingface.co/vllm-sr/d3-mini) — segment quality, collapse and drift judge
- [MEt3R](https://github.com/mohammadasim98/met3r) — multi-view geometric consistency
- [WBench](../wbench) — multi-turn benchmark for interactive video world models
- the authors of every evaluated world model for releasing their code and weights

## 📄 License

Code and data: [MIT License](LICENSE). Model weights and third-party code retain their original licenses.
