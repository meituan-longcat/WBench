<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/longcat-combine-dark.svg">
    <img src="assets/longcat-combine.svg" width="250">
  </picture>
</div>

<div align="center">
  <h1>WBench: World Model Benchmarks</h1>
</div>

<div align="center">
  <img src="assets/iclr2027.svg" alt="ICLR 2027" height="30">
</div>

<div align="center">
  <img src="assets/vision.jpg" width="85%">
</div>

This repository holds the WBench family of benchmarks from the Meituan LongCat Team and Fudan University. Each benchmark lives in its own
folder with its own code, environments, dataset and model adapters, and shares no code with the others.

| Benchmark | Paper | Homepage | Leaderboard | Code | Hugging Face | ModelScope |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **WBench** (ICLR 2027) | [arXiv](https://arxiv.org/abs/2605.25874) | [Homepage](https://meituan-longcat.github.io/WBench/) | [Leaderboard](https://meituan-longcat.github.io/WBench/#leaderboard) | [`wbench/`](wbench/) | [Data](https://huggingface.co/datasets/meituan-longcat/WBench) · [Examples](https://huggingface.co/datasets/meituan-longcat/WBench-examples) · [Weights](https://huggingface.co/meituan-longcat/WBench-weights) | [Data](https://modelscope.cn/datasets/meituan-longcat/WBench) · [Examples](https://modelscope.cn/datasets/meituan-longcat/WBench-examples) · [Weights](https://modelscope.cn/models/meituan-longcat/WBench-weights) |
| **WBench-Long** | [arXiv](https://arxiv.org/abs/2612.05396) | [Homepage](https://meituan-longcat.github.io/WBench/long/) | [Leaderboard](https://meituan-longcat.github.io/WBench/long/#leaderboard) | [`wbench-long/`](wbench-long/) | [Data](https://huggingface.co/datasets/meituan-longcat/WBench-Long) · [Weights](https://huggingface.co/meituan-longcat/WBench-Long-weights) | [Data](https://modelscope.cn/datasets/meituan-longcat/WBench-Long) |

<div align="center">
  <img src="wbench/assets/qr_code.png" width="300">
</div>

## WBench (ICLR 2027)

WBench evaluates 39 video world models over 289 multi-turn cases with navigation, subject action, event editing and
perspective switching, scored with 22 metrics in 5 dimensions. See [`wbench/README.md`](wbench/README.md).

**How WBench tests interactive video world models** · 2 min 30 sec · English narration and captions

https://github.com/user-attachments/assets/6b30745a-a108-4b40-b6e8-26c6f0b35bd8

## WBench-Long

WBench-Long evaluates interactive world models on 840 first-person navigation sessions from 1 minute to 1 hour over
120 scenes, scored with 15 metrics on control fidelity, world consistency, visual quality and efficiency. See
[`wbench-long/README.md`](wbench-long/README.md).

**How WBench-Long tests control and memory over an hour** · 2 min 12 sec · English narration and captions

https://github.com/user-attachments/assets/c4f44ff5-20ef-42a2-bf5a-19e99701ee5b

## 🚀 Quick Start

Clone the repository, then follow the README of the benchmark you want. Every command of a benchmark runs from its
folder.

```bash
git clone https://github.com/meituan-longcat/WBench.git
cd WBench/wbench          # WBench: see wbench/README.md, which also initializes its submodules
cd WBench/wbench-long     # WBench-Long: see wbench-long/README.md
```

## 📂 Layout

```
├── wbench/         # WBench: code, docs, examples, submissions and Claude Code skills
├── wbench-long/    # WBench-Long: code, docs and model patches
├── assets/         # images of this README
├── .gitmodules     # submodules of wbench/third_party/
└── LICENSE
```

## 📝 Citation

```bibtex
@inproceedings{ying2027wbench,
  title={WBench: A Comprehensive Multi-turn Benchmark for Interactive Video World Model Evaluation},
  author={Ying, Kaining and Hu, Hengrui and Ren, Siyu and Li, Jiamu and Chen, Fengjiao and Wang, Ziwen and Cao, Xuezhi and Ding, Henghui},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}

@article{ying2026wbenchlong,
  title={WBench-Long: Benchmarking Interactive World Models from Minute to Hour},
  author={Ying, Kaining and Hu, Hengrui and Ren, Siyu and Chen, Fengjiao and Cao, Xuezhi and Ding, Henghui},
  journal={arXiv preprint arXiv:2612.05396},
  year={2026}
}
```

## 📧 Contact

Feel free to open an [Issue](https://github.com/meituan-longcat/WBench/issues) or [Pull Request](https://github.com/meituan-longcat/WBench/pulls). You can also reach us directly:

- **Kaining Ying**: `kaining.ying.cv@gmail.com`
- **Hengrui Hu**: `hengrui.hu.mail@gmail.com`
- **Siyu Ren**: `rensiyu07@meituan.com`
- **Henghui Ding**: `henghui.ding@gmail.com`

## 📄 License

Code and data: [MIT License](LICENSE). Model weights and third-party code retain their original licenses.
