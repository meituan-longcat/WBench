<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="wbench/assets/longcat-combine-dark.svg">
    <img src="wbench/assets/longcat-combine.svg" width="250">
  </picture>
</div>

<div align="center">
  <h1>WBench: Benchmarks for Interactive Video World Models</h1>
</div>

This repository holds the WBench family of benchmarks from the Meituan LongCat Team. Each benchmark lives in its own
folder with its own code, environments, dataset and model adapters, and shares no code with the others.

| Benchmark | Paper | Homepage | Leaderboard | Code | 🤗 Hugging Face | ModelScope |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **WBench** | [arXiv](https://arxiv.org/abs/2605.25874) | [Homepage](https://meituan-longcat.github.io/WBench/) | [Leaderboard](https://meituan-longcat.github.io/WBench/#leaderboard) | [`wbench/`](wbench/) | [Data](https://huggingface.co/datasets/meituan-longcat/WBench) · [Examples](https://huggingface.co/datasets/meituan-longcat/WBench-examples) · [Weights](https://huggingface.co/meituan-longcat/WBench-weights) | [Data](https://modelscope.cn/datasets/meituan-longcat/WBench) · [Examples](https://modelscope.cn/datasets/meituan-longcat/WBench-examples) · [Weights](https://modelscope.cn/models/meituan-longcat/WBench-weights) |
| **WBench-Long** | Coming soon | [Homepage](https://meituan-longcat.github.io/WBench-Long/) | [Leaderboard](https://meituan-longcat.github.io/WBench-Long/#leaderboard) | [`wbench-long/`](wbench-long/) | [Data](https://huggingface.co/datasets/meituan-longcat/WBench-Long) | [Data](https://modelscope.cn/datasets/meituan-longcat/WBench-Long) |

- **WBench** evaluates 39 video world models over 289 multi-turn cases with navigation, subject action, event editing
  and perspective switching, scored with 22 metrics in 5 dimensions.
- **WBench-Long** evaluates interactive world models on 840 first-person navigation sessions from 1 minute to 1 hour
  over 120 scenes, scored with 15 metrics on control fidelity, world consistency, visual quality and efficiency.

## 🚀 Quick Start

Clone the repository, then follow the README of the benchmark you want. Every command of a benchmark runs from its
folder.

```bash
git clone https://github.com/meituan-longcat/WBench.git
cd WBench/wbench          # WBench: see wbench/README.md, which also initializes its submodules
cd WBench/wbench-long     # WBench-Long: see wbench-long/README.md
```

WBench pulls its third-party code in as git submodules under `wbench/third_party/`. WBench-Long clones the
repositories of the models it runs into `wbench-long/third_party/` as its README describes. Data, weights and
outputs (`data/`, `weights/`, `work_dirs/`) also stay inside each benchmark's folder.

## 📂 Layout

```
├── wbench/         # WBench: code, docs, examples, submissions and Claude Code skills
├── wbench-long/    # WBench-Long: code, docs and model patches
├── .gitmodules     # submodules of wbench/third_party/
└── LICENSE
```

A new benchmark gets a folder of its own beside these two, with its own README, requirements and entry points, and a
row in the table above.

## 📝 Citation

```bibtex
@article{ying2026wbenchcomprehensivemultiturnbenchmark,
  title={WBench: A Comprehensive Multi-turn Benchmark for Interactive Video World Model Evaluation},
  author={Ying, Kaining and Hu, Hengrui and Ren, Siyu and Li, Jiamu and Chen, Fengjiao and Wang, Ziwen and Cao, Xuezhi and Cai, Xunliang and Ding, Henghui},
  journal={arXiv preprint arXiv:2605.25874},
  year={2026}
}

@article{ying2026wbenchlong,
  title={WBench-Long: Benchmarking Interactive World Models from Minute to Hour},
  author={Ying, Kaining and Hu, Hengrui and Ren, Siyu and Chen, Fengjiao and Cao, Xuezhi and Ding, Henghui},
  journal={arXiv preprint},
  year={2026}
}
```

## 📧 Contact

Feel free to open an [Issue](https://github.com/meituan-longcat/WBench/issues) or [Pull Request](https://github.com/meituan-longcat/WBench/pulls). You can also reach us directly:

- **Kaining Ying**: `kaining.ying.cv@gmail.com`
- **Siyu Ren**: `rensiyu07@meituan.com`
- **Henghui Ding**: `hhding@fudan.edu.cn`

## 📄 License

Code and data: [MIT License](LICENSE). Model weights and third-party code retain their original licenses.
