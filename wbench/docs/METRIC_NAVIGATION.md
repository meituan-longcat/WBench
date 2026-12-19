# Score navigation in meters without scoring trajectory error in meters

Run this opt-in protocol when you want to distinguish a genuinely stationary camera from a small displacement in an arbitrary reconstruction scale. It also checks whether translation followed a single WASD key and whether a requested rotation was visibly reversed for most of a turn. The default MegaSAM evaluator and its reports are unchanged.

## Score a submission

From `wbench/`, use the usual `work_dirs/<model>/videos/case_<id>_combined.mp4` and `data/cases/` layout. For a fresh extraction, install CUDA-enabled PyTorch and the following dependencies in a separate environment (Python 3.10+):

```sh
pip install scipy pillow opencv-python \
  'git+https://github.com/facebookresearch/vggt-omega.git@48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6' \
  'git+https://github.com/microsoft/MoGe.git@07444410f1e33f402353b99d6ccd26bd31e469e8'
python tools/run_metric_navigation.py --model-dir work_dirs/my_model \
  --vggt-checkpoint /path/to/vggt_omega_1b_512.pt --moge-checkpoint /path/to/model.pt
python main.py --model my_model --phase report --navigation_protocol rotation_reverse_evidence_v1
```

**Weights matter.** The evaluated configuration uses [VGGT-Omega 1B 512](https://huggingface.co/wincentIsMe/VGGT-Omega/tree/1e7413505a5762ff2127cb2259bd9e742a73a021) and [MoGe2 ViT-L normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal). The VGGT-Omega authors [recommend the retrained 416 checkpoint for benchmarking](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/reproduction.md) after identifying potential training-data overlap. The impact on WBench is unknown. A switch to 416 needs its own evaluation and protocol version; do not mix it with 512 scores.

**Already have poses?** Run the scoring command without the checkpoint arguments. It reads `vggt_omega_moge2/<id>/{vggt_pose.npz,metric_scale.json}` under the model directory. Use `--pose-root DIR` for an equivalent cache, or `--case-id 42` to inspect one video. Cached scoring needs only NumPy, SciPy and OpenCV, and still uses the original video for visual evidence. Reuse caches only for the same video encode, weights and extraction settings.

**Turn timing.** All annotated turns get time windows before non-navigation actions are filtered out. Frame intervals are half-open in the source video. By default the scorer uses the submission's `turns.json`; cases without timing use WBench navigation's equal-width split (integer division). For recordings with a known lead-in or unequal interaction times, pass `--turns recorded.json` with e.g. `{"cases":{"42":{"turn_frames":[12,96,182,290,378]}}}` for four turns. The first frame need not be zero. Invalid supplied windows are reported rather than replaced by timings chosen to improve the score.

## What is scored

1. **Pose and metric calibration.** Estimate one VGGT-Omega trajectory for the entire clip at approximately 6 Hz, including the last frame; the long image side is 512 px. On up to five evenly spaced anchor frames compare MoGe2 metric depth to VGGT depth. Use positive, finite depths on masked pixels with VGGT confidence above 1, at least 100 pixels per accepted anchor. Trim 20% from each tail of depth ratios, then take a 20% trimmed mean across at least four valid anchors (otherwise their median). No usable anchor means no score. Use meters for stationarity and WASD progress; keep WBench's trajectory alignment, error normalization and consistency in native VGGT coordinates.
2. **Stationarity.** A translation is initially stationary if *both* the 90th percentile of 1 s displacements and the 90th percentile of distances to the turn's median center are below 5 cm. Sustained motion overrides this: net travel ≥5 cm, net/path length ≥0.8, at least 75% of time aligned and ≥2 s consecutively aligned. At roughly 0.5 s intervals an aligned step is within 45° of the **observed** net direction, with projected speed ≥1 cm/s. A turn shorter than 1 s whose radius is already ≥5 cm is moving. Otherwise its stationarity is unknown; if translation is required, case accuracy is null and consistency remains eligible.
3. **Translation direction.** For a single W/A/S/D key, measure net progress along the key axis in the turn's starting camera frame, divided by path length sampled at approximately 0.5 s including both endpoints. Clamp to [0,1]; a stationary or zero-length path scores zero. Each such turn contributes a loss of `1 − direction_score`; other turns contribute zero.
4. **Sustained reverse rotation.** Project each local camera rotation increment onto the requested pitch/yaw axis, including in compound actions. A continuous run with the wrong sign must span more than half the turn to need visual confirmation. On native pose intervals, track image features on an approximately 192-cell area-weighted grid. Compare the measured motion with the requested-axis component removed or flipped, allowing positive depth and a screen-fixed layer for each hypothesis. Accept support only above the forward/backward tracking error margin and if the vote survives removal of any one quadrant. Let `f` be the greatest *visually supported duration within a single continuous reverse run*, divided by the duration of the whole turn. Its loss is `max(0, 2f − 1)`. Motion on other axes is not penalized for being impure. Unobservable reverse motion can be missed.
5. **Combine once per case.** For each component independently, its ceiling is `1 − sum(component turn losses) / number of scored navigation turns`. Cap the original translation and rotation scores (`1 − nATE_t`, `1 − nATE_r`) at their respective ceilings. Accuracy is the mean of the two capped scores. Consistency is unchanged on the same poses. A case without a comparable pair has null consistency and NavScore, but still contributes defined accuracy.

## Outputs and aggregation

Each `evaluation/rotation_reverse_evidence_v1/case_<id>.json` contains the final `accuracy`, `consistency` and `NavScore` (0–1), the uncapped trajectory metrics, the two ceilings and per-turn evidence. A null `rotation_confirmed_fraction` on a rotating turn means the pose screen ruled out a majority and no pixel check was needed; its loss is zero.

The report command writes `evaluation/report_rotation_reverse_evidence_v1.json`. Other dimensions come from the model's existing evaluation records; only the navigation records are selected from the versioned directory. The reporter requires an entry for every applicable video in that submission. As on the default path, model accuracy and consistency are averaged over their respective defined cases before being averaged into NavScore. The existing `evaluation/navigation_trajectory/` and `evaluation/report.json` are not overwritten.
