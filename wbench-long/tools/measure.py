"""Camera motion and revisit measurements of generated sessions, one decode per video.

    python tools/measure.py --model <name> [--split full] [--data data] [--seed 0] [--shard 0/8]

Run it on the L0 calibration sessions too (--split L0), which main.py needs. Writes
work_dirs/<model>/seed<k>/<session_id>/measure.npz:
    times (N,)           session seconds of the samples (HZ grid, only what the model produced)
    rel (N-1,4,4)        pose of sample i+1 in the frame of sample i (Depth Anything 3 windows)
    depth (N-1,)         median scene depth of the window each step was measured in
    ret_pairs (M,2)      return pairs (src.metrics.memory.return_pairs) the model reached
    ret_dist (M,)        DreamSim distance of the two visits of each pair
    ret_selfsim (M,2)    patch self-similarity of the two frames (invalid frame above VALID_SELFSIM)
    ret_away (M,)        covisibility with the first visit held while the camera was away
Sessions without log.json, or that already have measure.npz, are skipped.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cases import SPLITS, load_cases
from src.control.session import timeline
from src.metrics.memory import PatchTokens, RevisitMeter, measure_returns, return_seconds
from src.metrics.pose import frame_index, read_frames, window_steps

HZ = 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="full", help=f"one of {', '.join(SPLITS)}, or a text file of session ids")
    parser.add_argument("--data", default="data", help="dataset root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", default="work_dirs", help="output root of generate.py")
    parser.add_argument("--shard", default="0/1", help="i/n: measure every n-th session starting at the i-th")
    parser.add_argument("--weights", default="weights", help="local WBench-Long-weights directory")
    args = parser.parse_args()

    da3 = None  # loaded with the first video to measure
    index, count = map(int, args.shard.split("/"))
    for case in load_cases(args.data, args.split)[index::count]:
        out_dir = os.path.join(args.runs, args.model, f"seed{args.seed}", case["id"])
        out = os.path.join(out_dir, "measure.npz")
        if not os.path.exists(os.path.join(out_dir, "log.json")) or os.path.exists(out):
            continue
        if da3 is None:
            from depth_anything_3.api import DepthAnything3

            da3 = DepthAnything3.from_pretrained(os.path.join(args.weights, "DA3-GIANT-1.1")).to("cuda").eval()
            revisit = RevisitMeter(os.path.join(args.weights, "dreamsim"))
            patches = PatchTokens(args.weights)
        with open(os.path.join(out_dir, "log.json")) as f:
            log = json.load(f)
        end = (log["frames"] - 1 + log["lead_frames"]) / log["fps"]
        times = np.arange(0, np.floor(end * HZ) + 1) / HZ
        frames = read_frames(os.path.join(out_dir, "video.mp4"), frame_index(times, log["fps"], log["lead_frames"]))
        at = {t: i for i, t in enumerate(times)}
        with torch.inference_mode():
            rel, depth = window_steps(da3, frames)
            ret_pairs, windows = return_seconds(timeline(case["interactions"]), times[-1])
            returns = measure_returns(ret_pairs, windows, lambda t: frames[at[t]], revisit, patches)
        np.savez(out, times=times, rel=rel, depth=depth, **returns)
        print(case["id"], len(times), len(ret_pairs), flush=True)


if __name__ == "__main__":
    main()
