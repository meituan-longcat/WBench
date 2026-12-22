"""Off-view pairs of Revisit Excess: the gated revisit pass rate minus that of a time-local control with the same gates.

    python tools/excess.py --model <name> [--split full] [--data data] [--seed 0] [--shard 0/8]

Each planned return pair (a, b) of measure.npz gets a control (a, c) that keeps the first frame and moves the second
by the smallest offset of at most MAX_SHIFT seconds at which the commanded views differ by at least RETURN_CMD_DEG, so
elapsed time and gap match the return. tools/score.py passes a control when its return passed the measured-departure
gate, both frames are valid and their DreamSim distance is at most the revisit threshold, the same three gates as a
return; the camera is commanded away by construction. Writes controls.npz next to measure.npz:
    pairs (M, 2)      planned pairs that have a control
    control (M,)      the second second of each control
    dist (M,)         DreamSim distance of the two frames of the control
    selfsim (M, 2)    patch self-similarity of the two frames
Sessions without measure.npz, or that already have controls.npz, are skipped.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cases import SPLITS, load_cases  # noqa: E402
from src.control.session import timeline  # noqa: E402
from src.control.trajectory import commanded_poses  # noqa: E402
from src.metrics.memory import RETURN_CMD_DEG, PatchTokens, RevisitMeter, selfsim, turned  # noqa: E402
from src.metrics.pose import frame_index, seek_frames  # noqa: E402

MAX_SHIFT = 30  # s


def controls(path, planned, end):
    """Index into `planned` of the pairs that have a control, and the second of each control."""
    poses = commanded_poses(path, np.arange(0, int(end) + 1, dtype=float))
    keep, second = [], []
    for k, (a, b) in enumerate(planned.astype(int)):
        for shift in sorted(range(-MAX_SHIFT, MAX_SHIFT + 1), key=abs):
            y = b + shift
            if a < y <= end and turned(poses[a], poses[y][None])[0] >= RETURN_CMD_DEG:
                keep.append(k)
                second.append(y)
                break
    return np.array(keep, int), np.array(second, float)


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
    index, count = map(int, args.shard.split("/"))
    meter = None  # loaded with the first session that has controls
    for case in load_cases(args.data, args.split)[index::count]:
        run = os.path.join(args.runs, args.model, f"seed{args.seed}", case["id"])
        out = os.path.join(run, "controls.npz")
        if not os.path.exists(os.path.join(run, "measure.npz")) or os.path.exists(out):
            continue
        with open(os.path.join(run, "log.json")) as f:
            log = json.load(f)
        end = np.floor((log["frames"] - 1 + log["lead_frames"]) / log["fps"])
        planned = np.load(os.path.join(run, "measure.npz"))["ret_pairs"]
        keep, second = controls(timeline(case["interactions"]), planned, end)
        if not len(keep):
            np.savez(out, pairs=np.zeros((0, 2)), control=np.zeros(0), dist=np.zeros(0), selfsim=np.zeros((0, 2)))
            continue
        if meter is None:
            meter, patches = RevisitMeter(os.path.join(args.weights, "dreamsim")), PatchTokens(args.weights)
        pairs = planned[keep]
        seconds = np.unique(np.concatenate([pairs[:, 0], second]))
        frames = seek_frames(os.path.join(run, "video.mp4"), frame_index(seconds, log["fps"], log["lead_frames"]), log["fps"])
        at = {t: i for i, t in enumerate(seconds)}
        first, last = frames[[at[t] for t in pairs[:, 0]]], frames[[at[t] for t in second]]
        with torch.inference_mode():
            dist = np.concatenate([meter(first[k:k + 8], last[k:k + 8]) for k in range(0, len(pairs), 8)])
            sims = np.concatenate([selfsim(patches(frames[k:k + 16])) for k in range(0, len(frames), 16)]).astype(float)
        np.savez(out, pairs=pairs, control=second, dist=dist,
                 selfsim=np.array([[sims[at[a]], sims[at[c]]] for a, c in zip(pairs[:, 0], second)]))
        print(case["id"], len(pairs), flush=True)


if __name__ == "__main__":
    main()
