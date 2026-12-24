"""Run a world model over WBench-Long sessions.

    python generate.py --model <name> [--split full] [--data data] [--seed 0] [--shard 0/8]

Writes work_dirs/<model>/seed<k>/<session_id>/video.mp4 and log.json (wall time and GPU memory of every chunk).
A session whose log.json exists is skipped, so several workers (one per GPU, each with its own --shard) can share
a split and a stopped run continues where it left off.

A model with a length limit (max_frames) that reaches it starts again from the last frame it stored, with fresh
state and the commanded poses taken relative to that frame, until the session ends. The video is written in parts
and joined at the end.
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

from src.cases import SPLITS, load_cases
from src.control.actions import Action
from src.control.session import timeline
from src.control.trajectory import actions_at, commanded_poses
from src.models.base import load_model


def open_writer(path, width, height, fps):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE,
    )


def last_frame(video, png):
    """The last frame of `video` as stored, written to `png`."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-1", "-i", video, "-update", "1", png], check=True)


def concat(videos, path):
    """Joins the segment videos into `path` without re-encoding them."""
    listing = path + ".txt"
    with open(listing, "w") as f:
        f.writelines(f"file '{v}'\n" for v in videos)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", path],
                   check=True)
    os.remove(listing)


def run_case(model, case, data_dir, out_dir, seed):
    path = timeline(case["interactions"])
    # frames start lead_frames late: no motion may fall into the skipped opening
    if path[0][0] != Action() or path[0][1] * model.fps < model.lead_frames:
        raise ValueError(f"{case['id']}: must open with a hold covering the lead offset")
    last = round(case["duration"] * model.fps) - model.lead_frames
    settings = case["settings"]
    parts = []  # the video of each segment
    log = {"case": case["id"], "seed": seed, "control": model.control, "fps": model.fps,
           "lead_frames": model.lead_frames, "frames": 0, "chunks": [], "restarts": []}
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    while log["frames"] <= last:
        base = max(log["frames"] - 1, 0)  # the video frame the segment starts from
        if base == 0:
            image = os.path.join(data_dir, settings["initial_image"])
        else:
            image = os.path.join(out_dir, "restart.png")
            last_frame(parts[-1], image)
            log["restarts"].append(base)
        first = model.reset(image, settings["prompt"], settings["hfov"], seed + len(log["restarts"]))
        if base:
            os.remove(image)
        parts.append(os.path.join(out_dir, f"video.{len(parts)}.mp4"))
        writer = open_writer(parts[-1], first.shape[1], first.shape[0], model.fps)
        if log["frames"] == 0:
            writer.stdin.write(first.tobytes())
            log["frames"] = 1
        # commanded poses relative to the segment's first frame (the identity on frame 0, after the opening hold)
        origin = np.linalg.inv(commanded_poses(path, [(base + model.lead_frames) / model.fps])[0])
        while log["frames"] <= last:
            n = model.chunk_frames - (model.lead_frames if log["frames"] == base + 1 else 0)
            if model.max_frames is not None and log["frames"] - base + n > model.max_frames:
                break
            times = (log["frames"] + np.arange(n) + model.lead_frames) / model.fps
            start = time.perf_counter()
            out = model.step(actions_at(path, times - 1 / model.fps), origin @ commanded_poses(path, times))
            torch.cuda.synchronize()
            out = out[: last + 1 - log["frames"]]
            writer.stdin.write(out.tobytes())
            log["chunks"].append({"frame": log["frames"], "seconds": time.perf_counter() - start,
                                  "gpu_mb": torch.cuda.memory_allocated() / 2**20})
            log["frames"] += len(out)
        writer.stdin.close()
        # A failed encoder can leave a partial file. Do not publish it or write the resume marker.
        returncode = writer.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, writer.args)
    log["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20
    if len(parts) > 1:
        concat(parts, os.path.join(out_dir, "video.mp4"))
        for p in parts:
            os.remove(p)
    else:
        os.replace(parts[0], os.path.join(out_dir, "video.mp4"))
    with open(os.path.join(out_dir, "log.json"), "w") as f:
        json.dump(log, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="adapter name, src/models/<name>.py")
    parser.add_argument("--split", default="full", help=f"one of {', '.join(SPLITS)}, or a text file of session ids")
    parser.add_argument("--data", default="data", help="dataset root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", default="work_dirs", help="output root")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th session starting at the i-th")
    args = parser.parse_args()

    # adapters may change the working directory to their model repository
    data_dir = os.path.abspath(args.data)
    out_root = os.path.abspath(os.path.join(args.runs, args.model, f"seed{args.seed}"))
    index, count = map(int, args.shard.split("/"))
    cases = load_cases(data_dir, os.path.abspath(args.split) if args.split.endswith(".txt") else args.split)
    model = load_model(args.model)
    for case in cases[index::count]:
        out_dir = os.path.join(out_root, case["id"])
        if os.path.exists(os.path.join(out_dir, "log.json")):
            continue
        print(case["id"], flush=True)
        run_case(model, case, data_dir, out_dir, args.seed)


if __name__ == "__main__":
    main()
