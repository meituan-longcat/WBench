"""Visual quality, collapse and drift of every 10 s segment, judged by the bundled d3-mini (vllm-sr/d3-mini, bd0090d).

    python tools/judge_sessions.py --model <name> [--split full] [--data data] [--seed 0] [--shard 0/8]

For the segments of src.metrics.pose.segment_starts (10 s every 30 s), decoded in one pass of the video while d3-mini
judges the previous ones, d3-mini reads the clip at 2 fps, 448 px wide, and answers QUESTIONS on the clip alone and
DRIFT on the session's initial image next to the clip. Writes judge.npz next to the video:
    start (S,)      session time of the segment
    collapse (S,)   probability that the clip no longer shows a coherent, recognisable place
    quality (S,)    expected level of the five-level quality scale, 0 (broken) .. 1 (clean and realistic)
    drift (S,)      probability that the clip has drifted into another kind of place or style than the initial image
Sessions without measure.npz, or that already have judge.npz, are skipped. Decoding uses NVDEC (ffmpeg with CUDA).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from queue import Queue

import numpy as np
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cases import SPLITS, load_cases  # noqa: E402
from src.metrics.pose import frame_index, segment_starts  # noqa: E402

SEGMENT, WIDTH, FPS = 10.0, 448, 2
STATE = "A clip from an AI-generated first-person walking video."
LEVELS = ["Broken: noise, blank screen or no recognisable place", "Poor: heavy artifacts, smeared or melted textures",
          "Fair: clearly visible artifacts", "Good: minor artifacts", "Excellent: clean and realistic"]
QUESTIONS = {
    "collapse": {"type": "noul", "instructions":
                 "Has the video broken down so that, for most of the clip, it no longer shows a coherent, recognisable place "
                 "(noise, melted or smeared textures, ghosted overlays, a flat or blank screen, or an unnatural colour cast "
                 "over everything)?"},
    "quality": {"type": "score", "instructions": "Rate the visual quality of this video.", "criteria": LEVELS},
}
REFERENCE = ("The image is the starting view of a first-person walk; the video is a later clip of the AI-generated walk, "
             "so the camera may have walked far from the starting view.")
DRIFT = {"drift": {"type": "noul", "instructions":
                   "Has the video drifted into a different kind of place or visual style than the starting view (for example "
                   "a different setting, art style, or unrelated people or objects taking over), beyond what walking on "
                   "would show?"}}


def clips(video, starts, out):
    """Put the SEGMENT seconds of `video` from every start (video time, ascending) at FPS, (N, H, WIDTH, 3) uint8, on
    the queue `out`, from one sequential hardware decode of the video."""
    w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height", "-of", "csv=p=0", video],
                                   capture_output=True, text=True, check=True).stdout.split(","))
    height = round(h * WIDTH / w / 2) * 2
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", video,
                             "-vf", f"fps={FPS},scale_cuda={WIDTH}:{height},hwdownload,format=nv12", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)  # NVDEC: the CPU decode is the bottleneck
    size, j = WIDTH * height * 3, 0
    for s in starts:
        frames = []
        while j / FPS < s + SEGMENT:
            buf = proc.stdout.read(size)
            if len(buf) < size:  # the video ends within the last segment
                break
            if j / FPS >= s:
                frames.append(np.frombuffer(buf, np.uint8).reshape(height, WIDTH, 3))
            j += 1
        if not frames:
            raise ValueError(f"{video}: decoding ends at {j / FPS:.0f} s, before the segment at {s:.0f} s")
        out.put(np.stack(frames))
    proc.kill()  # the rest of the video follows the last segment
    proc.wait()


def crash(args):
    """A failed decode ends the process instead of leaving main() waiting on the queue forever."""
    sys.__excepthook__(args.exc_type, args.exc_value, args.exc_traceback)
    os._exit(1)


def main():
    threading.excepthook = crash
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="full", help=f"one of {', '.join(SPLITS)}, or a text file of session ids")
    parser.add_argument("--data", default="data", help="dataset root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", default="work_dirs", help="output root of generate.py")
    parser.add_argument("--shard", default="0/1", help="i/n: judge every n-th session starting at the i-th")
    parser.add_argument("--weights", default="weights", help="local WBench-Long-weights directory")
    args = parser.parse_args()
    index, count = map(int, args.shard.split("/"))
    judge = None  # loaded with the first session to score
    for case in load_cases(args.data, args.split)[index::count]:
        run = os.path.join(args.runs, args.model, f"seed{args.seed}", case["id"])
        out = os.path.join(run, "judge.npz")
        if os.path.exists(out) or not os.path.exists(os.path.join(run, "measure.npz")):
            continue
        if judge is None:
            judge = AutoModel.from_pretrained(os.path.join(args.weights, "d3-mini"), local_files_only=True,
                                              trust_remote_code=True, dtype="bfloat16").cuda().eval()
        with open(os.path.join(run, "log.json")) as f:
            log = json.load(f)
        initial = Image.open(os.path.join(args.data, case["settings"]["initial_image"])).convert("RGB")
        starts = segment_starts(log)
        queue = Queue(maxsize=8)
        threading.Thread(target=clips, args=(os.path.join(run, "video.mp4"),
                                   frame_index(starts, log["fps"], log["lead_frames"]) / log["fps"], queue)).start()
        collapse, quality, drift = np.zeros(len(starts)), np.zeros(len(starts)), np.zeros(len(starts))
        for k in range(len(starts)):
            clip = queue.get()
            r = judge.system_one(state=STATE, videos=[clip], questions=QUESTIONS)["answers"]
            collapse[k], quality[k] = r["collapse"]["noul"], r["quality"]["score"] / (len(LEVELS) - 1)
            drift[k] = judge.system_one(state=REFERENCE, images=[initial], videos=[clip], questions=DRIFT)["answers"]["drift"]["noul"]
        np.savez(out, start=starts, collapse=collapse, quality=quality, drift=drift)
        print(case["id"], len(starts), flush=True)


if __name__ == "__main__":
    main()
