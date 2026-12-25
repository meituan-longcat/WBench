"""Camera motion of a generated video, measured in short local windows.

Frames are sampled on a `hz` grid of session time. Consecutive windows of
WINDOW samples share their end sample, and Depth Anything 3 solves each window
jointly, so every step (sample i -> i+1) is measured inside exactly one window
and no pose is ever chained across windows. Translations keep the window's own
scale; the window's median depth is returned with each step so translations can
be compared in units of scene depth.
"""
import subprocess

import numpy as np

WINDOW = 9
WIDTH = 504


def frame_index(t: np.ndarray, fps: int, lead_frames: int) -> np.ndarray:
    """Video frame showing session time t (frame 0 is the conditioning image at t = 0)."""
    return np.maximum(np.round(t * fps - lead_frames).astype(int), 0)


def segment_starts(log: dict, segment: float = 10.0, stride: float = 30.0) -> np.ndarray:
    """Session times of the visual segments: `segment` s of video every `stride` s, those that fit in the video."""
    length = round(segment * log["fps"])
    return (np.arange(0, log["frames"] - length + 1, round(stride * log["fps"])) + log["lead_frames"]) / log["fps"]


def read_frames(path: str, indices: np.ndarray) -> np.ndarray:
    """Decode the frames at `indices` (ascending, may repeat), resized to WIDTH px wide, (N, H, W, 3) uint8."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout
    w, h = map(int, probe.strip().split(","))
    height = round(h * WIDTH / w / 2) * 2
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-threads", "8", "-i", path, "-vf", f"scale={WIDTH}:{height}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = WIDTH * height * 3
    wanted = {int(i) for i in indices}
    frames, j = {}, 0
    while len(frames) < len(wanted):
        buf = proc.stdout.read(size)
        if len(buf) < size:
            raise ValueError(f"{path}: video ends at frame {j}, frame {max(wanted)} requested")
        if j in wanted:
            frames[j] = np.frombuffer(buf, np.uint8).reshape(height, WIDTH, 3)
        j += 1
    proc.kill()
    proc.wait()
    return np.stack([frames[int(i)] for i in indices])


RUN_GAP = 250  # frames, the keyframe interval of the videos


def seek_frames(path, indices, fps):
    """The frames at `indices`, WIDTH px wide, the pixels of read_frames, decoded in process (an ffmpeg process per
    frame stalls for seconds under many concurrent jobs): a seek to the keyframe before a wanted frame unless it is
    less than RUN_GAP ahead of the last decoded one. A frame past the end is the last one the video has. A damaged
    video raises av.FFmpegError."""
    import av

    out = {}
    with av.open(path) as container:
        stream = container.streams.video[0]  # single-threaded: freeing a frame-threaded decoder after an error can deadlock
        graph = av.filter.Graph()
        nodes = [graph.add_buffer(template=stream),
                 graph.add("scale", f"{WIDTH}:{round(stream.height * WIDTH / stream.width / 2) * 2}"),
                 graph.add("format", "rgb24"), graph.add("buffersink")]
        for a, b in zip(nodes, nodes[1:]):
            a.link_to(b)
        graph.configure()
        # Frame indices start at zero even when the stream's PTS starts later.
        start = stream.start_time or 0
        frames, at, last = None, -RUN_GAP, None
        for i in sorted(set(int(i) for i in indices)):
            if not at < i < at + RUN_GAP:
                container.seek(start + int(i / fps / stream.time_base), stream=stream)
                frames = container.decode(stream)
            for frame in frames:
                at, last = round(float((frame.pts - start) * stream.time_base) * fps), frame
                if at >= i:
                    break
            graph.push(last)
            out[i] = graph.pull().to_ndarray()
    return np.stack([out[int(i)] for i in indices])


def c2w(extrinsics: np.ndarray) -> np.ndarray:
    """(N, 3, 4) world-to-camera -> (N, 4, 4) camera-to-world."""
    w2c = np.tile(np.eye(4), (len(extrinsics), 1, 1))
    w2c[:, :3] = extrinsics
    return np.linalg.inv(w2c)


def window_steps(da3, frames: np.ndarray):
    """Relative step poses (N-1, 4, 4) and the median depth of the window each step came from (N-1,)."""
    rel, depth = [], []
    for start in range(0, len(frames) - 1, WINDOW - 1):
        pred = da3.inference(list(frames[start:start + WINDOW]))
        poses = c2w(pred.extrinsics)
        rel.append(np.linalg.inv(poses[:-1]) @ poses[1:])
        depth.append(np.full(len(poses) - 1, np.median(pred.depth)))
    return np.concatenate(rel), np.concatenate(depth)
