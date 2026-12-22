"""Frame validity and geometric consistency (MEt3R) along every session, on the 10 s segments of tools/judge_sessions.py.

    python tools/stability_sessions.py --model <name> [--split full] [--data data] [--seed 0] [--shard 0/8]

Needs MEt3R (README) and the model's calibration.json of main.py. Per 10 s segment of src.metrics.pose.segment_starts,
writes stability.npz next to the video:
    start (S,)          session time of the segment
    invalid (S,)        share of its frames at 1 fps whose DINOv2 patch self-similarity exceeds VALID_SELFSIM
    pair (S, P)         session time t of up to P pairs (t, t + STEP) spread over the commanded motion of the
                        segment (NaN where it has fewer moving steps)
    moved (S, P)        Depth Anything 3 (measure.npz) measured the camera turn or walk over the pair
    valid (S, P)        both frames of the pair are valid
    met3r, overlap (S, P)   MEt3R of the pair and the share of pixels both point maps render to
MEt3R (Asim et al., CVPR 2025) reconstructs both frames with MASt3R in the camera of the first, renders DINO features
upsampled by FeatUp there from both point maps, and is one minus their mean cosine similarity where both render.
Sessions without measure.npz, or that already have stability.npz, are skipped.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cases import SPLITS, load_cases  # noqa: E402
from src.metrics.memory import TOKENS_HW, VALID_SELFSIM, PatchTokens  # noqa: E402
from src.metrics.pose import frame_index, read_frames, segment_starts  # noqa: E402

# the official camera model assumes square frames (a 16:9 frame renders only its central square), so frames are
# scaled to this height and centre-cropped to a square, a multiple of 16 for MASt3R
SIZE = 288

SEGMENT, STEP = 10.0, 0.5  # s
PAIRS = 2                  # per segment, spread over its moving steps (one MEt3R call)
MOVED_DEG, MOVED_SPEED = 2.0, 0.3  # measured turn (deg/s) or walk (times the calibrated speed) of a moving pair


def moving_steps(interactions, start):
    """Session times t on the STEP grid of the segment at `start` whose step to t + STEP is commanded motion only."""
    t, spans = 0.0, []
    for it in interactions:
        if it["action"]:
            spans.append((t, t + it["duration"]))
        t += it["duration"]
    grid = start + np.arange(0, SEGMENT - STEP + 1e-6, STEP)
    return np.array([g for g in grid if any(a <= g and g + STEP <= b + 1e-6 for a, b in spans)])


def moved(run, walk, t):
    """Whether the measured step of measure.npz that ends at t + STEP turned or walked (times on its 2 Hz grid)."""
    m = np.load(os.path.join(run, "measure.npz"))
    hz = 1 / (m["times"][1] - m["times"][0])
    j = np.clip(np.searchsorted(m["times"][1:], t + STEP - 1e-6), 0, len(m["rel"]) - 1)
    rel = m["rel"][j]
    turn = np.degrees(np.arccos(np.clip((np.trace(rel[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1))) * hz
    return (turn >= MOVED_DEG) | (np.linalg.norm(rel[:, :3, 3], axis=1) / m["depth"][j] * hz / walk >= MOVED_SPEED)


def selfsim(patches, frames, batch=16):
    """Patch self-similarity of src.metrics.memory.selfsim, the DINOv2 forward in batches of frames (N, H, W, 3)."""
    out = []
    for i in range(0, len(frames), batch):
        x = (torch.from_numpy(frames[i:i + batch]).permute(0, 3, 1, 2).float().to(patches.device) / 255 - patches.mean) / patches.std
        x = F.interpolate(x, size=TOKENS_HW, mode="bilinear")
        tokens = F.normalize(patches.dino.forward_features(x)["x_norm_patchtokens"], dim=2).half()
        out.append(tokens.float().mean(1).square().sum(1).cpu().numpy())
    return np.concatenate(out)


def load_metric(weights):
    from met3r.met3r import MEt3R, backbone_to_weights

    backbone_to_weights["mast3r"] = os.path.join(weights, "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric")
    torch.hub.set_dir(os.path.join(weights, "torch_hub"))
    # An explicit branch lets Torch Hub use the bundled FeatUp checkout without querying GitHub.
    return MEt3R(img_size=None, backbone="mast3r", feature_backbone="dino16",
                 feature_backbone_weights="mhamilton723/FeatUp:main", upsampler="featup", distance="cosine").eval()


def square(frames):
    """(N, 3, H, W) in [-1, 1] -> (N, 3, SIZE, SIZE), scaled to SIZE high and centre-cropped."""
    w = round(frames.shape[-1] * SIZE / frames.shape[-2])
    frames = F.interpolate(frames, (SIZE, w), mode="bilinear", antialias=True)
    return frames[..., (w - SIZE) // 2:(w - SIZE) // 2 + SIZE]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="full", help=f"one of {', '.join(SPLITS)}, or a text file of session ids")
    parser.add_argument("--data", default="data", help="dataset root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", default="work_dirs", help="output root of generate.py")
    parser.add_argument("--shard", default="0/1", help="i/n: score every n-th session starting at the i-th")
    parser.add_argument("--weights", default="weights", help="local WBench-Long-weights directory")
    args = parser.parse_args()
    index, count = map(int, args.shard.split("/"))
    metric = None  # loaded with the first session to score
    with open(os.path.join(args.runs, args.model, f"seed{args.seed}", "calibration.json")) as f:
        walk = json.load(f)["walk_speed"]
    for case in load_cases(args.data, args.split)[index::count]:
        run = os.path.join(args.runs, args.model, f"seed{args.seed}", case["id"])
        out = os.path.join(run, "stability.npz")
        if os.path.exists(out) or not os.path.exists(os.path.join(run, "measure.npz")):
            continue
        if metric is None:
            metric, patches = load_metric(args.weights).cuda(), PatchTokens(args.weights)
        with open(os.path.join(run, "log.json")) as f:
            log = json.load(f)
        interactions = case["interactions"]
        fps, lead = log["fps"], log["lead_frames"]
        starts = segment_starts(log)
        pair = np.full((len(starts), PAIRS), np.nan)
        for k, s in enumerate(starts):
            steps = moving_steps(interactions, s)
            if len(steps):
                pick = steps[np.unique(np.round(np.linspace(0, len(steps) - 1, PAIRS)).astype(int))]
                pair[k, :len(pick)] = pick
        has = ~np.isnan(pair)
        mv = np.zeros(pair.shape, bool)
        mv[has] = moved(run, walk, pair[has])
        times = [np.concatenate([s + np.arange(SEGMENT) + 0.5, pair[k][has[k]], pair[k][has[k]] + STEP])
                 for k, s in enumerate(starts)]
        idx = np.unique(frame_index(np.concatenate(times), fps, lead))  # one sequential decode of the session
        decoded = dict(zip(idx.tolist(), read_frames(os.path.join(run, "video.mp4"), idx)))
        invalid = np.zeros(len(starts))
        valid = np.zeros(pair.shape, bool)
        score, overlap = np.full(pair.shape, np.nan), np.full(pair.shape, np.nan)
        for k, s in enumerate(starts):
            frames = np.stack([decoded[i] for i in frame_index(times[k], fps, lead).tolist()])
            with torch.inference_mode():
                bad = selfsim(patches, frames) > VALID_SELFSIM
                n, p = int(SEGMENT), int(has[k].sum())
                invalid[k] = bad[:n].mean()
                valid[k, :p] = ~bad[n:n + p] & ~bad[n + p:]
                if p:
                    x = square(torch.from_numpy(frames[n:]).permute(0, 3, 1, 2).float() / 127.5 - 1)
                    d, m = metric(torch.stack([x[:p], x[p:]], 1).cuda(), return_overlap_mask=True)
                    score[k, :p], overlap[k, :p] = d.float().cpu().numpy(), m.float().mean((1, 2)).cpu().numpy()
        np.savez(out, start=starts, invalid=invalid, pair=pair, moved=mv, valid=valid, met3r=score, overlap=overlap)
        print(case["id"], len(starts), int(has.sum()), flush=True)


if __name__ == "__main__":
    main()
