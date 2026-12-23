"""Revisits: times at which the commanded camera returns to an earlier pose.

return_pairs: the first visit of a commanded pose and a later visit, the commanded view turning at least
RETURN_CMD_DEG away in between. A model's camera left the view when its measured rotation reached AWAY_MEASURED_DEG
and the first frame stayed out of view (covisibility at most AWAY_COVIS) for two consecutive valid seconds where the command was turned away: a camera that stands still, turns too little, or only changes its
picture in place never leaves. Covisibility is the share of DINOv2 patches of one frame with a mutual nearest
patch in the other at a place consistent with one homography; too few matches leave it unknown, never "left".
"""
import os
from typing import Sequence, Tuple

import numpy as np
import torch

from src.control.trajectory import commanded_poses

MAX_PAIRS = 48
VALID_SELFSIM = 0.45  # a frame whose patch tokens are this alike on average is invalid, selected on held-out frames
AWAY_SELFSIM = 0.4  # stricter for the frames that judge a departure window: an unjudged window does not overrule the rotation
RETURN_CMD_DEG = 45.0     # commanded rotation away between two visits of a return pair
AWAY_MEASURED_DEG = 30.0  # measured rotation away for the camera to have left
AWAY_COVIS = 0.2          # covisibility with the first visit at or below which the view is out of sight
AWAY_SCAN = 16            # two-second windows checked per pair, those the command turned furthest first
TOKENS_HW = (252, 448)    # DINOv2 input, 18 x 32 patches of 14 px


def return_pairs(timeline: Sequence[Tuple[str, float]]) -> np.ndarray:
    """Pairs (M, 2) of the first visit (seconds) of a commanded pose and each later visit, at least 5 s apart, with
    the commanded view at least RETURN_CMD_DEG away for two consecutive seconds in between. The poses are the targets
    of a return: a pose whose consecutive visits lie inside those of another pose is passed on the way out and back
    of the same excursion and is not one. At most MAX_PAIRS, spread over the range of gaps."""
    times = np.arange(0, sum(sec for _, sec in timeline) + 1)
    poses = commanded_poses(timeline, times)
    keys = np.round(np.concatenate([poses[:, :3, 3], poses[:, :3, :3].reshape(len(times), 9)], axis=1), 6)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    departed = lambda a, b: b - a >= 5 and ((away := turned(poses[a], poses[a + 1:b]) >= RETURN_CMD_DEG)[:-1] & away[1:]).any()
    visits = {g: np.flatnonzero(group == g) for g in np.unique(group)}
    hops = np.array(sorted((a, b, g) for g, v in visits.items() for a, b in zip(v[:-1], v[1:]) if departed(a, b)),
                    dtype=int).reshape(-1, 3)
    # Each second belongs to one pose, so the sorted starts are strictly increasing.
    # A hop is nested exactly when an earlier hop ends later.
    ends = hops[:, 1]
    inside = ends < np.maximum.accumulate(ends)
    targets = sorted(set(hops[~inside, 2].tolist()))
    pairs = np.array(sorted((visits[g][0], b) for g in targets for b in visits[g][1:] if departed(visits[g][0], b)),
                     dtype=float).reshape(-1, 2)
    if len(pairs) > MAX_PAIRS:
        pairs = pairs[np.argsort(pairs[:, 1] - pairs[:, 0], kind="stable")]
        pairs = pairs[np.round(np.linspace(0, len(pairs) - 1, MAX_PAIRS)).astype(int)]
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return pairs


def turned(pose: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Rotation (degrees) of each of `poses` (N, 4, 4) away from `pose`."""
    cos = (np.einsum("ij,nij->n", pose[:3, :3], poses[:, :3, :3]) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def away_windows(timeline: Sequence[Tuple[str, float]], pair: np.ndarray) -> np.ndarray:
    """Starts (seconds) of the two-second windows of a pair in which the departure is checked: both seconds
    commanded at least RETURN_CMD_DEG away from the first visit, the furthest first, at most AWAY_SCAN."""
    a, b = int(pair[0]), int(pair[1])
    ang = turned(commanded_poses(timeline, [float(a)])[0], commanded_poses(timeline, np.arange(a + 1, b, dtype=float)))
    starts = np.flatnonzero((ang[:-1] >= RETURN_CMD_DEG) & (ang[1:] >= RETURN_CMD_DEG))
    starts = starts[np.argsort(-np.minimum(ang[starts], ang[starts + 1]), kind="stable")][:AWAY_SCAN]
    return starts + a + 1.0


def return_seconds(timeline: Sequence[Tuple[str, float]], end: float) -> Tuple[np.ndarray, list]:
    """The return pairs reached by `end` and the departure windows of each."""
    pairs = return_pairs(timeline)
    pairs = pairs[pairs[:, 1] <= end]
    return pairs, [away_windows(timeline, p) for p in pairs]


def measure_returns(pairs: np.ndarray, windows: list, frame, meter: "RevisitMeter", patches: "PatchTokens") -> dict:
    """measure.npz fields of the return pairs: ret_pairs (M, 2), ret_dist (M,) DreamSim of the two visits,
    ret_selfsim (M, 2) of the two frames, ret_away (M,) covisibility held while away (away_covis). `frame(t)` is the
    frame at second t."""
    tokens, sims = {}, {}

    def tok(t):
        if t not in tokens:
            tokens[t] = patches(frame(t)[None])[0]
            sims[t] = selfsim(tokens[t][None])[0]
        return tokens[t]

    def valid(t):
        tok(t)
        return sims[t] < AWAY_SELFSIM

    out = {"ret_pairs": pairs, "ret_dist": np.zeros(0), "ret_selfsim": np.zeros((0, 2)), "ret_away": np.zeros(0)}
    if len(pairs):
        out["ret_dist"] = meter(np.stack([frame(a) for a, _ in pairs]), np.stack([frame(b) for _, b in pairs]))
        out["ret_away"] = np.array([away_covis(tok, p, w, valid) for p, w in zip(pairs, windows)])
        for t in pairs.ravel():
            tok(t)
        out["ret_selfsim"] = np.array([[sims[a], sims[b]] for a, b in pairs])
    return out


class RevisitMeter:
    def __init__(self, cache_dir: str, device: str = "cuda"):
        from dreamsim import dreamsim

        self.dreamsim, self.preprocess = dreamsim(pretrained=True, cache_dir=cache_dir, device=device)
        self.device = device

    @torch.inference_mode()
    def __call__(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """DreamSim distance of each frame pair, frames (M, H, W, 3)."""
        from PIL import Image

        x = torch.cat([self.preprocess(Image.fromarray(a)) for a in first]).to(self.device)
        y = torch.cat([self.preprocess(Image.fromarray(b)) for b in second]).to(self.device)
        return self.dreamsim(x, y).cpu().numpy()


class PatchTokens:
    def __init__(self, weights: str, device: str = "cuda"):
        # DreamSim sets its own Torch Hub directory during initialization.
        hub = os.path.join(weights, "torch_hub")
        torch.hub.set_dir(hub)
        repo = os.path.join(hub, "facebookresearch_dinov2_main")
        self.dino = torch.hub.load(repo, "dinov2_vitb14", source="local").to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
        self.device = device

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        """Unit DINOv2 patch tokens (M, 18 * 32, 768) in half precision, frames (M, H, W, 3) at TOKENS_HW."""
        out = []
        for f in frames:
            x = (torch.from_numpy(f).permute(2, 0, 1).float().to(self.device) / 255 - self.mean) / self.std
            x = torch.nn.functional.interpolate(x[None], size=TOKENS_HW, mode="bilinear")
            out.append(torch.nn.functional.normalize(self.dino.forward_features(x)["x_norm_patchtokens"][0], dim=1).half())
        return torch.stack(out)


def selfsim(tokens: torch.Tensor) -> np.ndarray:
    """Mean cosine between the patch tokens of each frame (above VALID_SELFSIM: invalid)."""
    return tokens.float().mean(1).square().sum(1).cpu().numpy()


def covis(first: torch.Tensor, second: torch.Tensor) -> float:
    """Share of the patches of the first view that have a mutual nearest patch (cosine above 0.5) in the second at
    a place consistent with one RANSAC homography; NaN when fewer than 8 patches match."""
    import cv2

    width = TOKENS_HW[1] // 14
    sim = first.float() @ second.float().T
    ab, ba = sim.argmax(1), sim.argmax(0)
    i = torch.arange(len(first), device=sim.device)
    keep = (ba[ab] == i) & (sim[i, ab] > 0.5)
    if keep.sum() < 8:
        return float("nan")
    ia, ib = i[keep].cpu().numpy(), ab[keep].cpu().numpy()
    xa = np.stack([ia % width, ia // width], 1).astype(np.float32)
    xb = np.stack([ib % width, ib // width], 1).astype(np.float32)
    _, inliers = cv2.findHomography(xa, xb, cv2.RANSAC, 1.5)
    return float("nan") if inliers is None else float(inliers.sum()) / len(first)


def away_covis(tokens, pair: np.ndarray, windows: np.ndarray, valid) -> float:
    """Lowest covisibility with the first visit held over a two-second window of `windows` whose frames are valid,
    stopping at the first window out of sight; NaN when no window could be judged. `tokens(t)` and `valid(t)` give
    the tokens and the validity of the frame at second t."""
    first, low = tokens(pair[0]), float("nan")
    for t in windows:
        if not (valid(t) and valid(t + 1)):
            continue
        both = [covis(first, tokens(t)), covis(first, tokens(t + 1))]
        if np.isnan(both).any():
            continue
        held = max(both)
        low = held if np.isnan(low) else min(low, held)
        if low <= AWAY_COVIS:
            break
    return low
