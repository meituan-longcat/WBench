"""Compare signed pose, axis removed, and sign-flipped pose on the *same* pixels.
Depth is a nuisance parameter, eliminated by angular distance to a positive-depth ray cone.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), np.finfo(float).tiny)


def angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def rays(x, K):
    return unit(np.column_stack((x, np.ones(len(x)))) @ np.linalg.inv(K).T)


def residual(a, b, rot, delta):
    """Minimum angular reprojection error over positive scene depths."""
    # delta: center displacement expressed in the starting camera. rot: active C2W increment.
    u = rot.inv().apply(a)
    v = -rot.inv().apply(delta)
    if not np.any(v):
        return angle(u, b)
    v = unit(v)
    dot = u @ v
    side = v - dot[:, None] * u
    sn = np.linalg.norm(side, axis=1)
    side = unit(side)
    theta = np.arctan2(sn, dot)
    beta = np.clip(np.arctan2(np.sum(b * side, axis=1), np.sum(b * u, axis=1)), 0, theta)
    fit = np.cos(beta[:, None]) * u + np.sin(beta[:, None]) * side
    return np.where(
        sn > 32 * np.finfo(float).eps,
        angle(fit, b),
        np.minimum(angle(u, b), angle(v, b)),
    )


def grid_features(im, budget):
    # Approximate image-area measure, not the (highly nonuniform) density of detected features.
    h, w = im.shape
    nx = max(1, round(np.sqrt(budget * w / h)))
    ny = max(1, round(budget / nx))
    xx = np.linspace(0, w, nx + 1).round().astype(int)
    yy = np.linspace(0, h, ny + 1).round().astype(int)
    strength = cv2.cornerMinEigenVal(im, blockSize=3)
    out = []
    area = []
    for lo, hi in zip(yy, yy[1:]):
        for left, right in zip(xx, xx[1:]):
            patch = strength[lo:hi, left:right]
            _, m, _, loc = cv2.minMaxLoc(patch)
            if m > 0:
                out.append([left + loc[0], lo + loc[1]])
                area.append((hi - lo) * (right - left) / (w * h))
    return np.float32(out).reshape(-1, 1, 2), np.array(area)


def image_evidence(aa, bb, K1, K2, delta, v, axis, budget=192):
    p, area = grid_features(aa, budget)
    if not len(p):
        return False
    pp, ok, _ = cv2.calcOpticalFlowPyrLK(aa, bb, p, None)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(bb, aa, pp, None)
    valid = (
        (ok.ravel() > 0)
        & (ok2.ravel() > 0)
        & np.all(np.isfinite(pp[:, 0, :]), axis=1)
        & np.all(np.isfinite(back[:, 0, :]), axis=1)
    )
    x = p[valid, 0, :]
    y = pp[valid, 0, :]
    xb = back[valid, 0, :]
    if not len(x):
        return False
    a, b = rays(x, K1), rays(y, K2)
    obs = angle(a, rays(xb, K1))
    r = v @ axis
    raw, zero, opp = (
        residual(a, b, Rot.from_rotvec(w), delta) for w in (v, v - r * axis, v - 2 * r * axis)
    )
    identity = angle(rays(x, K2), b)
    # A screen-fixed layer is a common nuisance hypothesis (HUD, mask, border, stationary image).
    # Neutrals must not vote against the camera, or changing the size of a fixed overlay changes the verdict.
    gain = np.minimum(np.minimum(zero, opp), identity) - np.minimum(raw, identity)
    tol = 2 * obs + 64 * np.finfo(float).eps
    ballot = (gain > tol).astype(float) - (gain < -tol).astype(float)
    h, w = bb.shape
    inside = (y[:, 0] >= 0) & (y[:, 0] < w) & (y[:, 1] >= 0) & (y[:, 1] < h)
    quad = (x[:, 0] >= w / 2).astype(int) + 2 * (x[:, 1] >= h / 2)
    margin = np.bincount(quad, weights=area[valid] * inside * ballot, minlength=4)
    # Leave-one-region-out: if one quadrant could explain the whole preference, abstain.
    stable = float(margin.sum() - margin.max()) > 64 * np.finfo(float).eps
    return stable


def longest_support(spans, reverse, confirmed):
    """Fraction of the turn confirmed inside a single uninterrupted reverse run."""
    run = best = 0
    for span, negative, supported in zip(spans, reverse, confirmed):
        run = run + span * supported if negative else 0
        best = max(best, run)
    return float(best / spans.sum()) if spans.size else 0.0


# Axes of the VGGT OpenCV camera-to-world increment (not WBench's Euler labels).
ROTATION_AXES = {
    "up": [1, 0, 0],
    "down": [-1, 0, 0],
    "right": [0, 1, 0],
    "left": [0, -1, 0],
}


def rotation_evidence(action, frames, rotations, centers, intrinsics, capture):
    axis = next((ROTATION_AXES[a] for a in action.split("+") if a in ROTATION_AXES), None)
    if axis is None:
        return {}
    axis = np.asarray(axis)
    increments = (
        (rotations[:-1].inv() * rotations[1:]).as_rotvec() if len(frames) > 1 else np.empty((0, 3))
    )
    reverse = increments @ axis < 0
    spans = np.diff(frames)
    upper = longest_support(spans, reverse, reverse)
    confirmed = None
    if upper > 0.5:
        # VGGT's decoder puts the principal point at the image midpoint.
        size = tuple(np.rint(2 * intrinsics[0, [0, 1], [2, 2]]).astype(int))
        need = sorted(set(frames[:-1][reverse]) | set(frames[1:][reverse]))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(need[0]))
        images = {}
        needed = set(need)
        for index in range(need[0], need[-1] + 1):
            if not capture.grab():
                raise ValueError(f"cannot decode source frame {index}")
            if index in needed:
                ok, bgr = capture.retrieve()
                if not ok:
                    raise ValueError(f"cannot retrieve source frame {index}")
                images[index] = cv2.resize(
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
                    size,
                    interpolation=cv2.INTER_AREA,
                )
        supported = np.zeros_like(reverse)
        for j in np.flatnonzero(reverse):
            delta = rotations[j].inv().apply(centers[j + 1] - centers[j])
            supported[j] = image_evidence(
                images[frames[j]],
                images[frames[j + 1]],
                intrinsics[j],
                intrinsics[j + 1],
                delta,
                increments[j],
                axis,
            )
        confirmed = longest_support(spans, reverse, supported)
    return dict(
        rotation_pose_fraction=upper,
        rotation_confirmed_fraction=confirmed,
        rotation_reverse_loss=max(0.0, 2 * confirmed - 1) if confirmed is not None else 0.0,
    )
