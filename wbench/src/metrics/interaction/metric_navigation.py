"""Opt-in metric-gated, direction-aware NavScore. Scores and losses are in [0, 1]."""

import json
from math import fsum
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .navigation_trajectory import (
    ACTION_TO_MOTION,
    evaluate_navigation,
    normalize_action,
)
from .rotation_evidence import rotation_evidence

from .navigation_protocol import METRIC_NAV_PROTOCOL as PROTOCOL, NAV_ACTIONS

WASD = {k: np.array(ACTION_TO_MOTION[k]["translation"]) for k in "WASD"}


def interpolate(indices, data, at):
    flat = data.reshape(len(indices), -1)
    return np.stack([np.interp(at, indices, col) for col in flat.T], axis=-1).reshape(
        (len(at),) + data.shape[1:]
    )


def half_second_grid(first, last, fps):
    return np.linspace(first, last, max(1, round((last - first) / (fps * 0.5))) + 1)


def stationarity(centers, fps):
    """None means the 1 s statistic is unavailable and the radius cannot decide."""
    radius = float(np.percentile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 90))
    delta = centers[-1] - centers[0]
    net = float(np.linalg.norm(delta))
    if len(centers) - 1 < fps:
        return dict(
            still=None if radius < 0.05 else False,
            net_m=net,
            radius_p90_m=radius,
            displacement_1s_p90_m=None,
            sustained=False,
        )
    # Use actual presentation times for fractional frame rates.
    if abs(fps - round(fps)) < 1e-5:
        fps = round(fps)
        steps = centers[fps:] - centers[:-fps]
    else:
        frames = np.arange(len(centers))
        start = frames[frames + fps <= frames[-1]]
        steps = interpolate(frames, centers, start + fps) - centers[start]
    p90 = float(np.percentile(np.linalg.norm(steps, axis=1), 90))
    ix = np.rint(half_second_grid(0, len(centers) - 1, fps)).astype(int)
    spans = np.diff(ix) / fps
    disp = np.diff(centers[ix], axis=0)
    lengths = np.linalg.norm(disp, axis=1)
    proj = disp @ (delta / max(net, 1e-12))
    aligned = (proj >= spans * 0.01) & (proj >= lengths * np.cos(np.pi / 4))
    run = best = 0
    for passes, frames in zip(aligned, np.diff(ix)):
        run = run + frames if passes else 0
        best = max(run, best)
    straight = float(net / max(lengths.sum(), 1e-12))
    share = float(np.diff(ix)[aligned].sum() / (ix[-1] - ix[0]))
    sustained = bool(net >= 0.05 and straight >= 0.8 and share >= 0.75 and best / fps >= 2)
    return dict(
        still=bool(p90 < 0.05 and radius < 0.05 and not sustained),
        net_m=net,
        radius_p90_m=radius,
        displacement_1s_p90_m=p90,
        sustained=sustained,
        straightness=straight,
        aligned_fraction=share,
        longest_run_s=float(best / fps),
    )


def cap_scores(base, turns):
    t0 = 1 - base["nATE_t"] if base["nATE_t"] is not None else None
    r0 = 1 - base["nATE_r"]
    # Every scored navigation turn is in the denominator, including compound keys.
    n = len(turns)
    wasd = [t["direction_score"] for t in turns if t["action"] in WASD]
    t_limit = (n - len(wasd) + fsum(wasd)) / n if t0 is not None else None
    r_limit = 1 - sum(t.get("rotation_reverse_loss", 0) for t in turns) / n
    translation = min(t0, t_limit) if t0 is not None else None
    rotation = min(r0, r_limit)
    accuracy = None if translation is None else (translation + rotation) / 2
    cons = base["consistency"]
    return dict(
        accuracy=accuracy,
        consistency=cons,
        NavScore=None if accuracy is None or cons is None else (accuracy + cons) / 2,
        translation=translation,
        rotation=rotation,
        translation_ceiling=t_limit,
        rotation_ceiling=r_limit,
        uncapped=base,
    )


def evaluate_metric_navigation(video, case, pose_dir, turn_frames=None):
    """Score one source encode and its full-clip VGGT-Omega/MoGe2 cache."""
    pose_dir = Path(pose_dir)
    meta = json.loads((pose_dir / "metric_scale.json").read_text())
    with np.load(pose_dir / "vggt_pose.npz", allow_pickle=False) as z:
        ix = z["source_frame_indices"]
        ext = z["extrinsics_w2c"].astype(float)
        centers = z["camera_centers_vggt"].astype(float)
        meters = z["camera_centers_metric_m"].astype(float)
        intrinsics = z["intrinsics"].astype(float)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open source video: {video}")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        scale = float(meta["metric_scale_m_per_vggt_unit"])
        if not (
            fps > 0
            and abs(meta["video_fps"] - fps) < 1e-4
            and len(ix) >= 2
            and ix[0] == 0
            and ix[-1] == n - 1
            and np.all(np.diff(ix) > 0)
            and np.isfinite(scale)
            and scale > 0
            and np.allclose(meters, centers * scale, atol=2e-5)
        ):
            raise ValueError("pose cache must cover this video, with matching FPS and metric scale")
        matrix = ext[:, :, :3].transpose(0, 2, 1)
        if not np.allclose(centers, -(matrix @ ext[:, :, 3, None])[:, :, 0], atol=4e-6):
            raise ValueError("camera centers disagree with world-to-camera extrinsics")
        orient = Slerp(ix, Rotation.from_matrix(matrix))
        frames = np.arange(n)
        poses = np.repeat(np.eye(4)[None], n, axis=0)
        poses[:, :3, :3] = orient(frames).as_matrix()
        poses[:, :3, 3] = interpolate(ix, centers, frames)
        metric = interpolate(ix, meters, frames)
        actions = [t["action"] for t in case["interactions"]]
        if not actions:
            raise ValueError("no interaction turns")
        cuts = (
            turn_frames
            if turn_frames is not None
            else [j * (n // len(actions)) for j in range(len(actions) + 1)]
        )
        if (
            len(cuts) != len(actions) + 1
            or any(type(i) is not int for i in cuts)
            or cuts[0] < 0
            or cuts[-1] > n
            or any(a >= b for a, b in zip(cuts, cuts[1:]))
        ):
            raise ValueError("expected one increasing source-frame boundary per turn plus the end")
        perspective = case["settings"]["perspective"]
        if perspective not in ("first_person", "third_person"):
            raise ValueError(f"unknown perspective: {perspective}")
        turns, bounds, unknown = [], [], []
        for j, (act, left, right) in enumerate(zip(actions, cuts, cuts[1:]), 1):
            if act not in NAV_ACTIONS:
                continue
            bounds.append((left, right))
            t = dict(turn=j, action=act, start_frame=left, end_frame=right)
            t.update(stationarity(metric[left:right], fps))
            if (
                ACTION_TO_MOTION[normalize_action(act)]["translation"] is None
                and perspective == "first_person"
            ):
                t["still"] = None  # not applicable, not missing
            elif t["still"] is None:
                unknown.append(j)
            if act in WASD:
                at = half_second_grid(left, right - 1, fps)
                path = interpolate(ix, meters, at)
                path = (path - path[0]) @ poses[left, :3, :3]
                length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                progress = float(path[-1] @ WASD[act])
                t.update(
                    direction_score=None
                    if t["still"] is None
                    else 0.0
                    if t["still"] or length < 1e-9
                    else float(np.clip(progress / length, 0, 1)),
                    progress_m=progress,
                    path_length_m=length,
                )
            if any(a in ("up", "down", "left", "right") for a in act.split("+")):
                at = np.unique(np.r_[left, ix[(ix > left) & (ix < right - 1)], right - 1])
                t.update(
                    rotation_evidence(
                        act,
                        at,
                        orient(at),
                        interpolate(ix, centers, at),
                        interpolate(ix, intrinsics, at),
                        cap,
                    )
                )
            turns.append(t)
        if not turns:
            raise ValueError("no scored navigation turns")
        base = evaluate_navigation(
            poses,
            bounds,
            [t["action"] for t in turns],
            perspective,
            static_override=[t["still"] for t in turns],
        )
        if unknown:
            for key in ("accuracy", "NavScore", "nATE_t", "ATE_t"):
                base[key] = None
        return dict(
            protocol=PROTOCOL,
            **cap_scores(base, turns),
            turns=turns,
            scale_m_per_native_unit=scale,
            fps=fps,
            frame_count=n,
            bounds_source="provided" if turn_frames is not None else "uniform",
            unscored_accuracy_turns=unknown,
        )
    finally:
        cap.release()
