"""Control: does the camera move the way the script commands, step by step?

Works on relative camera motion over short steps (one step = 1 / hz seconds),
so nothing depends on stitching a long trajectory. All relative poses are 4x4
"pose of camera i+1 in the frame of camera i", OpenCV axes.

What a model is held to depends on what its interface can express:
  pose-conditioned models receive the exact commanded pose, so they must turn at
  the commanded rate (gains fixed to 1);
  key-conditioned models only receive which keys are held and turn at their own
  rate, so commanded turn rates are scaled by the model's calibrated yaw / pitch gain
  (measured once on the L0 calibration cases) and must stay at that rate for the
  whole session.
Translation has no absolute scale in a generated video, so its direction is
compared exactly and its magnitude relative to the model's calibrated walking
speed (in units of scene depth per second), scaled by the commanded speed.
"""
from typing import Dict, List, Sequence

import numpy as np

from src.control.actions import SPEED, Action
from src.control.trajectory import commanded_poses

ROT_TOL_DEG = 3.0   # per second, absolute floor
ROT_TOL_REL = 0.3   # of the expected turn rate
DIR_COS_MIN = 0.7   # translation direction
SPEED_MIN = 0.3     # of the calibrated walking speed, when walking is commanded
SPEED_IDLE = 0.15   # of the calibrated walking speed, when it is not
SEGMENT_S = 10.0    # RRE / RTE: relative errors over segments of this length
SEGMENT_WALK = 0.2  # RTE only on segments whose commanded displacement is at least this share of full speed
SPEED_GAP_S = 10.0  # speed error: compare walking runs that start at most this long after the previous one ends
SPEED_RUN_S = 1.0   # and that each last at least this long
SPEED_MAX_ERR = 4.0  # log2 speed error of a run against a run with no measured motion (a 16x mismatch caps here)


def relative(poses: np.ndarray) -> np.ndarray:
    """Step-to-step relative poses of a camera-to-world trajectory, (N-1, 4, 4)."""
    return np.linalg.inv(poses[:-1]) @ poses[1:]


def commanded_steps(timeline, times: Sequence[float]) -> np.ndarray:
    return relative(commanded_poses(timeline, times))


def angles(rel: np.ndarray) -> np.ndarray:
    """(yaw, pitch, roll) in degrees per step; yaw right, pitch up and roll clockwise are positive."""
    r = rel[:, :3, :3]
    yaw = np.arctan2(r[:, 0, 2], r[:, 2, 2])
    pitch = -np.arcsin(np.clip(r[:, 1, 2], -1, 1))
    roll = np.arctan2(r[:, 1, 0], r[:, 1, 1])
    return np.degrees(np.stack([yaw, pitch, roll], axis=1))


def expected_steps(timeline, times: Sequence[float], yaw_gain: float, pitch_gain: float) -> np.ndarray:
    """Steps of the commanded trajectory with every turn and tilt rate scaled by the model's gains."""
    scaled = [(Action(a.fwd, a.right, a.up, a.yaw * yaw_gain, a.pitch * pitch_gain), sec) for a, sec in timeline]
    return commanded_steps(scaled, times)


def rotation_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geodesic angle in degrees between two sets of relative rotations."""
    cos = (np.einsum("nij,nij->n", a[:, :3, :3], b[:, :3, :3]) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def step_table(cmd: np.ndarray, exp: np.ndarray, est: np.ndarray, est_depth: np.ndarray, hz: float) -> Dict[str, np.ndarray]:
    """Per-step commanded, expected and measured motion, in per-second units.

    est_depth: median scene depth of the window each estimated step came from, in
    the same units as the estimated translations.
    """
    exp_t, est_t = exp[:, :3, 3], est[:, :3, 3]
    exp_len, est_len = np.linalg.norm(exp_t, axis=1), np.linalg.norm(est_t, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.einsum("ni,ni->n", exp_t, est_t) / (exp_len * est_len)
    identity = np.broadcast_to(np.eye(4), cmd.shape)
    return {
        "cmd_angles": angles(cmd) * hz,
        "est_angles": angles(est) * hz,
        "rot_err": rotation_error(exp, est) * hz,
        "exp_turn": rotation_error(exp, identity) * hz,
        "cmd_moving": exp_len > 1e-9,
        "cmd_speed": exp_len * hz / SPEED,
        "dir_cos": cos,
        "est_speed": est_len / est_depth * hz,
    }


def step_correct(table: Dict[str, np.ndarray], walk_speed: float) -> np.ndarray:
    """Whether each step follows its command in rotation, direction and motion magnitude."""
    rotation_ok = table["rot_err"] <= np.maximum(ROT_TOL_DEG, ROT_TOL_REL * table["exp_turn"])
    speed = table["est_speed"] / walk_speed
    moving = (table["dir_cos"] >= DIR_COS_MIN) & (speed >= SPEED_MIN * table["cmd_speed"])
    return rotation_ok & np.where(table["cmd_moving"], moving, speed <= SPEED_IDLE)


def calibrate(tables: List[Dict[str, np.ndarray]]) -> Dict[str, float]:
    """Native yaw / pitch gain and walking speed from L0 calibration tables (gains 1 when measured)."""
    cmd = np.concatenate([t["cmd_angles"] for t in tables])
    est = np.concatenate([t["est_angles"] for t in tables])
    moving = np.concatenate([t["cmd_moving"] for t in tables])
    speed = np.concatenate([t["est_speed"] for t in tables])
    yawing = (np.abs(cmd[:, 0]) > 1e-6) & ~moving
    pitching = np.abs(cmd[:, 1]) > 1e-6
    walking = moving & (np.abs(cmd[:, :2]).max(axis=1) < 1e-6)
    cmd_speed = np.concatenate([t["cmd_speed"] for t in tables])
    return {
        "yaw_gain": float(np.median(est[yawing, 0] / cmd[yawing, 0])),
        "pitch_gain": float(np.median(est[pitching, 1] / cmd[pitching, 1])),
        "walk_speed": float(np.nanmedian(speed[walking] / cmd_speed[walking])),
    }


def summarize(table: Dict[str, np.ndarray], correct: np.ndarray, step_times: np.ndarray, duration: float) -> Dict:
    """Session-level control numbers over the produced steps. step_times: start time of each measured step in seconds.

    Motion accuracy is the share of correct steps among those that command a turn or a walk; idle drift the mean
    rotation error during commanded holds (deg/s); per-minute accuracy per commanded class is None for minutes the
    model never produced, so that changes over the session are not driven by what the script asks for at that minute.
    """
    hz = 1.0 / (step_times[1] - step_times[0])
    minutes = np.arange(int(np.ceil(duration / 60)))
    produced = (np.arange(len(correct)) / hz // 60).astype(int)
    turning = table["exp_turn"] > 1e-6
    classes = {"turn": turning & ~table["cmd_moving"], "walk": table["cmd_moving"],
               "idle": ~turning & ~table["cmd_moving"]}
    by_class = {name: [float(correct[mask & (produced == m)].mean()) if (mask & (produced == m)).any() else None
                       for m in minutes] for name, mask in classes.items()}
    idle = classes["idle"]
    return {
        "accuracy_motion": float(correct[~idle].mean()),
        "idle_drift_deg_per_s": float(table["rot_err"][idle].mean()) if idle.any() else None,
        "accuracy_by_minute_class": by_class,
    }


def segment_errors(cmd: np.ndarray, est: np.ndarray, est_depth: np.ndarray, hz: float) -> Dict[str, List[float]]:
    """Relative rotation and translation errors (RRE, RTE) over consecutive SEGMENT_S segments of the produced steps.

    Each segment starts from the commanded pose, so an error early in the session does not carry over and estimator
    drift stays bounded on hour-long sessions. RRE is the geodesic angle between the measured and the commanded
    rotation from the segment start, averaged over every step of the segment so that errors which cancel by its end
    still count, at the commanded turn rates (no calibrated gain, no alignment). RTE is the angle
    between the measured and the commanded displacement over segments that walk, which needs no scale: each measured
    step is in units of its window's scene depth.
    """
    k = int(round(SEGMENT_S * hz))
    step = est.copy()
    step[:, :3, 3] /= est_depth[:, None]
    rre, rte = [], []
    for s in range(0, len(est) - k + 1, k):
        c, e = chained(cmd[s:s + k]), chained(step[s:s + k])
        rre.append(float(rotation_error(e, c).mean()))
        c, e = c[-1], e[-1]
        a, b = c[:3, 3], e[:3, 3]
        if np.linalg.norm(a) >= SEGMENT_WALK * SPEED * SEGMENT_S:
            cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            rte.append(float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
    return {"rre": rre, "rte": rte}


def speed_errors(cmd: np.ndarray, est: np.ndarray, est_depth: np.ndarray, hz: float) -> List[float]:
    """Relative speed error |log2((measured speed ratio) / (commanded speed ratio))| between each walking run, a maximal
    run of steps with one commanded translation, and the previous run when it ended at most SPEED_GAP_S earlier. Speeds
    are in units of scene depth, so a ratio of nearby runs needs no absolute scale and a model that walks one way faster
    than the other or ignores a walk is caught even when the direction, and so RTE, is right."""
    t = cmd[:, :3, 3]
    speed = np.linalg.norm(est[:, :3, 3], axis=1) / est_depth
    starts = np.flatnonzero(np.any(np.abs(np.diff(t, axis=0)) > 1e-9, axis=1)) + 1
    bounds = np.concatenate([[0], starts, [len(t)]])
    runs = [(a, b) for a, b in zip(bounds[:-1], bounds[1:])
            if np.linalg.norm(t[a]) > 1e-9 and b - a >= SPEED_RUN_S * hz]
    errors = []
    for (a0, a1), (b0, b1) in zip(runs[:-1], runs[1:]):
        if b0 - a1 > SPEED_GAP_S * hz or np.isnan(speed[a0:a1]).all() or np.isnan(speed[b0:b1]).all():
            continue  # far apart, or a run without depth is unmeasured
        a, b = np.nanmean(speed[a0:a1]), np.nanmean(speed[b0:b1])
        if min(a, b) == 0:
            errors.append(SPEED_MAX_ERR)
            continue
        e = abs(np.log2(b / a / (np.linalg.norm(t[b0]) / np.linalg.norm(t[a0]))))
        errors.append(float(min(e, SPEED_MAX_ERR)))
    return errors


def chained(rel: np.ndarray) -> np.ndarray:
    """Poses after each of the steps `rel`, relative to the pose before the first."""
    out = np.empty_like(rel)
    out[0] = rel[0]
    for i in range(1, len(rel)):
        out[i] = out[i - 1] @ rel[i]
    return out
