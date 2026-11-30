"""Score the sessions of a model from their measurements (tools/measure.py).

    python main.py --model <name> [--split full] [--data data] [--seed 0] [--runs work_dirs]

Needs work_dirs/<model>/seed<k>/<id>/log.json and measure.npz for every session of the split, and of the L0
calibration sessions under seed0 unless --calibration is given. Writes, next to the sessions,
    calibration.json        the model's native turn gains and walking speed, measured on the L0 sessions
    <split>_results.json    per-session control and revisit fields (tools/score.py pools them into the metrics)
"""
import argparse
import json
import os

import numpy as np

from src.cases import SPLITS, load_cases
from src.control.session import timeline
from src.control.trajectory import commanded_poses, pose_distance
from src.metrics.control import (calibrate, commanded_steps, expected_steps, segment_errors, speed_errors, step_correct,
                                 step_table, summarize)
from src.metrics.memory import AWAY_COVIS, AWAY_MEASURED_DEG, VALID_SELFSIM, return_pairs

REV_DIST = 0.1           # DreamSim distance below which a revisit shows the same view
RETURN_CLOSE_DEG = 20.0  # verified return: measured rotation between the two visits at most this
TRANS_CLOSE = 0.12       # and measured displacement between them at most this share of the distance walked


def control_table(case, m, calib):
    times = m["times"]
    path = timeline(case["interactions"])
    cmd = commanded_steps(path, times)
    exp = expected_steps(path, times, calib["yaw_gain"], calib["pitch_gain"])
    return step_table(cmd, exp, m["rel"], m["depth"], 1.0 / (times[1] - times[0]))


def chained(rel):
    """Prefix products of step rotations: P[k] = R_0 ... R_{k-1}, so the rotation over steps [i, j) is P[i]^T P[j]."""
    out = np.empty((len(rel) + 1, 3, 3))
    out[0] = np.eye(3)
    for k, r in enumerate(rel[:, :3, :3]):
        out[k + 1] = out[k] @ r
    return out


def geodesic_deg(R):
    """Rotation angle (degrees) of each rotation in R (N, 3, 3)."""
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def score_case(case, m, calib):
    times, duration = m["times"], case["duration"]
    table = control_table(case, m, calib)
    correct = step_correct(table, calib["walk_speed"])
    out = {"id": case["id"], "tier": case["tier"], "type": case["type"], "category": case["settings"]["category"],
           "style": case["settings"]["style"], "control": summarize(table, correct, times[:-1], duration)}
    cmd = commanded_steps(timeline(case["interactions"]), times)
    seg = segment_errors(cmd, m["rel"], m["depth"], 1.0 / (times[1] - times[0]))
    speed = speed_errors(cmd, m["rel"], m["depth"], 1.0 / (times[1] - times[0]))
    out["control"]["rre_deg"] = float(np.mean(seg["rre"])) if seg["rre"] else None
    out["control"]["rte_deg"] = float(np.mean(seg["rte"])) if seg["rte"] else None
    out["control"]["speed_error"] = float(np.median(speed)) if speed else None

    # every return the full session asks for (src.metrics.memory.return_pairs); those the model never reached fail.
    # The camera left when its measured rotation away from the first visit reached AWAY_MEASURED_DEG and no judged
    # departure window still showed the first view (ret_away above AWAY_COVIS; an unjudged window does not overrule
    # the rotation). A pair succeeds when the camera left, both frames hold a scene layout (VALID_SELFSIM) and their
    # DreamSim distance is at most REV_DIST. It is a verified return when the camera left and the measured rotation
    # and displacement between the visits close, which catches drift, dropped turns and walks not retraced;
    # consistency is judged on verified returns only.
    path = timeline(case["interactions"])
    pairs = return_pairs(path)
    start = commanded_poses(path, [0.0])[0]
    measured = {tuple(p): k for k, p in enumerate(m["ret_pairs"].tolist())}
    step_t = times[:-1]
    hz = 1.0 / (times[1] - times[0])
    est_rot = chained(m["rel"])
    unit_t = m["rel"][:, :3, 3] / m["depth"][:, None]
    fields = {key: [] for key in ("initial", "since_last", "reached", "left", "returned", "gate", "away_deg",
                                  "away_covis", "closure_deg", "displacement", "valid", "close", "dist")}
    for a, b in pairs.tolist():
        trans, rot = pose_distance(commanded_poses(path, [a])[0], start)
        fields["initial"].append(trans < 1e-4 and rot < 1e-3)
        fields["since_last"].append(float(b - a))  # since the first visit of the pose
        k = measured.get((a, b))
        fields["reached"].append(k is not None)
        if k is None:
            for key in ("left", "returned", "close"):
                fields[key].append(False)
            for key in ("gate", "away_deg", "away_covis", "closure_deg", "displacement", "valid", "dist"):
                fields[key].append(None)
            continue
        i, j = int(round(a * hz)), int(round(b * hz))
        turned = geodesic_deg(np.einsum("ji,njk->nik", est_rot[i], est_rot[i:j + 1]))
        covis = float(m["ret_away"][k])
        left = bool(turned.max() >= AWAY_MEASURED_DEG and not covis > AWAY_COVIS)  # NaN: no window judged
        walked = np.flatnonzero((step_t >= a) & (step_t < b) & table["cmd_moving"])
        # measured displacement between the visits, in units of the distance walked: every step's
        # translation (in its window's scene depths) is rotated into the frame of the first visit
        ratio = 0.0
        if len(walked):
            seg = np.einsum("nij,nj->ni", est_rot[i].T[None] @ est_rot[walked], unit_t[walked])
            ratio = np.linalg.norm(seg.sum(0)) / np.linalg.norm(seg, axis=1).sum()
        gate = [left, bool(turned[-1] <= RETURN_CLOSE_DEG), bool(ratio <= TRANS_CLOSE)]  # 0 / 0 fails
        valid = bool(m["ret_selfsim"][k].max() < VALID_SELFSIM)
        dist = float(m["ret_dist"][k])
        fields["left"].append(left)
        fields["returned"].append(all(gate))
        fields["gate"].append(gate)
        fields["away_deg"].append(float(turned.max()))
        fields["away_covis"].append(None if np.isnan(covis) else covis)
        fields["closure_deg"].append(float(turned[-1]))
        fields["displacement"].append(None if np.isnan(ratio) else float(ratio))
        fields["valid"].append(valid)
        fields["dist"].append(dist)
        fields["close"].append(valid and dist <= REV_DIST)
    out["memory"] = {"pairs": pairs.tolist(), **fields}
    return out


def calibrate_run(data, run):
    """Native turn gains and walking speed from the L0 sessions of `run`; a pose-conditioned model keeps gains of 1."""
    sessions = [(case, np.load(os.path.join(run, case["id"], "measure.npz"))) for case in load_cases(data, "L0")]
    identity = {"yaw_gain": 1.0, "pitch_gain": 1.0, "walk_speed": 1.0}
    calib = calibrate([control_table(case, m, identity) for case, m in sessions])
    with open(os.path.join(run, sessions[0][0]["id"], "log.json")) as f:
        if json.load(f)["control"] == "pose":
            calib.update(yaw_gain=1.0, pitch_gain=1.0)
    return calib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="full", help=f"one of {', '.join(SPLITS)}, or a text file of session ids")
    parser.add_argument("--data", default="data", help="dataset root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", default="work_dirs", help="output root of generate.py")
    parser.add_argument("--calibration", help="a saved calibration.json instead of measuring the L0 sessions")
    parser.add_argument("--out", help="output directory (default: work_dirs/<model>/seed<k>)")
    args = parser.parse_args()
    root = os.path.join(args.runs, args.model, f"seed{args.seed}")
    out = args.out or root
    os.makedirs(out, exist_ok=True)

    if args.calibration:  # calibration is frozen: by default the L0 sessions of seed 0
        with open(args.calibration) as f:
            calib = json.load(f)
    else:
        calib = calibrate_run(args.data, os.path.join(args.runs, args.model, "seed0"))
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(calib, f, indent=1)

    results = [score_case(case, np.load(os.path.join(root, case["id"], "measure.npz")), calib)
               for case in load_cases(args.data, args.split)]
    name = os.path.basename(args.split)[:-4] if args.split.endswith(".txt") else args.split
    with open(os.path.join(out, f"{name}_results.json"), "w") as f:
        json.dump(results, f)
    print(f"{len(results)} sessions -> {os.path.join(out, f'{name}_results.json')}")


if __name__ == "__main__":
    main()
