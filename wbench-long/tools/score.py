"""The 15 WBench-Long metrics of a model, over the whole split and per tier.

    python tools/score.py --model <name> [--split full] [--seed 0] [--runs work_dirs]

Reads, from work_dirs/<model>/seed<k>, <split>_results.json of main.py and, per session, controls.npz
(tools/excess.py), judge.npz (tools/judge_sessions.py) and stability.npz (tools/stability_sessions.py), and the
timing sessions from work_dirs/<model>/seed100 (README). Control and visual numbers are means over sessions; revisit
shares are taken per session over its planned return pairs and averaged over the sessions that have any.
Writes <split>_scores.json next to the results and prints the table, two decimals as in the paper.

    Control Fidelity    RRE (deg), RTE (deg), Speed (log2 error), Idle (deg/s)                 lower is better
    World Consistency   Revisit Success (%), Revisit Excess (points), Closed (%)               higher is better
                        Geometry (MEt3R x100), Drift (%)                                       lower is better
    Visual Quality      Quality (x100)                                                         higher is better
                        Degradation (Quality x100), Collapse (%)                               lower is better
    Efficiency          Runtime (s per generated s), Latency (P95 chunk s), Memory (peak GB)   lower is better
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import REV_DIST  # noqa: E402
from src.control.session import TIERS  # noqa: E402
from src.metrics.memory import VALID_SELFSIM  # noqa: E402

TAIL = 0.2       # Degradation compares the segments that start in the first and in the last TAIL of a session
COLLAPSED = 0.7  # a segment whose collapse probability exceeds this has collapsed
OVERLAP = 0.3    # a MEt3R pair whose two frames share less than this share of pixels shows no common content: 1
COLUMNS = ["excess", "rre", "rte", "speed", "idle", "revisit", "closed", "geometry", "drift", "quality", "degradation",
           "collapse", "runtime", "latency", "memory"]


def session(r, run):
    """Per-session values: control and revisit flags of main.py, the off-view controls of its return pairs, and the
    d3-mini and MEt3R scores of its segments."""
    m, c = r["memory"], r["control"]
    z = np.load(os.path.join(run, r["id"], "controls.npz"))
    left = {tuple(p): bool(x) for p, x in zip(m["pairs"], m["left"])}
    passed = {tuple(p): bool(x and y) for p, x, y in zip(m["pairs"], m["left"], m["close"])}
    pairs = [tuple(p) for p in z["pairs"].tolist()]
    d, st = np.load(os.path.join(run, r["id"], "judge.npz")), np.load(os.path.join(run, r["id"], "stability.npz"))
    start, q = d["start"], d["quality"]
    met3r = np.where(st["overlap"] < OVERLAP, 1.0, st["met3r"])[st["moved"] & st["valid"]]
    return {"tier": r["tier"], "rre": c["rre_deg"], "rte": c["rte_deg"], "speed": c["speed_error"],
            "idle": c["idle_drift_deg_per_s"],
            **{k: np.array(m[k], bool) for k in ("left", "close", "returned")},
            "ret": np.array([passed[p] for p in pairs], bool),
            "ctl": np.array([left[p] for p in pairs], bool) & (z["dist"] <= REV_DIST) & (z["selfsim"] < VALID_SELFSIM).all(1),
            "quality": float(q.mean()),
            "degradation": float(q[start <= TAIL * start[-1]].mean() - q[start >= (1 - TAIL) * start[-1]].mean()),
            "collapse": float(np.mean(d["collapse"] > COLLAPSED)), "drift": float(d["drift"].mean()),
            "geometry": float(met3r.mean()) if len(met3r) else None}


def mean(sessions, key):
    v = [s[key] for s in sessions if s[key] is not None]
    return float(np.mean(v)) if v else np.nan


def pooled(sessions, flag):
    """Share of the planned pairs of a session that pass, averaged over the sessions that have pairs."""
    shares = [flag(s).mean() for s in sessions if len(s["close"])]
    return float(np.mean(shares)) if shares else np.nan


def metrics(sessions):
    rows = [s for s in sessions if len(s["ret"])]  # sessions whose return pairs have off-view controls
    return {"sessions": len(sessions),
            "excess": 100 * float(np.mean([s["ret"].mean() - s["ctl"].mean() for s in rows])) if rows else np.nan,
            **{k: mean(sessions, k) for k in ("rre", "rte", "speed", "idle")},
            "revisit": 100 * pooled(sessions, lambda s: s["left"] & s["close"]),
            "closed": 100 * pooled(sessions, lambda s: s["left"] & s["close"] & s["returned"]),
            **{k: 100 * mean(sessions, k) for k in ("geometry", "drift", "quality", "degradation", "collapse")}}


def timing(run):
    """Runtime (compute seconds per generated second), 95th percentile of the chunk compute time (s) and peak GPU
    memory (GB) over the timing sessions, run alone on one GPU; NaN without them."""
    rtf, chunks, peak = [], [], []
    for log_file in sorted(glob.glob(os.path.join(run, "*", "log.json"))):
        with open(log_file) as f:
            log = json.load(f)
        compute = [c["seconds"] for c in log["chunks"]]
        rtf.append(sum(compute) / ((log["frames"] - 1 + log["lead_frames"]) / log["fps"]))
        chunks += compute
        peak.append(log["peak_gpu_mb"] / 1024)
    if not rtf:
        return dict.fromkeys(("runtime", "latency", "memory"), np.nan)
    return {"runtime": float(np.mean(rtf)), "latency": float(np.percentile(chunks, 95)), "memory": float(max(peak))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="full", help="the split main.py scored")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", default="work_dirs", help="output root of generate.py")
    args = parser.parse_args()
    run = os.path.join(args.runs, args.model, f"seed{args.seed}")
    name = os.path.basename(args.split)[:-4] if args.split.endswith(".txt") else args.split
    with open(os.path.join(run, f"{name}_results.json")) as f:
        sessions = [session(r, run) for r in json.load(f)]
    scores = {"all": {**metrics(sessions), **timing(os.path.join(args.runs, args.model, "seed100"))}}
    for tier in TIERS:
        if any(s["tier"] == tier for s in sessions):
            scores[tier] = metrics([s for s in sessions if s["tier"] == tier])
    scores = {g: {k: None if isinstance(v, float) and np.isnan(v) else v for k, v in s.items()} for g, s in scores.items()}
    with open(os.path.join(run, f"{name}_scores.json"), "w") as f:
        json.dump(scores, f, indent=1)

    print(f"{'':6}{'sessions':>9}" + "".join(f"{k:>12}" for k in COLUMNS))
    for group, s in scores.items():
        cells = ["--" if s.get(k) is None else f"{s[k] + 0.0:.2f}" for k in COLUMNS]
        print(f"{group:6}{s['sessions']:>9}" + "".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    main()
