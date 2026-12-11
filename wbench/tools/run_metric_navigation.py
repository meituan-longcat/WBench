"""Score Navi videos with metric stationarity and signed motion evidence."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics.interaction.metric_navigation import (
    NAV_ACTIONS,
    PROTOCOL,
    evaluate_metric_navigation,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="WBench submission containing videos/",
    )
    ap.add_argument("--cases-dir", type=Path, default=ROOT / "data/cases")
    ap.add_argument("--pose-root", type=Path, help="cache with one subdirectory per numeric case ID")
    ap.add_argument(
        "--turns",
        type=Path,
        help="use these recorded frame boundaries instead of the submission's turns.json",
    )
    ap.add_argument("--case-id", type=int, nargs="+", help="score only the specified cases")
    ap.add_argument(
        "--vggt-checkpoint",
        type=Path,
        help="VGGT-Omega 1B 512 checkpoint; required for uncached videos",
    )
    ap.add_argument(
        "--moge-checkpoint",
        type=Path,
        help="MoGe2 ViT-L normal checkpoint; required for uncached videos",
    )
    ap.add_argument("--device", default="cuda:0", help="used only when extracting poses")
    args = ap.parse_args()
    cache = args.pose_root or args.model_dir / "vggt_omega_moge2"
    timing = args.turns or args.model_dir / "turns.json"
    timing_data = json.loads(timing.read_text())["cases"] if args.turns or timing.exists() else {}
    out = args.model_dir / "evaluation" / PROTOCOL
    ids = set(args.case_id or [])
    models = None
    done = set()
    for video in sorted((args.model_dir / "videos").glob("case_*_combined.mp4")):
        cid = video.name[len("case_") : -len("_combined.mp4")]
        if ids and int(cid) not in ids:
            continue
        case = json.loads((args.cases_dir / f"case_{cid}.json").read_text())
        if not any(t["action"] in NAV_ACTIONS for t in case["interactions"]):
            continue
        folder = cache / cid
        if not all((folder / k).is_file() for k in ("vggt_pose.npz", "metric_scale.json")):
            if not all(p and p.is_file() for p in (args.vggt_checkpoint, args.moge_checkpoint)):
                ap.error(f"case {cid} needs poses: provide both checkpoints or a complete --pose-root")
            from src.metrics.interaction.metric_nav_pose import extract, load_models

            if models is None:
                models = load_models(args.vggt_checkpoint, args.moge_checkpoint, args.device)
            extract(video, folder, models, args.device)
        cuts = timing_data[cid]["turn_frames"] if cid in timing_data else None
        result = evaluate_metric_navigation(video, case, folder, cuts)
        out.mkdir(parents=True, exist_ok=True)
        target = out / f"case_{cid}.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(case_id=cid, **result), indent=2, allow_nan=False))
        tmp.replace(target)
        done.add(int(cid))
        print(f"{target}: {result['NavScore']}")
    if not done or ids - done:
        ap.error(f"no applicable videos for {sorted(ids - done) if ids else args.model_dir}")


if __name__ == "__main__":
    main()
