"""Run from wbench/: python -m unittest discover -s tests -p test_metric_navigation.py"""

import json
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from main import generate_report
from src.metrics.interaction.metric_navigation import (
    PROTOCOL,
    cap_scores,
    evaluate_metric_navigation,
    stationarity,
)
from src.metrics.interaction.navigation_trajectory import _build_gt_translation
from src.metrics.interaction.metric_nav_pose import anchor_scale, sample_video
from src.metrics.interaction.rotation_evidence import image_evidence, longest_support
from tools.run_metric_navigation import main as run


class MetricNavigationTest(unittest.TestCase):
    def test_meter_gate(self):
        x = np.zeros((41, 3))
        self.assertTrue(stationarity(x, 10)["still"])
        x[:, 2] = np.arange(len(x)) * 0.002  # 2 cm/s sustained: 1 s P90 is still below 5 cm
        info = stationarity(x, 10)
        self.assertFalse(info["still"])
        self.assertTrue(info["sustained"])
        self.assertIsNone(stationarity(x[:7], 10)["still"])
        self.assertFalse(stationarity(x[:7] * 100, 10)["still"])
        x[:, 2] = np.arange(len(x)) * 0.01
        self.assertAlmostEqual(stationarity(x, 12.5)["displacement_1s_p90_m"], 0.125)
        vd = np.ones((20, 20))
        md = vd * 3
        md[0] = 999
        self.assertEqual(anchor_scale(vd, vd * 2, md, vd > 0), (3.0, 400))
        self.assertEqual(anchor_scale(vd, vd, md, vd > 0), (None, 0))

    def test_contiguous_time_and_observability(self):
        # A short sign break splits two runs; unsupported time in a run does not count.
        self.assertEqual(longest_support(np.array([2, 1, 2]), [1, 0, 1], [1, 1, 1]), 0.4)
        self.assertEqual(longest_support(np.array([2, 1, 2]), [1, 1, 1], [1, 0, 1]), 0.8)
        im = cv2.GaussianBlur(
            np.random.default_rng(12).integers(0, 256, (160, 240), dtype=np.uint8), (3, 3), 0
        )
        K = np.array([[200.0, 0, 120], [0, 200.0, 80], [0, 0, 1]])
        for axis in [np.array([1.0, 0, 0]), np.array([0.0, 1, 0])]:
            for sign in (-1, 1):
                v = axis * np.radians(sign)
                H = K @ Rotation.from_rotvec(v).inv().as_matrix() @ np.linalg.inv(K)
                moved = cv2.warpPerspective(im, H, (240, 160), borderMode=cv2.BORDER_REFLECT_101)
                self.assertTrue(image_evidence(im, moved, K, K, np.zeros(3), v, axis))
                self.assertFalse(image_evidence(im, moved, K, K, np.zeros(3), -v, axis))
                self.assertFalse(image_evidence(im, im, K, K, np.zeros(3), v, axis))

    def test_separate_ceilings_and_legacy_default(self):
        base = dict(nATE_t=0.1, nATE_r=0.2, consistency=0.6)
        # One bad WASD turn and two compound navigation turns: denominator is three.
        turns = [
            dict(action="A", direction_score=0),
            dict(action="W+down", rotation_reverse_loss=0.9),
            dict(action="W+up"),
        ]
        scores = cap_scores(base, turns)
        self.assertAlmostEqual(scores["translation"], 2 / 3)
        self.assertAlmostEqual(scores["rotation"], 0.7)
        self.assertAlmostEqual(scores["NavScore"], ((2 / 3 + 0.7) / 2 + 0.6) / 2)
        self.assertAlmostEqual(cap_scores(dict(base, nATE_r=0.8), turns)["rotation"], 0.2)
        # Existing callers without a metric decision still use the native-unit cutoff.
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 2, 3] = [0, 0.01, 0.02]
        for override, expected in [(None, 1.0), (False, 0.02), (True, 1.0)]:
            kwargs = {} if override is None else dict(stationary=override)
            gt = _build_gt_translation(poses, "W", np.eye(3), **kwargs)
            self.assertAlmostEqual(gt[-1, 2, 3], expected)

    def test_cached_replay_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            videos = root / "videos"
            cases = root / "cases"
            pose = root / "vggt_omega_moge2/1"
            for p in (videos, cases, pose):
                p.mkdir(parents=True)
            video = videos / "case_1_combined.mp4"
            sink = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
            self.assertTrue(sink.isOpened())
            for _ in range(51):
                sink.write(np.zeros((64, 96, 3), np.uint8))
            sink.release()
            fps, ix, images, anchors, full = sample_video(video)
            self.assertEqual(ix[[0, -1]].tolist(), [0, 50])
            self.assertEqual(len(full), 5)
            self.assertEqual(images.shape[-1], 512)
            centers = np.zeros((len(ix), 3))
            centers[:, 2] = ix / 10
            ext = np.tile(np.eye(4)[:3], (len(ix), 1, 1))
            ext[:, :, 3] = -centers
            K = np.array([[80, 0, 48], [0, 80, 32], [0, 0, 1.0]])
            np.savez(
                pose / "vggt_pose.npz",
                extrinsics_w2c=ext,
                intrinsics=np.tile(K, (len(ix), 1, 1)),
                camera_centers_vggt=centers,
                camera_centers_metric_m=centers,
                source_frame_indices=ix,
            )
            (pose / "metric_scale.json").write_text(
                json.dumps(dict(video_fps=fps, metric_scale_m_per_vggt_unit=1))
            )

            def case(actions):
                return dict(
                    settings=dict(perspective="first_person"),
                    interactions=[
                        dict(action=a, type="navigation" if a != "Jump." else "event") for a in actions
                    ],
                )

            cd = case(["S", "Jump.", "S"])
            (cases / "case_1.json").write_text(json.dumps(cd))
            turns = dict(cases={"1": dict(turn_frames=[1, 23, 28, 51])})
            (root / "turns.json").write_text(json.dumps(turns))
            argv = ["score", "--model-dir", str(root), "--cases-dir", str(cases)]
            with patch("sys.argv", argv), redirect_stdout(StringIO()):
                run()
            eval_dir = root / "evaluation"
            row = json.loads((eval_dir / PROTOCOL / "case_1.json").read_text())
            self.assertEqual(row["bounds_source"], "provided")
            self.assertEqual([t["turn"] for t in row["turns"]], [1, 3])
            self.assertEqual([t["direction_score"] for t in row["turns"]], [0, 0])
            self.assertEqual(row["translation"], 0)
            self.assertIsNotNone(row["consistency"])
            single = evaluate_metric_navigation(video, case(["W"]), pose)
            self.assertAlmostEqual(single["turns"][0]["direction_score"], 1)
            self.assertIsNone(single["NavScore"])
            self.assertIsNotNone(single["accuracy"])
            short = evaluate_metric_navigation(video, case(["W", "W"]), pose, [1, 2, 51])
            self.assertIsNone(short["accuracy"])
            self.assertIsNotNone(short["consistency"])
            self.assertEqual(short["unscored_accuracy_turns"], [1])
            with self.assertRaises(ValueError):
                evaluate_metric_navigation(video, cd, pose, [0, 2, 2, 51])
            old = eval_dir / "navigation_trajectory"
            old.mkdir()
            (old / "case_1.json").write_text('{"accuracy":0.8,"consistency":1.0}')
            with redirect_stdout(StringIO()):
                legacy = generate_report("example", eval_dir, videos, cases)
                new = generate_report("example", eval_dir, videos, cases, PROTOCOL)
            self.assertEqual(legacy["navi"]["navigation_trajectory"]["mean"], 0.9)
            self.assertEqual(json.loads((eval_dir / "report.json").read_text()), legacy)
            self.assertEqual(new["navigation_protocol"], PROTOCOL)
            self.assertEqual(new["navi"]["navigation_accuracy"]["mean"], round(row["accuracy"], 4))
            (eval_dir / PROTOCOL / "case_1.json").unlink()
            with self.assertRaises(ValueError):
                generate_report("example", eval_dir, videos, cases, PROTOCOL)
