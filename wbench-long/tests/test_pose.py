import io
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.metrics import pose


class ReadFramesTest(unittest.TestCase):
    def test_reader_cleanup(self):
        frame = bytes([7]) * (pose.WIDTH * 2 * 3)
        for missing in (False, True):
            with self.subTest(missing=missing):
                proc = Mock(stdout=io.BytesIO(frame))
                with patch.object(pose.subprocess, "run", return_value=Mock(stdout=f"{pose.WIDTH},2")), \
                     patch.object(pose.subprocess, "Popen", return_value=proc):
                    if missing:
                        with self.assertRaisesRegex(ValueError, "frame 1 requested"):
                            pose.read_frames("short.mp4", np.array([0, 1]))
                    else:
                        result = pose.read_frames("short.mp4", np.array([0, 0]))
                        self.assertEqual(result.shape, (2, 2, pose.WIDTH, 3))
                        self.assertTrue(np.all(result == 7))
                self.assertTrue(proc.stdout.closed)
                proc.wait.assert_called_once()
