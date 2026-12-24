import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import generate


class GenerateTest(unittest.TestCase):
    def test_encoder_failure_does_not_mark_session_complete(self):
        model = Mock(control="pose", fps=1, lead_frames=0, chunk_frames=1, max_frames=None)
        model.reset.return_value = np.zeros((8, 8, 3), dtype=np.uint8)
        model.step.return_value = np.zeros((1, 8, 8, 3), dtype=np.uint8)
        case = {"id": "test", "duration": 1, "interactions": [{"action": {}, "duration": 1}],
                "settings": {"initial_image": "start.png", "prompt": "", "hfov": 90}}

        with tempfile.TemporaryDirectory() as run, patch.object(generate.torch, "cuda") as cuda, \
                patch.object(generate, "open_writer") as writer:
            cuda.memory_allocated.return_value = cuda.max_memory_allocated.return_value = 0
            writer.return_value.wait.return_value = 1
            writer.return_value.args = ["ffmpeg"]
            (Path(run) / "video.0.mp4").touch()  # a partial output file
            with self.assertRaises(subprocess.CalledProcessError):
                generate.run_case(model, case, run, run, seed=0)
            self.assertFalse((Path(run) / "log.json").exists())
            self.assertFalse((Path(run) / "video.mp4").exists())
