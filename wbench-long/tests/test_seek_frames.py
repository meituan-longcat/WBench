import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.metrics import pose


class SeekFramesTest(unittest.TestCase):
    def test_frame_numbers_are_relative_to_the_first_frame(self):
        import av

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "offset.mkv")
            with av.open(path, "w") as output:
                stream = output.add_stream("ffv1", rate=10)
                stream.width, stream.height = 32, 16
                stream.pix_fmt = "yuv420p"
                for i in range(8):
                    pixels = np.full((16, 32, 3), 20 * i, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    frame.pts = i + 10
                    frame.time_base = Fraction(1, 10)
                    output.mux(stream.encode(frame))
                output.mux(stream.encode())

            with av.open(path) as video:
                self.assertGreater(video.streams.video[0].start_time, 0)
                expected = [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]

            # Exercise both adjacent decoding and a fresh seek, including a repeated index.
            indices = [6, 0, 1, 6, 7]
            with patch.object(pose, "RUN_GAP", 3), patch.object(pose, "WIDTH", 32):
                actual = pose.seek_frames(path, indices, fps=10)
            np.testing.assert_array_equal(actual, np.stack([expected[i] for i in indices]))
