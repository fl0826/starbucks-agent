import io
import tempfile
import unittest

from PIL import Image

from decision.navigation.controller import Pose2D
from decision.navigation.visual_localization import VisualRelocalizer


def _image_bytes(seed: int) -> bytes:
    image = Image.new("RGB", (64, 48), (20, 30, 40))
    pixels = image.load()
    for x in range(8 + seed, 48 + seed):
        for y in range(10, 38):
            pixels[x % 64, y] = (200, 210, 220)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class VisualLocalizationTests(unittest.TestCase):
    def test_matching_reference_returns_bounded_fused_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            relocalizer = VisualRelocalizer(directory, min_score=0.8)
            relocalizer.add_reference("desk", Pose2D(1.0, 2.0, 0.2), _image_bytes(0))
            result = relocalizer.match(_image_bytes(0), Pose2D(0.5, 1.5, 0.1))
            self.assertTrue(result["accepted"])
            self.assertEqual(result["reference"], "desk")
            self.assertLessEqual(result["fused_pose"]["x"], 1.0)

    def test_far_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            relocalizer = VisualRelocalizer(directory)
            relocalizer.add_reference("far", Pose2D(10.0, 0.0, 0.0), _image_bytes(0))
            result = relocalizer.match(_image_bytes(0), Pose2D(0.0, 0.0, 0.0))
            self.assertFalse(result["accepted"])


if __name__ == "__main__":
    unittest.main()
