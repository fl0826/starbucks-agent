import math
import tempfile
import unittest
from pathlib import Path

from decision.navigation.controller import Pose2D
from decision.navigation.mapping import MapBuilder, PointCloud2D, Scan2D


class MappingTest(unittest.TestCase):
    def test_point_cloud_scan(self):
        builder = MapBuilder(resolution_m=0.1)
        self.assertTrue(builder.add_scan(Pose2D(0, 0, 0), PointCloud2D(((1.0, 0.0), (0.0, 1.0)))))
        self.assertEqual(builder.scan_count, 1)
        self.assertEqual(builder.ray_count, 2)

    def test_point_cloud_is_deduplicated_and_limited_to_local_window(self):
        builder = MapBuilder(resolution_m=0.1, local_radius_m=2.0, near_field_radius_m=0.2)
        scan = PointCloud2D(((1.0, 0.0), (1.01, 0.01), (3.0, 0.0), (0.05, 0.0)))
        self.assertTrue(builder.add_scan(Pose2D(0, 0, 0), scan))
        self.assertEqual(builder.ray_count, 1)

    def test_snapshot_and_manual_edit(self):
        builder = MapBuilder(resolution_m=0.1)
        builder.add_manual_point(1.0, 2.0, True)
        visual = builder.snapshot()
        self.assertEqual(visual["manual"][0][:2], [1.0, 2.0])
        with tempfile.TemporaryDirectory() as directory:
            result = builder.save(directory)
            self.assertTrue(Path(result["pgm"]).exists())

    def test_save_synthetic_scan(self):
        builder = MapBuilder(resolution_m=0.1)
        scan = Scan2D(
            ranges=(1.0, 1.0, 1.0),
            angle_min=-math.pi / 4,
            angle_increment=math.pi / 4,
            range_min=0.05,
            range_max=5.0,
        )
        self.assertTrue(builder.add_scan(Pose2D(0, 0, 0), scan))
        with tempfile.TemporaryDirectory() as directory:
            result = builder.save(directory)
            self.assertTrue(Path(result["pgm"]).exists())
            self.assertTrue(Path(result["yaml"]).exists())
            self.assertTrue(Path(result["svg"]).exists())
            self.assertGreater(result["occupied_count"], 0)


if __name__ == "__main__":
    unittest.main()
