import tempfile
import unittest
from pathlib import Path

from decision.navigation.controller import Pose2D
from decision.navigation.places import WaypointStore


class WaypointStoreTest(unittest.TestCase):
    def test_save_load_and_get(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "places.json"
            store = WaypointStore(path)
            store.save("咖啡机旁", Pose2D(1.0, 2.0, 0.3))
            loaded = WaypointStore(path)
            self.assertAlmostEqual(loaded.get("咖啡机旁")["x"], 1.0)
            self.assertIn("咖啡机旁", loaded.list())


if __name__ == "__main__":
    unittest.main()
