import unittest
from types import SimpleNamespace

from decision.navigation.exploration import ExplorationController


class _Mapping:
    def visual(self):
        return {
            "existing": {
                "resolution_m": 1.0,
                "origin": [0.0, 0.0, 0.0],
                "free_cells": [[0, 0], [1, 0]],
                "occupied_cells": [],
            },
            "robot": {"x": 0.5, "y": 0.5, "yaw": 0.0},
        }


class ExplorationTests(unittest.TestCase):
    def test_preview_finds_frontier_without_motion(self):
        controller = ExplorationController(SimpleNamespace(), _Mapping())
        status = controller.preview()
        self.assertGreater(status["candidate_count"], 0)
        self.assertEqual(status["state"], "preview")
        self.assertFalse(status["motion_enabled"])

    def test_start_is_guarded(self):
        controller = ExplorationController(SimpleNamespace(), _Mapping())
        status = controller.start("EXPLORE")
        self.assertEqual(status["state"], "blocked")
        self.assertFalse(status["motion_enabled"])


if __name__ == "__main__":
    unittest.main()
