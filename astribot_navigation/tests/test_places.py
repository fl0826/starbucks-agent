import tempfile
import unittest
from pathlib import Path

from decision.navigation.controller import Pose2D
from decision.navigation.places import RouteStore, WaypointStore, ZoneStore


class WaypointStoreTest(unittest.TestCase):
    def test_save_load_rename_delete_and_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "places.json"
            store = WaypointStore(path)
            store.save("咖啡机旁", Pose2D(1.0, 2.0, 0.3))
            store.save("出杯口", Pose2D(2.0, 0.5, -0.5))
            loaded = WaypointStore(path)
            self.assertAlmostEqual(loaded.get("咖啡机旁")["x"], 1.0)
            self.assertIn("咖啡机旁", loaded.list())

            renamed = loaded.rename("咖啡机旁", "取杯区")
            self.assertAlmostEqual(renamed["x"], 1.0)
            self.assertNotIn("咖啡机旁", loaded.list())
            self.assertIn("取杯区", loaded.list())
            with self.assertRaises(ValueError):
                loaded.rename("取杯区", "出杯口")
            with self.assertRaises(KeyError):
                loaded.rename("不存在", "新名字")

            loaded.delete("取杯区")
            self.assertNotIn("取杯区", loaded.list())
            loaded.clear()
            self.assertEqual(loaded.list(), {})

    def test_route_store_arbitrary_order_bidirectional_and_cascade(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routes.json"
            store = RouteStore(path)
            saved = store.save(["A", "B", "B", "C", "D"], bidirectional=True)
            self.assertEqual(saved["waypoints"], ["A", "B", "C", "D"])
            self.assertEqual(saved["name"], "A → B → C → D")

            reloaded = RouteStore(path)
            self.assertEqual(reloaded.find_waypoints("A", "D"), ["B", "C", "D"])
            self.assertEqual(reloaded.find_waypoints("D", "A"), ["C", "B", "A"])
            self.assertIsNone(reloaded.find_waypoints("B", "D"))

            one_way = reloaded.save(["X", "Y", "Z"], name="单向路线", bidirectional=False)
            self.assertEqual(reloaded.find_waypoints("X", "Z"), ["Y", "Z"])
            self.assertIsNone(reloaded.find_waypoints("Z", "X"))

            reloaded.rename_station("B", "中转点B")
            self.assertEqual(reloaded.find_waypoints("A", "D"), ["中转点B", "C", "D"])
            self.assertEqual(reloaded.list()[0]["name"], "A → 中转点B → C → D")

            reloaded.remove_station("中转点B")
            self.assertEqual([r["id"] for r in reloaded.list()], [one_way["id"]])

            reloaded.delete(one_way["id"])
            self.assertEqual(reloaded.list(), [])

            with self.assertRaises(ValueError):
                reloaded.save(["A", "A"])

    def test_zone_store_crud_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zones.json"
            store = ZoneStore(path)
            created = store.save("咖啡制作桌", 1.2, 0.5, 0.2, -0.5)
            self.assertEqual(created["x1"], 0.2)
            self.assertEqual(created["x2"], 1.2)
            self.assertEqual(created["y1"], -0.5)
            self.assertEqual(created["y2"], 0.5)

            resized = store.save("咖啡制作桌", 0.1, -0.6, 1.5, 0.8, zone_id=created["id"])
            self.assertEqual(resized["id"], created["id"])
            self.assertEqual(len(ZoneStore(path).list()), 1)
            self.assertAlmostEqual(ZoneStore(path).list()[0]["x2"], 1.5)

            with self.assertRaises(ValueError):
                store.save("太小", 0.0, 0.0, 0.02, 0.5)

            store.delete(created["id"])
            self.assertEqual(store.list(), [])

    def test_corrupted_entries_preserve_valid_records_and_reject_non_string_names(self):
        with tempfile.TemporaryDirectory() as directory:
            wp_path = Path(directory) / "places.json"
            wp_path.write_text(
                '{"有效点": {"x": 1.0, "y": 2.0, "yaw_rad": 0.1}, "坏点": {"x": "bad", "y": 0}, "布尔点": {"x": true, "y": 0}}',
                encoding="utf-8",
            )
            wp_store = WaypointStore(wp_path)
            self.assertEqual(list(wp_store.list().keys()), ["有效点"])
            with self.assertRaises(ValueError):
                wp_store.save(None, Pose2D(0.0, 0.0, 0.0))  # type: ignore[arg-type]

            rt_store = RouteStore(Path(directory) / "routes.json")
            with self.assertRaises(ValueError):
                rt_store.save([None, "B"])  # type: ignore[list-item]

            zn_path = Path(directory) / "zones.json"
            zn_path.write_text(
                '[{"id": "ok", "name": "桌", "x1": 0, "y1": 0, "x2": 1, "y2": 1}, {"id": "bad", "x1": "nan"}]',
                encoding="utf-8",
            )
            zn_store = ZoneStore(zn_path)
            self.assertEqual([z["id"] for z in zn_store.list()], ["ok"])

            # RouteStore isolates malformed entries instead of wiping all valid routes
            rt_path = Path(directory) / "mixed_routes.json"
            rt_path.write_text(
                '[{"id": "bad1", "waypoints": "not-a-list"}, '
                '{"id": "bad2", "waypoints": [123, "B"]}, '
                '{"id": "good1", "waypoints": ["A", "A", "B", "C"], "bidirectional": true}]',
                encoding="utf-8",
            )
            mixed_routes = RouteStore(rt_path)
            self.assertEqual([r["id"] for r in mixed_routes.list()], ["good1"])
            self.assertEqual(mixed_routes.list()[0]["waypoints"], ["A", "B", "C"])


if __name__ == "__main__":
    unittest.main()
