import io
import json
import math
import tempfile
import threading
import time
import unittest
from email.message import Message
from pathlib import Path

from decision.navigation.controller import DryRunBackend, Navigator, Pose2D
from decision.navigation.exploration import ExplorationController
from decision.navigation.http_api import NavigationApi
from decision.navigation.mapping import MappingSession, NullScanProvider
from decision.navigation.places import WaypointStore
from decision.navigation.visual_localization import VisualRelocalizer
from tools.astribot_navigation import make_http_handler


class SlowBackend(DryRunBackend):
    is_dry_run = False

    def __init__(self, initial_pose=None, delay_s: float = 0.01):
        super().__init__(initial_pose)
        self.delay_s = delay_s
        self.started_motion = threading.Event()

    def command_pose(self, pose):
        self.started_motion.set()
        super().command_pose(pose)
        if self.delay_s:
            time.sleep(self.delay_s)


class FailingPoseBackend(DryRunBackend):
    def get_pose(self):
        raise RuntimeError("boom")


def _dispatch_http(handler_cls, method: str, path: str, body=None) -> tuple[int, dict]:
    raw_body = b"" if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = Message()
    if body is not None:
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(raw_body))

    handler = handler_cls.__new__(handler_cls)
    handler.path = path
    handler.command = method
    handler.request_version = "HTTP/1.1"
    handler.requestline = f"{method} {path} HTTP/1.1"
    handler.headers = headers
    handler.rfile = io.BytesIO(raw_body)
    handler.wfile = io.BytesIO()
    handler.responses = handler_cls.responses
    handler._headers_buffer = []

    if method == "GET":
        handler.do_GET()
    elif method == "POST":
        handler.do_POST()
    else:
        raise ValueError(f"unsupported method: {method}")

    raw_response = handler.wfile.getvalue().decode("utf-8")
    head, payload_text = raw_response.split("\r\n\r\n", 1)
    status_code = int(head.splitlines()[0].split()[1])
    return status_code, json.loads(payload_text)


class NavigationApiTest(unittest.TestCase):
    def make_env(self, backend=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        places = WaypointStore(root / "waypoints.json")
        places.save("咖啡机旁", Pose2D(0.2, 0.1, 0.0))
        places.save("出杯口", Pose2D(0.8, 0.5, 0.0))
        navigator = Navigator(
            backend or DryRunBackend(),
            rate_hz=30.0,
            min_duration_s=0.1,
            hold_timeout_s=0.5,
        )
        self.addCleanup(navigator.close)
        mapping = MappingSession(navigator.backend, NullScanProvider(), output_dir=root / "maps")
        self.addCleanup(mapping.close)
        exploration = ExplorationController(navigator, mapping)
        localization = VisualRelocalizer(root / "visual_refs")
        api = NavigationApi(navigator, places)
        handler_cls = make_http_handler(
            navigator, mapping, places, exploration, localization, api
        )
        return api, handler_cls, navigator, places

    def make_api(self, backend=None):
        api, _, _, _ = self.make_env(backend)
        return api

    def test_sync_go_to_named_station_and_status_location_shapes(self):
        api = self.make_api(SlowBackend(delay_s=0.002))
        initial_status = api.status()
        self.assertEqual(initial_status["state"], "ready")
        self.assertEqual(initial_status["location"], "")
        self.assertEqual(initial_status["station"], "")
        self.assertEqual(initial_status["request_id"], "")
        self.assertEqual(initial_status["pose"], [0.0, 0.0, 0.0])
        self.assertEqual(initial_status["pose_dict"], {"x": 0.0, "y": 0.0, "yaw_rad": 0.0})
        self.assertIsNone(initial_status["error"])
        self.assertEqual(
            initial_status["meta"]["capabilities"],
            ["go_to", "move_relative", "cancel"],
        )

        initial_loc = api.location()
        self.assertEqual(initial_loc["ok"], True)
        self.assertEqual(initial_loc["station"], "")
        self.assertEqual(initial_loc["pose"], [0.0, 0.0, 0.0])
        self.assertIsNone(initial_loc["error"])

        # Blocking go_to finishes movement before returning; deadline_ms=0 is ignored.
        result = api.go_to({
            "step": "go_to_station",
            "station": "咖啡机旁",
            "request_id": "nav-001",
            "timeout_s": 5.0,
            "deadline_ms": 0,
            "metadata": {"source": "test"},
        })
        self.assertTrue(result["ok"])
        self.assertEqual(result["request_id"], "nav-001")
        self.assertEqual(result["station"], "咖啡机旁")
        self.assertIsInstance(result["pose"], list)
        self.assertAlmostEqual(result["pose"][0], 0.2, places=3)
        self.assertAlmostEqual(result["pose"][1], 0.1, places=3)
        self.assertGreaterEqual(result["latency_ms"], 0.0)
        self.assertIsNone(result["error"])

        status = api.status()
        self.assertEqual(status["state"], "ready")
        self.assertEqual(status["request_id"], "nav-001")
        self.assertEqual(status["location"], "咖啡机旁")
        self.assertEqual(status["station"], "咖啡机旁")
        location = api.location()
        self.assertEqual(location["station"], "咖啡机旁")
        self.assertAlmostEqual(location["pose"][0], 0.2, places=3)

    def test_location_matches_nearest_waypoint_within_tolerance(self):
        backend = DryRunBackend(Pose2D(0.24, 0.12, math.radians(5.0)))
        api = self.make_api(backend)
        self.assertEqual(api.location()["station"], "咖啡机旁")

        # Beyond 0.08m tolerance -> ""
        backend.pose = Pose2D(0.35, 0.10, 0.0)
        self.assertEqual(api.location()["station"], "")

        # Beyond 10 deg yaw tolerance -> ""
        backend.pose = Pose2D(0.20, 0.10, math.radians(15.0))
        self.assertEqual(api.location()["station"], "")

    def test_station_name_metadata_direct_pose_and_expired_deadline(self):
        api = self.make_api()
        # Lookup via metadata.station_name when station key is English
        res1 = api.go_to({
            "station": "coffee_machine",
            "request_id": "nav-alias",
            "metadata": {"station_name": "咖啡机旁"},
        })
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["station"], "coffee_machine")
        self.assertAlmostEqual(res1["pose"][0], 0.2, places=6)

        # Direct pose fallback via metadata.pose
        res2 = api.go_to({
            "request_id": "nav-pose",
            "metadata": {"pose": [0.1, -0.2, 0.3]},
        })
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["station"], "coordinate-target")
        self.assertAlmostEqual(res2["pose"][0], 0.1, places=6)
        self.assertAlmostEqual(res2["pose"][1], -0.2, places=6)

        # Positive expired deadline_ms is rejected
        with self.assertRaises(ValueError):
            api.go_to({
                "station": "咖啡机旁",
                "deadline_ms": int((time.time() - 10.0) * 1000),
            })

    def test_sync_move_relative_and_safety_bounds(self):
        api = self.make_api()
        self.assertTrue(api.go_to({"station": "咖啡机旁", "request_id": "nav-01"})["ok"])

        nudge = api.move_relative({
            "step": "align_station",
            "forward_m": 0.10,
            "left_m": -0.05,
            "turn_deg": 15.0,
            "request_id": "nudge-01",
        })
        self.assertTrue(nudge["ok"])
        self.assertEqual(nudge["request_id"], "nudge-01")
        self.assertEqual(nudge["station"], "咖啡机旁")
        self.assertEqual(nudge["delta"], {"forward_m": 0.10, "left_m": -0.05, "turn_deg": 15.0})
        self.assertAlmostEqual(nudge["pose"][0], 0.30, places=5)
        self.assertAlmostEqual(nudge["pose"][1], 0.05, places=5)
        self.assertAlmostEqual(nudge["pose"][2], math.radians(15.0), places=5)
        self.assertIsNone(nudge["error"])
        # Subsequent /location preserves aligned station even beyond 0.08m from nominal waypoint
        self.assertEqual(api.location()["station"], "咖啡机旁")

        # Body-frame REP-103 rotation check at yaw = +90 deg
        api_rot = self.make_api(DryRunBackend(Pose2D(1.0, 2.0, math.pi / 2)))
        rot_res = api_rot.move_relative({"forward_m": 0.20, "left_m": 0.10, "turn_deg": 0.0})
        self.assertTrue(rot_res["ok"])
        self.assertAlmostEqual(rot_res["pose"][0], 0.90, places=5)
        self.assertAlmostEqual(rot_res["pose"][1], 2.20, places=5)

        # Boundary values accepted
        boundary = api.move_relative({"forward_m": 0.50, "left_m": -0.50, "turn_deg": 45.0})
        self.assertTrue(boundary["ok"])

        # Safety bounds rejected
        for bad in (
            {"forward_m": 0.51},
            {"forward_m": -0.51},
            {"left_m": 0.51},
            {"turn_deg": 45.1},
            {"turn_deg": -45.1},
            {"forward_m": float("nan")},
            {"turn_deg": float("inf")},
        ):
            with self.assertRaises(ValueError):
                api.move_relative(bad)

    def test_busy_and_concurrent_cancel_are_serialized(self):
        backend = SlowBackend(delay_s=0.015)
        api = self.make_api(backend)
        result_box: dict = {}

        def _run_go_to():
            result_box["go_to"] = api.go_to({
                "station": "出杯口",
                "request_id": "nav-running",
                "cancel_token": "token-1",
            })

        thread = threading.Thread(target=_run_go_to)
        thread.start()
        self.assertTrue(backend.started_motion.wait(2.0))

        self.assertEqual(api.status()["state"], "navigating")

        busy_goto = api.go_to({"station": "咖啡机旁", "request_id": "nav-other"})
        self.assertFalse(busy_goto["ok"])
        self.assertEqual(busy_goto["error"], "navigation_busy")
        self.assertEqual(busy_goto["meta"]["failure_case"], "service_busy")

        busy_rel = api.move_relative({"forward_m": 0.05, "request_id": "rel-other"})
        self.assertFalse(busy_rel["ok"])
        self.assertEqual(busy_rel["error"], "navigation_busy")
        self.assertEqual(busy_rel["meta"]["failure_case"], "service_busy")

        # Legacy /command shares the lock and cannot race with active /go_to
        with self.assertRaises(RuntimeError):
            api.run_legacy_command({"command": "relative", "forward_m": 0.05})

        wrong_id = api.cancel({"request_id": "nav-other", "cancel_token": "token-1"})
        self.assertFalse(wrong_id["ok"])
        self.assertEqual(wrong_id["error"], "request_id_mismatch")

        wrong_tok = api.cancel({"request_id": "nav-running", "cancel_token": "bad-token"})
        self.assertFalse(wrong_tok["ok"])
        self.assertEqual(wrong_tok["error"], "cancel_token_mismatch")

        # Empty cancel_token is allowed with matching request_id
        stopped = api.cancel({"request_id": "nav-running", "cancel_token": ""})
        self.assertTrue(stopped["ok"])
        thread.join(timeout=3.0)
        self.assertFalse(thread.is_alive())
        self.assertFalse(result_box["go_to"]["ok"])
        self.assertEqual(result_box["go_to"]["station"], "")
        self.assertEqual(result_box["go_to"]["error"], "cancelled")
        self.assertEqual(api.status()["state"], "ready")

    def test_cancel_is_always_idempotent_when_idle(self):
        api = self.make_api()
        self.assertTrue(api.go_to({
            "station": "咖啡机旁",
            "request_id": "nav-001",
            "cancel_token": "tok-1",
        })["ok"])
        self.assertEqual(api.status()["state"], "ready")

        res1 = api.cancel({"request_id": "other-id", "cancel_token": "wrong-token"})
        self.assertEqual(res1, {"ok": True, "request_id": "other-id"})
        res2 = api.cancel({})
        self.assertEqual(res2, {"ok": True, "request_id": "nav-001"})

    def test_timeout_stops_navigation_and_exposes_error(self):
        backend = SlowBackend(delay_s=0.02)
        api = self.make_api(backend)
        result = api.go_to({
            "station": "出杯口",
            "request_id": "nav-timeout",
            "timeout_s": 0.05,
        })
        self.assertFalse(result["ok"])
        self.assertEqual(result["station"], "")
        self.assertEqual(result["error"], "navigation_timeout")
        self.assertEqual(result["meta"]["failure_case"], "timeout")
        self.assertTrue(backend.stopped)
        status = api.status()
        self.assertEqual(status["state"], "ready")
        self.assertEqual(status["error"], "navigation_timeout")

    def test_http_handler_status_codes_and_error_handling(self):
        api, handler_cls, _, _ = self.make_env(SlowBackend(delay_s=0.002))

        code, body = _dispatch_http(handler_cls, "GET", "/status")
        self.assertEqual(code, 200)
        self.assertEqual(body["state"], "ready")
        self.assertIsInstance(body["pose"], list)
        self.assertEqual(body["meta"]["capabilities"], ["go_to", "move_relative", "cancel"])

        code, body = _dispatch_http(handler_cls, "POST", "/go_to", {
            "station": "咖啡机旁",
            "request_id": "http-1",
            "deadline_ms": 0,
        })
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["station"], "咖啡机旁")

        code, body = _dispatch_http(handler_cls, "POST", "/go_to", {
            "station": "不存在的点",
            "request_id": "http-bad",
        })
        self.assertEqual(code, 400)
        self.assertFalse(body["ok"])
        self.assertEqual(body["request_id"], "http-bad")

        code, body = _dispatch_http(handler_cls, "POST", "/move_relative", {
            "forward_m": 0.05,
            "request_id": "http-rel",
        })
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["station"], "咖啡机旁")

        code, body = _dispatch_http(handler_cls, "POST", "/move_relative", {
            "forward_m": 1.0,
            "request_id": "http-rel-bad",
        })
        self.assertEqual(code, 400)
        self.assertFalse(body["ok"])
        self.assertEqual(body["request_id"], "http-rel-bad")

        code, body = _dispatch_http(handler_cls, "POST", "/cancel", {
            "request_id": "any-id",
        })
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])

        # Busy returns 409, cancelled returns 200 (not 409)
        slow_backend = SlowBackend(delay_s=0.015)
        _, slow_handler, _, _ = self.make_env(slow_backend)
        holder: dict = {}

        def _bg():
            holder["code"], holder["body"] = _dispatch_http(
                slow_handler, "POST", "/go_to", {"station": "出杯口", "request_id": "bg-1"}
            )

        t = threading.Thread(target=_bg)
        t.start()
        self.assertTrue(slow_backend.started_motion.wait(2.0))

        busy_code, busy_body = _dispatch_http(
            slow_handler, "POST", "/move_relative", {"forward_m": 0.05, "request_id": "bg-2"}
        )
        self.assertEqual(busy_code, 409)
        self.assertEqual(busy_body["error"], "navigation_busy")
        self.assertEqual(busy_body["meta"]["failure_case"], "service_busy")

        cmd_code, _ = _dispatch_http(
            slow_handler, "POST", "/command", {"command": "relative", "forward_m": 0.05}
        )
        self.assertEqual(cmd_code, 400)

        cancel_code, cancel_body = _dispatch_http(
            slow_handler, "POST", "/cancel", {"request_id": "bg-1"}
        )
        self.assertEqual(cancel_code, 200)
        self.assertTrue(cancel_body["ok"])
        t.join(timeout=3.0)
        self.assertEqual(holder["code"], 200)
        self.assertEqual(holder["body"]["error"], "cancelled")

        # Backend failure on /status and /location handled gracefully
        _, failing_handler, _, _ = self.make_env(FailingPoseBackend())
        st_code, st_body = _dispatch_http(failing_handler, "GET", "/status")
        self.assertEqual(st_code, 200)
        self.assertEqual(st_body["state"], "error")
        self.assertEqual(st_body["error"], "boom")

        loc_code, loc_body = _dispatch_http(failing_handler, "GET", "/location")
        self.assertEqual(loc_code, 503)
        self.assertFalse(loc_body["ok"])
        self.assertEqual(loc_body["station"], "")
        self.assertEqual(loc_body["pose"], [])

    def test_cancel_and_timeout_wait_for_stop_before_returning_ready(self):
        class DelayedStopBackend(SlowBackend):
            def __init__(self):
                super().__init__(delay_s=0.01)
                self.stop_completed = threading.Event()
                self.stop_calls = 0

            def stop(self):
                time.sleep(0.05)
                self.stop_calls += 1
                super().stop()
                self.stop_completed.set()

        # 1) Watchdog timeout waits for delayed stop() before returning,
        # so an immediate retry is never killed by a lingering watchdog cancel.
        backend1 = DelayedStopBackend()
        api1 = self.make_api(backend1)
        timed_out = api1.go_to({
            "station": "出杯口",
            "request_id": "nav-to",
            "timeout_s": 0.04,
        })
        self.assertFalse(timed_out["ok"])
        self.assertEqual(timed_out["error"], "navigation_timeout")
        self.assertTrue(backend1.stop_completed.is_set())
        self.assertGreaterEqual(backend1.stop_calls, 1)
        # Immediate follow-up succeeds cleanly
        retry = api1.go_to({"station": "咖啡机旁", "request_id": "nav-retry", "timeout_s": 5.0})
        self.assertTrue(retry["ok"])
        self.assertEqual(retry["station"], "咖啡机旁")

        # 2) Concurrent cancel() with slow stop() finishes stop() before go_to() returns ready.
        backend2 = DelayedStopBackend()
        api2 = self.make_api(backend2)
        holder: dict = {}

        def _bg():
            holder["res"] = api2.go_to({"station": "出杯口", "request_id": "nav-c1"})

        t = threading.Thread(target=_bg)
        t.start()
        self.assertTrue(backend2.started_motion.wait(2.0))
        cancel_thread = threading.Thread(target=api2.cancel, args=({"request_id": "nav-c1"},))
        cancel_thread.start()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        self.assertFalse(holder["res"]["ok"])
        self.assertEqual(holder["res"]["error"], "cancelled")
        self.assertTrue(backend2.stop_completed.is_set())
        cancel_thread.join(timeout=2.0)
        # Immediate follow-up succeeds cleanly
        next_move = api2.go_to({"station": "咖啡机旁", "request_id": "nav-c2", "timeout_s": 5.0})
        self.assertTrue(next_move["ok"])
        self.assertEqual(next_move["station"], "咖啡机旁")


if __name__ == "__main__":
    unittest.main()
