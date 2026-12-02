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
from decision.navigation.http_api import CAPABILITIES, NavigationApi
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
            CAPABILITIES,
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

    def test_cancel_is_always_idempotent_and_stops_backend_when_idle(self):
        class CountingStopBackend(DryRunBackend):
            def __init__(self):
                super().__init__()
                self.stop_calls = 0

            def stop(self):
                self.stop_calls += 1
                super().stop()

        backend = CountingStopBackend()
        api, handler_cls, _, _ = self.make_env(backend)
        self.assertTrue(api.go_to({
            "station": "咖啡机旁",
            "request_id": "nav-001",
            "cancel_token": "tok-1",
        })["ok"])
        self.assertEqual(api.status()["state"], "ready")
        self.assertEqual(backend.stop_calls, 0)

        res1 = api.cancel({"request_id": "other-id", "cancel_token": "wrong-token"})
        self.assertEqual(res1, {"ok": True, "request_id": "other-id"})
        self.assertEqual(backend.stop_calls, 1)
        self.assertTrue(backend.stopped)
        self.assertEqual(api.status()["state"], "ready")

        res2 = api.cancel({})
        self.assertEqual(res2, {"ok": True, "request_id": "nav-001"})
        self.assertEqual(backend.stop_calls, 2)

        code, http_res = _dispatch_http(handler_cls, "POST", "/cancel", {})
        self.assertEqual(code, 200)
        self.assertEqual(http_res, {"ok": True, "request_id": "nav-001"})
        self.assertEqual(backend.stop_calls, 3)

        # Idle stop must not poison subsequent navigation commands
        follow_up = api.go_to({"station": "出杯口", "request_id": "nav-002"})
        self.assertTrue(follow_up["ok"])
        self.assertEqual(follow_up["station"], "出杯口")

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
        self.assertEqual(body["meta"]["capabilities"], CAPABILITIES)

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

    def test_soft_origin_calibration_and_reset_roundtrip(self):
        backend = DryRunBackend(Pose2D(1.0, -0.5, math.pi / 2))
        api, handler_cls, _, _ = self.make_env(backend)

        # Default startup never reuses stale offsets
        self.assertFalse(api.status()["meta"]["origin_calibrated"])
        self.assertAlmostEqual(api.location()["pose"][0], 1.0, places=5)

        code, origin = _dispatch_http(handler_cls, "POST", "/origin/set", {})
        self.assertEqual(code, 200)
        self.assertTrue(origin["calibrated"])
        self.assertAlmostEqual(origin["pose"][0], 0.0, places=5)
        self.assertAlmostEqual(origin["pose"][1], 0.0, places=5)
        self.assertAlmostEqual(origin["pose"][2], 0.0, places=5)
        self.assertTrue(api.status()["meta"]["origin_calibrated"])

        # Save A at logical origin and B at logical (0.3, 0.2, 45 deg)
        code, saved_a = _dispatch_http(handler_cls, "POST", "/places/save", {"name": "A"})
        self.assertEqual(code, 200)
        self.assertAlmostEqual(saved_a["pose"]["x"], 0.0, places=5)

        code, _ = _dispatch_http(
            handler_cls,
            "POST",
            "/places/save-at",
            {"name": "B", "x": 0.3, "y": 0.2, "yaw_rad": math.radians(45.0)},
        )
        self.assertEqual(code, 200)

        res_b = api.go_to({"station": "B", "request_id": "orig-b"})
        self.assertTrue(res_b["ok"])
        self.assertAlmostEqual(res_b["pose"][0], 0.3, places=4)
        self.assertAlmostEqual(res_b["pose"][1], 0.2, places=4)
        self.assertAlmostEqual(res_b["pose"][2], math.radians(45.0), places=4)

        # Relative nudge moves accurately in logical frame too
        nudge = api.move_relative({"forward_m": 0.10, "left_m": 0.0, "turn_deg": 0.0})
        self.assertTrue(nudge["ok"])
        self.assertAlmostEqual(nudge["pose"][0], 0.3 + 0.10 * math.cos(math.radians(45.0)), places=4)
        self.assertAlmostEqual(nudge["pose"][1], 0.2 + 0.10 * math.sin(math.radians(45.0)), places=4)

        # Return to A restores logical (0,0,0) and exact original raw pose
        res_a = api.go_to({"station": "A", "request_id": "orig-a"})
        self.assertTrue(res_a["ok"])
        self.assertAlmostEqual(res_a["pose"][0], 0.0, places=4)
        self.assertAlmostEqual(res_a["pose"][1], 0.0, places=4)
        self.assertAlmostEqual(res_a["pose"][2], 0.0, places=4)
        self.assertAlmostEqual(backend.pose.x, 1.0, places=4)
        self.assertAlmostEqual(backend.pose.y, -0.5, places=4)
        self.assertAlmostEqual(backend.pose.yaw, math.pi / 2, places=4)

        code, reset = _dispatch_http(handler_cls, "POST", "/origin/reset", {})
        self.assertEqual(code, 200)
        self.assertFalse(reset["calibrated"])
        self.assertAlmostEqual(reset["pose"][0], 1.0, places=4)

    def test_dynamic_speed_bounds_and_busy_lock(self):
        slow = SlowBackend(delay_s=0.015)
        api, handler_cls, _, _ = self.make_env(slow)

        st_code, st_body = _dispatch_http(handler_cls, "GET", "/status")
        self.assertEqual(st_code, 200)
        self.assertAlmostEqual(st_body["meta"]["speed"]["linear_mps"], 0.15, places=4)
        self.assertAlmostEqual(st_body["meta"]["speed"]["angular_deg_s"], 15.0, places=4)

        code, body = _dispatch_http(
            handler_cls, "POST", "/speed", {"linear_mps": 0.08, "angular_deg_s": 8.0}
        )
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertAlmostEqual(body["speed"]["linear_mps"], 0.08, places=4)
        self.assertAlmostEqual(body["speed"]["angular_deg_s"], 8.0, places=4)

        for bad in (
            {"linear_mps": 0.01},
            {"linear_mps": 0.50},
            {"angular_deg_s": 1.0},
            {"angular_deg_s": 40.0},
        ):
            bad_code, bad_body = _dispatch_http(handler_cls, "POST", "/speed", bad)
            self.assertEqual(bad_code, 400)
            self.assertFalse(bad_body["ok"])

        # Changing speed while moving is rejected with 409
        t = threading.Thread(
            target=lambda: api.go_to({"station": "出杯口", "request_id": "spd-busy"})
        )
        t.start()
        try:
            self.assertTrue(slow.started_motion.wait(2.0))
            busy_code, busy_body = _dispatch_http(
                handler_cls, "POST", "/speed", {"linear_mps": 0.10}
            )
            self.assertEqual(busy_code, 409)
            self.assertFalse(busy_body["ok"])
        finally:
            api.cancel({"request_id": "spd-busy"})
            t.join(timeout=3.0)

    def test_polyline_go_to_explicit_saved_route_and_midroute_cancel(self):
        api, handler_cls, _, places = self.make_env(DryRunBackend())
        places.save("A", Pose2D(0.0, 0.0, 0.0))
        places.save("B", Pose2D(0.3, 0.0, 0.0))
        places.save("C", Pose2D(0.3, 0.3, math.pi / 2))

        code, saved_rt = _dispatch_http(
            handler_cls,
            "POST",
            "/routes/save",
            {"name": "取杯到出杯", "waypoints": ["A", "B", "C"], "bidirectional": True},
        )
        self.assertEqual(code, 200)
        self.assertEqual(saved_rt["waypoints"], ["A", "B", "C"])

        # Explicit polyline waypoints from A -> B -> C
        res_explicit = api.go_to({"station": "C", "waypoints": ["A", "B", "C"], "request_id": "poly-1"})
        self.assertTrue(res_explicit["ok"])
        self.assertEqual(res_explicit["station"], "C")
        self.assertEqual(res_explicit["route"], ["B", "C"])
        self.assertEqual(res_explicit["completed_waypoints"], ["B", "C"])
        self.assertAlmostEqual(res_explicit["pose"][0], 0.3, places=4)
        self.assertAlmostEqual(res_explicit["pose"][1], 0.3, places=4)
        self.assertAlmostEqual(res_explicit["pose"][2], math.pi / 2, places=4)

        # Standing at C, plain go_to("A") auto-matches reverse bidirectional route C -> B -> A
        res_rev = api.go_to({"station": "A", "request_id": "poly-rev"})
        self.assertTrue(res_rev["ok"])
        self.assertEqual(res_rev["station"], "A")
        self.assertEqual(res_rev["route"], ["B", "A"])
        self.assertEqual(res_rev["completed_waypoints"], ["B", "A"])
        self.assertAlmostEqual(res_rev["pose"][2], 0.0, places=4)

        # Standing off-route does not falsely trigger A -> B -> C
        api.navigator.backend.pose = Pose2D(0.6, 0.6, 0.0)
        api._current_station = ""
        res_direct = api.go_to({"station": "C", "request_id": "poly-direct"})
        self.assertTrue(res_direct["ok"])
        self.assertEqual(res_direct["route"], ["C"])

        # Mid-route cancel immediately stops and aborts remaining segments
        slow = SlowBackend(delay_s=0.015)
        slow_api, _, _, slow_places = self.make_env(slow)
        slow_places.save("A", Pose2D(0.0, 0.0, 0.0))
        slow_places.save("B", Pose2D(0.5, 0.0, 0.0))
        slow_places.save("C", Pose2D(0.5, 0.5, 0.0))
        box: dict = {}
        t = threading.Thread(
            target=lambda: box.__setitem__(
                "res",
                slow_api.go_to({"station": "C", "waypoints": ["B", "C"], "request_id": "poly-cancel"}),
            )
        )
        t.start()
        self.assertTrue(slow.started_motion.wait(2.0))
        self.assertTrue(slow_api.cancel({"request_id": "poly-cancel"})["ok"])
        t.join(timeout=3.0)
        self.assertFalse(box["res"]["ok"])
        self.assertEqual(box["res"]["error"], "cancelled")
        self.assertLess(len(box["res"]["completed_waypoints"]), 2)

    def test_http_handler_scene_places_routes_zones_endpoints(self):
        _, handler_cls, _, _ = self.make_env(DryRunBackend())

        code, _ = _dispatch_http(handler_cls, "POST", "/places/save-at", {"name": "点1", "x": 0.5, "y": 0.0, "yaw_rad": 0.0})
        self.assertEqual(code, 200)
        code, _ = _dispatch_http(handler_cls, "POST", "/places/save-at", {"name": "点2", "x": 0.5, "y": 0.5, "yaw_rad": 1.57})
        self.assertEqual(code, 200)
        code, rt = _dispatch_http(handler_cls, "POST", "/routes/save", {"waypoints": ["点1", "点2"]})
        self.assertEqual(code, 200)

        code, renamed = _dispatch_http(handler_cls, "POST", "/places/rename", {"old_name": "点1", "new_name": "取杯点"})
        self.assertEqual(code, 200)
        self.assertEqual(renamed["name"], "取杯点")

        code, zone = _dispatch_http(
            handler_cls,
            "POST",
            "/zones/save",
            {"name": "咖啡桌", "x1": 0.1, "y1": -0.4, "x2": 1.1, "y2": 0.4},
        )
        self.assertEqual(code, 200)
        self.assertEqual(zone["name"], "咖啡桌")

        code, scene = _dispatch_http(handler_cls, "GET", "/scene")
        self.assertEqual(code, 200)
        self.assertTrue(scene["ok"])
        self.assertIn("取杯点", scene["places"])
        self.assertEqual(scene["routes"][0]["waypoints"], ["取杯点", "点2"])
        self.assertEqual(len(scene["zones"]), 1)

        code, _ = _dispatch_http(handler_cls, "POST", "/places/delete", {"name": "取杯点"})
        self.assertEqual(code, 200)
        code, scene_after_del = _dispatch_http(handler_cls, "GET", "/scene")
        self.assertEqual(code, 200)
        self.assertNotIn("取杯点", scene_after_del["places"])
        self.assertEqual(scene_after_del["routes"], [])

        code, _ = _dispatch_http(handler_cls, "POST", "/zones/delete", {"id": zone["id"]})
        self.assertEqual(code, 200)
        code, _ = _dispatch_http(handler_cls, "POST", "/routes/delete", {"id": rt["id"]})
        self.assertEqual(code, 200)
        code, scene2 = _dispatch_http(handler_cls, "GET", "/scene")
        self.assertEqual(code, 200)
        self.assertEqual(scene2["zones"], [])

    def test_exclusivity_conflict_and_tracking_error_abort_cleanly_via_http_api(self):
        class ConflictBackend(DryRunBackend):
            is_dry_run = False

            def check_exclusive(self):
                raise RuntimeError("chassis_topic_conflict:检测到其他底盘发布者(2个: vr_control)，禁止启动导航")

        api_conflict, handler_conflict, _, _ = self.make_env(ConflictBackend())
        res = api_conflict.go_to({"station": "咖啡机旁", "request_id": "nav-conflict"})
        self.assertFalse(res["ok"])
        self.assertIn("chassis_topic_conflict", res["error"])
        self.assertEqual(api_conflict.status()["state"], "ready")

        rel = api_conflict.move_relative({"forward_m": 0.05, "request_id": "rel-conflict"})
        self.assertFalse(rel["ok"])
        self.assertIn("chassis_topic_conflict", rel["error"])

        code, body = _dispatch_http(
            handler_conflict, "POST", "/command", {"command": "relative", "forward_m": 0.05}
        )
        self.assertEqual(code, 400)
        self.assertIn("chassis_topic_conflict", body["error"])

        class StuckBackend(DryRunBackend):
            is_dry_run = False

            def command_pose(self, pose):
                self.commands.append(pose.normalized())

        api_stuck = self.make_api(StuckBackend())
        stuck_res = api_stuck.go_to({"station": "出杯口", "request_id": "nav-stuck"})
        self.assertFalse(stuck_res["ok"])
        self.assertIn("tracking_error_exceeded", stuck_res["error"])
        self.assertTrue(api_stuck.navigator.backend.stopped)
        self.assertEqual(api_stuck.status()["state"], "ready")

    def test_direct_navigator_cancel_soft_origin_goal_noop_and_validation(self):
        # 1. Cancelling a direct Navigator motion does not wedge NavigationApi._state
        slow = SlowBackend(delay_s=0.01)
        api, _, nav, _ = self.make_env(slow)
        t = threading.Thread(target=lambda: nav.goto(Pose2D(0.5, 0.0, 0.0)))
        t.start()
        self.assertTrue(slow.started_motion.wait(2.0))
        res = api.cancel({})
        self.assertTrue(res["ok"])
        t.join(timeout=3.0)
        self.assertEqual(api.status()["state"], "ready")
        self.assertTrue(api.wait_for_idle(0.0))
        follow = api.go_to({"station": "咖啡机旁", "request_id": "after-direct"})
        self.assertTrue(follow["ok"])

        # 2. Soft-origin status()["goal"] is returned in local coordinates
        api2, handler2, _, places2 = self.make_env(DryRunBackend(Pose2D(1.0, 2.0, 0.0)))
        self.assertTrue(api2.set_origin()["calibrated"])
        places2.save("本地点", Pose2D(0.3, -0.1, 0.0))
        self.assertTrue(api2.go_to({"station": "本地点", "request_id": "local-g"})["ok"])
        st2 = api2.status()
        self.assertAlmostEqual(st2["goal"]["x"], 0.3, places=4)
        self.assertAlmostEqual(st2["goal"]["y"], -0.1, places=4)

        # 3. Zero-delta move_relative clears stale navigator error
        class StuckThenOkBackend(DryRunBackend):
            is_dry_run = False

            def command_pose(self, pose):
                self.commands.append(pose.normalized())

        api3 = self.make_api(StuckThenOkBackend())
        self.assertFalse(api3.go_to({"station": "出杯口"})["ok"])
        self.assertIn("tracking_error_exceeded", str(api3.status()["error"]))
        noop = api3.move_relative({"forward_m": 0.0, "left_m": 0.0, "turn_deg": 0.0})
        self.assertTrue(noop["ok"])
        self.assertIsNone(api3.status()["error"])

        # 4. /origin/set returns 503 on backend failure (not 409) & status error includes target_station
        _, fail_handler, _, _ = self.make_env(FailingPoseBackend())
        origin_code, _ = _dispatch_http(fail_handler, "POST", "/origin/set", {})
        self.assertEqual(origin_code, 503)
        st_code, st_err = _dispatch_http(fail_handler, "GET", "/status")
        self.assertEqual(st_code, 200)
        self.assertEqual(st_err["target_station"], "")

        # 5. Bool rejection on /zones/save, /places/save-at, /move_relative
        z_code, _ = _dispatch_http(
            handler2, "POST", "/zones/save", {"name": "bad", "x1": True, "y1": 0, "x2": 1, "y2": 1}
        )
        self.assertEqual(z_code, 400)
        p_code, _ = _dispatch_http(
            handler2, "POST", "/places/save-at", {"name": "bad", "x": True, "y": 0}
        )
        self.assertEqual(p_code, 400)
        r_code, _ = _dispatch_http(
            handler2, "POST", "/move_relative", {"forward_m": True}
        )
        self.assertEqual(r_code, 400)

    def test_v092_alias_route_matching_legacy_local_pose_and_validation(self):
        api, handler_cls, _, places = self.make_env(DryRunBackend(Pose2D(1.0, 2.0, 0.0)))
        self.assertTrue(api.set_origin()["calibrated"])

        places.save("原点", Pose2D(0.0, 0.0, 0.0))
        places.save("转角", Pose2D(0.2, 0.0, 0.0))
        places.save("制冰机", Pose2D(0.2, 0.3, 0.0))
        api.routes.save(["原点", "转角", "制冰机"], bidirectional=True)

        # 1. Alias station resolved via metadata.station_name still matches canonical saved route
        res = api.go_to({
            "station": "ice_station",
            "metadata": {"station_name": "制冰机"},
            "request_id": "alias-route",
        })
        self.assertTrue(res["ok"])
        self.assertEqual(res["station"], "ice_station")
        self.assertEqual(res["route"], ["转角", "制冰机"])
        self.assertEqual(res["completed_waypoints"], ["转角", "制冰机"])

        # 2. Legacy /command returns local coordinates under calibrated soft origin
        leg = api.run_legacy_command({"command": "goto", "x": 0.1, "y": 0.0, "yaw_rad": 0.0})
        self.assertAlmostEqual(leg["pose"]["x"], 0.1, places=4)
        self.assertAlmostEqual(leg["pose"]["y"], 0.0, places=4)
        self.assertAlmostEqual(leg["goal"]["x"], 0.1, places=4)
        leg_stop = api.run_legacy_command({"command": "stop"})
        self.assertAlmostEqual(leg_stop["pose"][0], 0.1, places=4)

        # 3. save_place_at clears stale _current_station if moving the current station
        api.save_current_place("临时点")
        self.assertEqual(api._current_station, "临时点")
        api.save_place_at("临时点", 1.5, 1.5, 0.0)
        self.assertEqual(api._current_station, "")

        # 4. Non-string null names rejected (not coerced to "None"); /routes/save validates bool & places
        c1, _ = _dispatch_http(handler_cls, "POST", "/places/rename", {"old_name": None, "new_name": "X"})
        self.assertEqual(c1, 400)
        c2, _ = _dispatch_http(handler_cls, "POST", "/places/delete", {"name": None})
        self.assertEqual(c2, 400)
        c3, _ = _dispatch_http(
            handler_cls, "POST", "/routes/save", {"waypoints": ["原点", "制冰机"], "bidirectional": "false"}
        )
        self.assertEqual(c3, 400)
        c4, _ = _dispatch_http(
            handler_cls, "POST", "/routes/save", {"waypoints": ["原点", "不存在点"]}
        )
        self.assertEqual(c4, 400)
        c5, st_q = _dispatch_http(handler_cls, "GET", "/status?t=12345")
        self.assertEqual(c5, 200)
        self.assertEqual(st_q["state"], "ready")


if __name__ == "__main__":
    unittest.main()
