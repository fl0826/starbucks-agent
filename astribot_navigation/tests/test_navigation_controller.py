import math
import threading
import time
import unittest
from unittest.mock import patch

from decision.navigation.controller import DryRunBackend, Navigator, Pose2D, relative_goal
from decision.navigation.ros2_backend import Ros2SshBackend, limit_command_pose
from tools import astribot_navigation as cli


class _TracingSlowBackend(DryRunBackend):
    is_dry_run = False

    def __init__(self, *, stuck: bool = False, delay_s: float = 0.005):
        super().__init__()
        self.stuck = stuck
        self.delay_s = delay_s
        self.events: list[str] = []
        self.first_command_seen = threading.Event()

    def command_pose(self, pose: Pose2D) -> None:
        self.first_command_seen.set()
        if self.delay_s:
            time.sleep(self.delay_s)
        self.events.append("command")
        if not self.stuck:
            super().command_pose(pose)
        else:
            self.commands.append(pose.normalized())

    def stop(self) -> None:
        self.events.append("stop")
        super().stop()


class NavigationControllerTest(unittest.TestCase):
    def test_relative_command_uses_start_yaw(self):
        start = Pose2D(2.0, 3.0, math.pi / 2)
        goal = relative_goal(start, forward_m=1.0, left_m=0.5, turn_deg=20.0)
        self.assertAlmostEqual(goal.x, 1.5, places=7)
        self.assertAlmostEqual(goal.y, 4.0, places=7)
        self.assertAlmostEqual(goal.yaw, math.pi / 2 + math.radians(20), places=7)

    def test_waypoints_are_bounded_and_reach_goal(self):
        backend = DryRunBackend()
        nav = Navigator(backend, max_step_m=0.02, max_step_rad=math.radians(3))
        result = nav.relative(forward_m=1.0, turn_deg=20.0)
        self.assertEqual(result["last_result"], "reached")
        self.assertAlmostEqual(backend.pose.x, 1.0, places=7)
        self.assertAlmostEqual(backend.pose.y, 0.0, places=7)
        self.assertAlmostEqual(backend.pose.yaw, math.radians(20), places=7)
        for a, b in zip(backend.commands, backend.commands[1:]):
            self.assertLessEqual(math.hypot(b.x - a.x, b.y - a.y), 0.020001)
            self.assertLessEqual(abs((b.yaw - a.yaw + math.pi) % (2 * math.pi) - math.pi), math.radians(3.0001))

    def test_stop_is_forwarded(self):
        backend = DryRunBackend()
        nav = Navigator(backend)
        nav.cancel()
        self.assertTrue(backend.stopped)
        self.assertEqual(nav.status()["last_result"], "stopped")

    def test_waypoints_start_and_end_smoothly(self):
        backend = DryRunBackend()
        nav = Navigator(backend, rate_hz=20.0, max_step_m=0.2)
        nav.goto(Pose2D(1.0, 0.0, 0.0))
        steps = [b.x - a.x for a, b in zip(backend.commands, backend.commands[1:])]
        self.assertGreater(len(steps), 3)
        self.assertLess(steps[0], steps[len(steps) // 2])
        self.assertLess(steps[-1], steps[len(steps) // 2])
        self.assertLessEqual(max(steps), 0.200001)

    def test_backend_command_limit_is_bounded(self):
        command = limit_command_pose(Pose2D(0.0, 0.0, 0.0), Pose2D(1.0, 0.0, math.pi))
        self.assertAlmostEqual(command.x, 0.02, places=7)
        self.assertAlmostEqual(abs(command.yaw), math.radians(3.0), places=7)

    def test_cancel_is_guaranteed_final_command_during_goto(self):
        backend = _TracingSlowBackend(delay_s=0.008)
        nav = Navigator(backend, rate_hz=40.0, min_duration_s=0.2, hold_timeout_s=0.2)
        outcome: dict = {}

        def _worker():
            outcome["result"] = nav.goto(Pose2D(0.5, 0.0, 0.0))

        thread = threading.Thread(target=_worker)
        thread.start()
        self.assertTrue(backend.first_command_seen.wait(1.0))
        nav.cancel()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome["result"]["last_result"], "stopped")
        self.assertTrue(backend.stopped)
        self.assertEqual(backend.events[-1], "stop")
        self.assertFalse(nav.active)

    def test_hold_timeout_calls_stop_and_defaults_to_2_5s(self):
        self.assertAlmostEqual(Navigator(DryRunBackend()).hold_timeout_s, 2.5, places=6)
        backend = _TracingSlowBackend(stuck=True, delay_s=0.0)
        nav = Navigator(
            backend,
            rate_hz=50.0,
            min_duration_s=0.04,
            hold_timeout_s=0.08,
            sleep_fn=lambda dt: time.sleep(min(dt, 0.01)),
        )
        result = nav.goto(Pose2D(0.05, 0.0, 0.0))
        self.assertEqual(result["last_result"], "timeout")
        self.assertTrue(backend.stopped)
        self.assertEqual(backend.events[-1], "stop")

    def test_ros2_backend_sync_pose_prevents_stale_commanded_pose_jump(self):
        backend = Ros2SshBackend.__new__(Ros2SshBackend)
        backend._pose = Pose2D(0.0, 0.0, 0.0)
        backend._commanded_pose = Pose2D(0.0, 0.0, 0.0)
        measured = [2.0, 0.0, 0.0]  # Robot moved externally to x=2.0m
        sent_commands: list[list[float]] = []

        def fake_request(payload):
            op = payload.get("op")
            if op == "check_exclusive":
                return {"ok": True, "pose": list(measured)}
            if op == "get_pose":
                return {"ok": True, "pose": list(measured)}
            if op == "command":
                cmd = list(payload["pose"])
                sent_commands.append(cmd)
                measured[:] = cmd
                return {"ok": True, "pose": list(measured)}
            if op == "stop":
                return {"ok": True, "pose": list(measured)}
            raise AssertionError(f"unexpected op: {op}")

        backend._request = fake_request
        nav = Navigator(
            backend,
            rate_hz=30.0,
            min_duration_s=0.05,
            hold_timeout_s=0.2,
            sleep_fn=lambda _dt: None,
        )
        result = nav.relative(forward_m=0.10)
        self.assertEqual(result["last_result"], "reached")
        self.assertGreater(len(sent_commands), 0)
        for cmd in sent_commands:
            self.assertGreaterEqual(cmd[0], 1.9999)
            self.assertLessEqual(cmd[0], 2.1001)
        self.assertAlmostEqual(measured[0], 2.10, places=3)

    def test_ros2_backend_stop_sends_burst_and_syncs_pose(self):
        backend = Ros2SshBackend.__new__(Ros2SshBackend)
        backend._pose = Pose2D(0.0, 0.0, 0.0)
        backend._commanded_pose = Pose2D(0.0, 0.0, 0.0)
        seen_payloads: list[dict] = []

        def fake_request(payload):
            seen_payloads.append(dict(payload))
            if payload.get("op") == "stop":
                return {"ok": True, "pose": [0.12, -0.34, 0.05]}
            raise AssertionError(f"unexpected op: {payload}")

        backend._request = fake_request
        backend.stop()
        self.assertEqual(len(seen_payloads), 1)
        self.assertEqual(seen_payloads[0]["op"], "stop")
        self.assertGreaterEqual(seen_payloads[0]["repeat"], 5)
        self.assertLessEqual(seen_payloads[0]["interval_s"], 0.05)
        self.assertAlmostEqual(backend._pose.x, 0.12, places=6)
        self.assertAlmostEqual(backend._commanded_pose.y, -0.34, places=6)

    def test_ros2_ssh_backend_enforces_motion_confirmation_lock(self):
        parser = cli.build_parser()
        locked_args = parser.parse_args(["--backend", "ros2-ssh", "--orin-host", "192.168.0.99", "status"])
        self.assertEqual(locked_args.orin_host, "192.168.0.99")
        with self.assertRaises(SystemExit):
            cli._backend(locked_args)

        wrong_confirm = parser.parse_args([
            "--backend", "ros2-ssh", "--enable-motion", "--confirm-motion", "NO", "status"
        ])
        with self.assertRaises(SystemExit):
            cli._backend(wrong_confirm)

        unlocked_args = parser.parse_args([
            "--backend", "ros2-ssh", "--orin-host", "192.168.0.99",
            "--enable-motion", "--confirm-motion", "MOVE", "status",
        ])
        with patch.object(cli, "Ros2SshBackend", return_value="fake-ros2") as mock_ros2:
            self.assertEqual(cli._backend(unlocked_args), "fake-ros2")
            mock_ros2.assert_called_once_with(ssh_host="192.168.0.99")

    def test_smoothstep_peak_speed_never_exceeds_configured_limits(self):
        backend = DryRunBackend()
        nav = Navigator(
            backend,
            max_linear_speed_mps=0.15,
            max_angular_speed_rps=math.radians(15.0),
            max_linear_accel_mps2=2.0,
            max_angular_accel_rps2=math.radians(180.0),
            rate_hz=30.0,
            max_step_m=0.5,
            max_step_rad=math.radians(45.0),
        )
        nav.goto(Pose2D(1.0, 0.0, 0.0))
        all_poses = [Pose2D(0.0, 0.0, 0.0), *backend.commands]
        peak_v = max(
            math.hypot(b.x - a.x, b.y - a.y) * nav.rate_hz
            for a, b in zip(all_poses, all_poses[1:])
        )
        self.assertLessEqual(peak_v, 0.1505)
        self.assertGreater(peak_v, 0.14)

        backend2 = DryRunBackend()
        nav2 = Navigator(
            backend2,
            max_linear_speed_mps=0.15,
            max_angular_speed_rps=math.radians(15.0),
            max_linear_accel_mps2=2.0,
            max_angular_accel_rps2=math.radians(180.0),
            rate_hz=30.0,
            max_step_m=0.5,
            max_step_rad=math.radians(45.0),
        )
        nav2.goto(Pose2D(0.0, 0.0, math.radians(90.0)))
        all_rot = [Pose2D(0.0, 0.0, 0.0), *backend2.commands]
        peak_w = max(
            abs((b.yaw - a.yaw + math.pi) % (2 * math.pi) - math.pi) * nav2.rate_hz
            for a, b in zip(all_rot, all_rot[1:])
        )
        self.assertLessEqual(peak_w, math.radians(15.05))
        self.assertGreater(peak_w, math.radians(14.0))

    def test_tracking_error_cutoff_stops_stuck_robot_early(self):
        backend = _TracingSlowBackend(stuck=True, delay_s=0.0)
        nav = Navigator(
            backend,
            rate_hz=30.0,
            min_duration_s=0.1,
            max_tracking_error_m=0.15,
            sleep_fn=lambda _dt: None,
        )
        result = nav.goto(Pose2D(0.35, 0.0, 0.0))
        self.assertEqual(result["last_result"], "error")
        self.assertTrue(str(result["last_error"]).startswith("tracking_error_exceeded:"))
        self.assertTrue(backend.stopped)
        self.assertEqual(backend.events[-1], "stop")
        self.assertFalse(nav.active)
        # Must trip well before sending commands all the way to 0.35m
        self.assertLess(max(c.x for c in backend.commands), 0.18)

    def test_tracking_error_cutoff_stops_on_yaw_deviation(self):
        backend = _TracingSlowBackend(stuck=True, delay_s=0.0)
        nav = Navigator(
            backend,
            rate_hz=30.0,
            min_duration_s=0.1,
            max_tracking_error_rad=math.radians(12.0),
            sleep_fn=lambda _dt: None,
        )
        result = nav.goto(Pose2D(0.0, 0.0, math.radians(30.0)))
        self.assertEqual(result["last_result"], "error")
        self.assertIn("tracking_error_exceeded:", str(result["last_error"]))
        self.assertTrue(backend.stopped)
        self.assertEqual(backend.events[-1], "stop")

    def test_ros2_backend_exclusivity_gate_blocks_motion_before_any_command(self):
        backend = Ros2SshBackend.__new__(Ros2SshBackend)
        backend._pose = Pose2D(0.0, 0.0, 0.0)
        backend._commanded_pose = Pose2D(0.0, 0.0, 0.0)
        seen_ops: list[str] = []

        def fake_request(payload):
            op = payload.get("op")
            seen_ops.append(op)
            if op == "check_exclusive":
                raise RuntimeError("chassis_topic_conflict:检测到其他底盘发布者(2个: vr_control)，禁止启动导航")
            raise AssertionError(f"motion op must not run after conflict: {op}")

        backend._request = fake_request
        nav = Navigator(backend, sleep_fn=lambda _dt: None)
        with self.assertRaisesRegex(RuntimeError, "chassis_topic_conflict"):
            nav.relative(forward_m=0.10)
        self.assertEqual(seen_ops, ["check_exclusive"])
        self.assertFalse(nav.active)

    def test_remote_bridge_source_compiles_and_enforces_exclusivity(self):
        import sys
        import types
        from unittest import mock
        from decision.navigation.ros2_backend import _REMOTE_BRIDGE

        # Ensure embedded Orin ROS 2 bridge script has valid Python syntax
        compile(_REMOTE_BRIDGE, "<nav-bridge>", "exec")
        self.assertIn("def check_exclusive(", _REMOTE_BRIDGE)
        self.assertIn("def check_runtime_exclusive(", _REMOTE_BRIDGE)
        self.assertIn("count_publishers(", _REMOTE_BRIDGE)
        self.assertIn("chassis_topic_conflict:", _REMOTE_BRIDGE)

        # Behaviorally test Bridge's exclusivity gate against mocked ROS 2 graph
        class _FakeNode:
            def __init__(self, name):
                self._name = name
                self._pubs = []
                self._raise_info = False
                self._clock_ns = 1_000_000_000
                self._published = []

            def get_name(self):
                return self._name

            def create_publisher(self, *_a, **_kw):
                return types.SimpleNamespace(publish=lambda m: self._published.append(m))

            def create_subscription(self, *_a, **_kw):
                return object()

            def count_publishers(self, _topic):
                return len(self._pubs)

            def get_publishers_info_by_topic(self, _topic):
                if self._raise_info:
                    raise RuntimeError("graph unavailable")
                return [types.SimpleNamespace(node_name=n) for n in self._pubs]

            def get_clock(self):
                def _now():
                    self._clock_ns += 1_000
                    sec, nsec = divmod(self._clock_ns, 1_000_000_000)
                    return types.SimpleNamespace(
                        to_msg=lambda: types.SimpleNamespace(sec=sec, nanosec=nsec)
                    )
                return types.SimpleNamespace(now=_now)

        fake_mods = {
            "rclpy": types.ModuleType("rclpy"),
            "rclpy.node": types.ModuleType("rclpy.node"),
            "rclpy.qos": types.ModuleType("rclpy.qos"),
            "astribot_msgs": types.ModuleType("astribot_msgs"),
            "astribot_msgs.msg": types.ModuleType("astribot_msgs.msg"),
            "sensor_msgs": types.ModuleType("sensor_msgs"),
            "sensor_msgs.msg": types.ModuleType("sensor_msgs.msg"),
            "sensor_msgs_py": types.ModuleType("sensor_msgs_py"),
        }
        fake_mods["rclpy.node"].Node = _FakeNode
        fake_mods["rclpy.qos"].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
        fake_mods["rclpy.qos"].ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=2)
        fake_mods["rclpy.qos"].QoSProfile = lambda **kw: kw
        fake_mods["astribot_msgs.msg"].RobotJointController = lambda: types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=None),
            mode=0,
            name=[],
            command=[],
        )
        fake_mods["astribot_msgs.msg"].RobotJointState = object
        fake_mods["sensor_msgs.msg"].CompressedImage = object
        fake_mods["sensor_msgs.msg"].LaserScan = object
        fake_mods["sensor_msgs.msg"].PointCloud2 = object
        fake_mods["sensor_msgs_py"].point_cloud2 = object()

        bridge_defs = _REMOTE_BRIDGE.split("\nrclpy.init()", 1)[0]
        ns: dict = {}
        with mock.patch.dict(sys.modules, fake_mods):
            exec(compile(bridge_defs, "<nav-bridge-defs>", "exec"), ns)
            bridge = ns["Bridge"]()

            # 1. Idle Astribot SDK handles + transient unknown discovery pass when quiet
            bridge._pubs = [
                "infra_navigation_bridge",
                "robotics_library_astribot_chassis_internal",
                "robotics_library_astribot_chassis_internal",
                "_NODE_NAME_UNKNOWN_",
            ]
            ok, err = bridge.check_exclusive(quiet_window_s=0.0)
            self.assertTrue(ok, err)
            self.assertIsNone(err)

            # 2. Loopback of our own published command does NOT trip runtime check
            own_stamp = bridge.get_clock().now().to_msg()
            bridge._record_own_stamp(own_stamp)
            bridge._cmd_monitor(types.SimpleNamespace(header=types.SimpleNamespace(stamp=own_stamp)))
            ok, err = bridge.check_runtime_exclusive()
            self.assertTrue(ok, err)

            # 3. Any external packet (even from passive SDK handle) trips both gates
            ext_stamp = types.SimpleNamespace(sec=42, nanosec=7)
            bridge._cmd_monitor(types.SimpleNamespace(header=types.SimpleNamespace(stamp=ext_stamp)))
            ok_rt, err_rt = bridge.check_runtime_exclusive()
            self.assertFalse(ok_rt)
            self.assertIn("chassis_topic_conflict:", str(err_rt))
            ok_pre, err_pre = bridge.check_exclusive(quiet_window_s=0.0)
            self.assertFalse(ok_pre)
            self.assertIn("chassis_topic_conflict:", str(err_pre))

            # Clear external timer and test publisher-name rejections
            bridge._last_ext_cmd_mono = 0.0

            # 4. Duplicate infra_navigation_bridge is rejected even when quiet
            bridge._pubs = ["infra_navigation_bridge", "infra_navigation_bridge"]
            ok_dup, err_dup = bridge.check_exclusive(quiet_window_s=0.0)
            self.assertFalse(ok_dup)
            self.assertIn("重复导航桥接", str(err_dup))

            # 5. Named third-party direct publisher is rejected even when quiet
            bridge._pubs = ["infra_navigation_bridge", "rogue_chassis_pub"]
            ok_other, err_other = bridge.check_exclusive(quiet_window_s=0.0)
            self.assertFalse(ok_other)
            self.assertIn("rogue_chassis_pub", str(err_other))

            # 6. Publisher info query failure fails closed when count > 1
            bridge._pubs = ["infra_navigation_bridge", "robotics_library_astribot_chassis_internal"]
            bridge._raise_info = True
            ok_fail, err_fail = bridge.check_exclusive(quiet_window_s=0.0)
            self.assertFalse(ok_fail)
            self.assertIn("无法识别其他底盘发布者", str(err_fail))

            # 7. Lazy image/scan processing outside callbacks
            img_msg = types.SimpleNamespace(
                data=b"jpeg-bytes",
                format="jpeg",
                header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=10, nanosec=20)),
            )
            bridge._image(img_msg)
            img_out = bridge.get_image()
            self.assertEqual(img_out["format"], "jpeg")
            self.assertEqual(img_out["stamp"], {"sec": 10, "nanosec": 20})

            # 8. Bridge.stop() must NEVER publish mode=2 [0,0,0] (which poisons SDK
            # get_desired_joints_position into commanding origin (0,0,0)); it must
            # skip when pose is unavailable and otherwise hold current pose in mode=1.
            bridge._published.clear()
            bridge.stop(repeat=3, interval_s=0.0)
            self.assertEqual(bridge._published, [])

            bridge._state(types.SimpleNamespace(position=[0.397, 0.0069, -0.2169]))
            bridge.stop(repeat=3, interval_s=0.0)
            self.assertEqual(len(bridge._published), 3)
            for msg in bridge._published:
                self.assertEqual(msg.mode, 1)
                self.assertEqual(
                    msg.name,
                    ["astribot_chassis_x", "astribot_chassis_y", "astribot_chassis_z_rot"],
                )
                self.assertEqual(
                    msg.command,
                    [0.397, 0.0069, -0.2169, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                )

    def test_hold_loop_holds_goal_monotonically_when_feedback_lags(self):
        class LaggingBackend(DryRunBackend):
            is_dry_run = False

            def __init__(self):
                super().__init__()
                self.hold_reads = 0

            def command_pose(self, pose: Pose2D) -> None:
                self.commands.append(pose.normalized())
                # Lag 0.08m behind commanded x during trajectory
                self.pose = Pose2D(max(0.0, pose.x - 0.08), pose.y, pose.yaw)

            def get_pose(self) -> Pose2D:
                # During hold loop, catch up over 3 reads
                if self.commands and abs(self.commands[-1].x - 0.20) < 1e-6:
                    self.hold_reads += 1
                    if self.hold_reads >= 3:
                        self.pose = Pose2D(0.20, 0.0, 0.0)
                return self.pose

        backend = LaggingBackend()
        nav = Navigator(
            backend,
            rate_hz=30.0,
            min_duration_s=0.05,
            hold_timeout_s=1.0,
            sleep_fn=lambda _dt: None,
        )
        res = nav.goto(Pose2D(0.20, 0.0, 0.0))
        self.assertEqual(res["last_result"], "reached")
        # Commanded x must be monotonically non-decreasing (never step backwards during hold)
        xs = [c.x for c in backend.commands]
        for prev_x, next_x in zip(xs, xs[1:]):
            self.assertGreaterEqual(next_x + 1e-9, prev_x)
        self.assertAlmostEqual(xs[-1], 0.20, places=6)

    def test_mid_motion_exception_triggers_stop_except_bridge_conflict(self):
        class CrashMidMoveBackend(DryRunBackend):
            is_dry_run = False

            def __init__(self, error_msg: str):
                super().__init__()
                self.error_msg = error_msg
                self.stop_calls = 0

            def command_pose(self, pose: Pose2D) -> None:
                super().command_pose(pose)
                if len(self.commands) == 2:
                    raise RuntimeError(self.error_msg)

            def stop(self) -> None:
                self.stop_calls += 1
                super().stop()

        b1 = CrashMidMoveBackend("ssh link broken")
        nav1 = Navigator(b1, rate_hz=30.0, min_duration_s=0.1, sleep_fn=lambda _dt: None)
        with self.assertRaisesRegex(RuntimeError, "ssh link broken"):
            nav1.goto(Pose2D(0.2, 0.0, 0.0))
        self.assertEqual(b1.stop_calls, 1)
        self.assertFalse(nav1.active)

        # Bridge already stops chassis on chassis_topic_conflict; avoid duplicate stop
        b2 = CrashMidMoveBackend("chassis_topic_conflict:运动中检测到外部底盘指令")
        nav2 = Navigator(b2, rate_hz=30.0, min_duration_s=0.1, sleep_fn=lambda _dt: None)
        with self.assertRaisesRegex(RuntimeError, "chassis_topic_conflict"):
            nav2.goto(Pose2D(0.2, 0.0, 0.0))
        self.assertEqual(b2.stop_calls, 0)
        self.assertFalse(nav2.active)

    def test_bool_rejected_and_missing_feedback_preserves_measured_pose(self):
        with self.assertRaises(ValueError):
            Pose2D(True, 0.0, 0.0)
        with self.assertRaises(ValueError):
            relative_goal(Pose2D(0.0, 0.0, 0.0), forward_m=True)
        nav = Navigator(DryRunBackend())
        with self.assertRaises(ValueError):
            nav.relative(left_m=False)

        backend = Ros2SshBackend.__new__(Ros2SshBackend)
        backend._pose = Pose2D(0.0, 0.0, 0.0)
        backend._commanded_pose = Pose2D(0.0, 0.0, 0.0)
        backend._request = lambda _payload: {"ok": True}  # missing measured pose
        backend.command_pose(Pose2D(0.02, 0.0, 0.0))
        # Must keep previous measured pose (0.0) instead of faking 0.02
        self.assertAlmostEqual(backend.last_measured_pose().x, 0.0, places=6)
        self.assertAlmostEqual(backend._commanded_pose.x, 0.02, places=6)

    def test_cancel_if_active_skips_backend_stop_when_idle_and_brakes_when_moving(self):
        idle_backend = _TracingSlowBackend(delay_s=0.0)
        idle_nav = Navigator(idle_backend, rate_hz=30.0)
        self.assertFalse(idle_nav.cancel_if_active())
        self.assertFalse(idle_backend.stopped)
        self.assertEqual(idle_backend.events, [])

        moving_backend = _TracingSlowBackend(delay_s=0.02)
        moving_nav = Navigator(moving_backend, rate_hz=30.0, min_duration_s=0.3, sleep_fn=lambda _dt: None)
        outcome: dict = {}
        worker = threading.Thread(target=lambda: outcome.setdefault("res", moving_nav.goto(Pose2D(0.5, 0.0, 0.0))))
        worker.start()
        self.assertTrue(moving_backend.first_command_seen.wait(timeout=2.0))
        self.assertTrue(moving_nav.cancel_if_active())
        worker.join(timeout=2.0)
        self.assertTrue(moving_backend.stopped)
        self.assertEqual(moving_backend.events[-1], "stop")
        self.assertEqual(outcome["res"]["last_result"], "stopped")

    def test_shutdown_latch_pre_motion_cancel_and_bridge_nan_guard(self):
        # 1. cancel_if_active(closing=True) permanently blocks new moves without idle stop
        b_close = _TracingSlowBackend(delay_s=0.0)
        nav_close = Navigator(b_close, rate_hz=30.0)
        self.assertFalse(nav_close.cancel_if_active(closing=True))
        self.assertEqual(b_close.events, [])
        with self.assertRaisesRegex(RuntimeError, "navigator is closing"):
            nav_close.goto(Pose2D(0.1, 0.0, 0.0))
        self.assertEqual(b_close.events, [])

        # 2. Cancelling during check_exclusive (before first command_pose) sends 0 stops
        class SlowExclusiveBackend(_TracingSlowBackend):
            def __init__(self):
                super().__init__(delay_s=0.0)
                self.in_exclusive = threading.Event()
                self.release_exclusive = threading.Event()

            def check_exclusive(self):
                self.in_exclusive.set()
                self.release_exclusive.wait(timeout=2.0)

        b_ex = SlowExclusiveBackend()
        nav_ex = Navigator(b_ex, rate_hz=30.0, sleep_fn=lambda _dt: None)
        out: dict = {}
        t = threading.Thread(target=lambda: out.setdefault("res", nav_ex.goto(Pose2D(0.2, 0.0, 0.0))))
        t.start()
        self.assertTrue(b_ex.in_exclusive.wait(timeout=2.0))
        self.assertTrue(nav_ex.cancel_if_active(closing=True))
        b_ex.release_exclusive.set()
        t.join(timeout=2.0)
        self.assertEqual(out["res"]["last_result"], "stopped")
        self.assertEqual(b_ex.events, [])
        self.assertFalse(b_ex.stopped)

        # 3. Remote Bridge._state ignores NaN/inf samples instead of poisoning pose
        import sys
        import types
        from unittest import mock
        from decision.navigation.ros2_backend import _REMOTE_BRIDGE

        class _MinimalNode:
            def __init__(self, name):
                self._name = name
                self._published = []

            def get_name(self):
                return self._name

            def create_publisher(self, *_a, **_kw):
                return types.SimpleNamespace(publish=lambda m: self._published.append(m))

            def create_subscription(self, *_a, **_kw):
                return object()

        fake_mods = {
            "rclpy": types.ModuleType("rclpy"),
            "rclpy.node": types.ModuleType("rclpy.node"),
            "rclpy.qos": types.ModuleType("rclpy.qos"),
            "astribot_msgs": types.ModuleType("astribot_msgs"),
            "astribot_msgs.msg": types.ModuleType("astribot_msgs.msg"),
            "sensor_msgs": types.ModuleType("sensor_msgs"),
            "sensor_msgs.msg": types.ModuleType("sensor_msgs.msg"),
            "sensor_msgs_py": types.ModuleType("sensor_msgs_py"),
        }
        fake_mods["rclpy.node"].Node = _MinimalNode
        fake_mods["rclpy.qos"].HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
        fake_mods["rclpy.qos"].ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=2)
        fake_mods["rclpy.qos"].QoSProfile = lambda **kw: kw
        fake_mods["astribot_msgs.msg"].RobotJointController = object
        fake_mods["astribot_msgs.msg"].RobotJointState = object
        fake_mods["sensor_msgs.msg"].CompressedImage = object
        fake_mods["sensor_msgs.msg"].LaserScan = object
        fake_mods["sensor_msgs.msg"].PointCloud2 = object
        fake_mods["sensor_msgs_py"].point_cloud2 = object()

        bridge_defs = _REMOTE_BRIDGE.split("\nrclpy.init()", 1)[0]
        ns: dict = {}
        with mock.patch.dict(sys.modules, fake_mods):
            exec(compile(bridge_defs, "<nav-bridge-nan>", "exec"), ns)
            bridge = ns["Bridge"]()
            bridge._state(types.SimpleNamespace(position=[0.25, -0.10, 0.5]))
            bridge._state(types.SimpleNamespace(position=[float("nan"), 0.0, 0.0]))
            bridge._state(types.SimpleNamespace(position=[0.0, float("inf"), 0.0]))
            self.assertEqual(bridge.get_pose(), [0.25, -0.10, 0.5])


if __name__ == "__main__":
    unittest.main()
