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


if __name__ == "__main__":
    unittest.main()
