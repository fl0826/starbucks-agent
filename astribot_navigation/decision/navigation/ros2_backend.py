"""ROS 2 bridge backend for the Orin Astribot chassis.

The web service runs on the x86 development host while this backend keeps a
small ROS 2 node on the robot's Orin host over an SSH stdio channel.
"""

from __future__ import annotations

import base64
from collections import deque
from contextlib import nullcontext
import json
import math
import os
import select
import subprocess
import threading
import time
from typing import Any

from .controller import Pose2D, normalize_angle


_REMOTE_BRIDGE = r'''
from collections import deque
import json
import base64
import math
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from astribot_msgs.msg import RobotJointController, RobotJointState
from sensor_msgs.msg import CompressedImage, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2


CHASSIS_COMMAND_TOPIC = "/astribot_chassis/joint_space_command"
CHASSIS_JOINT_NAMES = ["astribot_chassis_x", "astribot_chassis_y", "astribot_chassis_z_rot"]
# Official Astribot SDK clients (e.g. always-on boot daemon web_control_client,
# upper-body-only VLA bridges) unconditionally create an idle publisher under
# this internal node name on init.  Allow them as passive handles ONLY when the
# topic carries zero external traffic; any packet they send is still blocked by
# the pre-start quiet window and the mid-motion external-command monitor.
PASSIVE_SDK_PUBLISHER_NODES = frozenset({
    "robotics_library_astribot_chassis_internal",
})
TRANSIENT_UNKNOWN_PUBLISHER_NODES = frozenset({
    "",
    "_NODE_NAME_UNKNOWN_",
})


class Bridge(Node):
    def __init__(self):
        super().__init__("infra_navigation_bridge")
        qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        cmd_monitor_qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.cmd_topic = CHASSIS_COMMAND_TOPIC
        self.pub = self.create_publisher(
            RobotJointController,
            self.cmd_topic,
            qos,
        )
        self.pose = None
        self._scan_msg = None
        self._points_msg = None
        self._image_msg = None
        self.lock = threading.Lock()
        self._own_cmd_stamps = deque(maxlen=128)
        self._own_cmd_stamp_set = set()
        self._last_ext_cmd_mono = 0.0
        self._ext_cmd_count = 0
        self.create_subscription(
            RobotJointController,
            self.cmd_topic,
            self._cmd_monitor,
            cmd_monitor_qos,
        )
        self.create_subscription(
            RobotJointState,
            "/astribot_chassis/joint_space_states",
            self._state,
            qos,
        )
        self.create_subscription(
            LaserScan,
            "/astribot_lidar/left_scan",
            self._scan,
            qos,
        )
        self.create_subscription(
            PointCloud2,
            "/livox/lidar_front",
            self._point_cloud,
            qos,
        )
        self.create_subscription(
            CompressedImage,
            "/astribot_camera/head_rgbd/color_compress/compressed",
            self._image,
            qos,
        )

    def _state(self, msg):
        if len(msg.position) >= 3:
            vals = [float(msg.position[0]), float(msg.position[1]), float(msg.position[2])]
            if all(math.isfinite(v) for v in vals):
                with self.lock:
                    self.pose = vals

    def get_pose(self):
        with self.lock:
            return None if self.pose is None else list(self.pose)

    def _scan(self, msg):
        with self.lock:
            self._scan_msg = msg

    def get_scan(self):
        with self.lock:
            points_msg = self._points_msg
            scan_msg = self._scan_msg
        if points_msg is not None:
            # Livox publishes a dense 3-D cloud.  Voxelise lazily outside the
            # spin thread so 250 Hz chassis state and cmd monitor callbacks
            # never stall behind point cloud processing.
            points = []
            cells = set()
            for p in point_cloud2.read_points(points_msg, field_names=("x", "y", "z"), skip_nans=True):
                x, y, z = float(p[0]), float(p[1]), float(p[2])
                distance = (x * x + y * y) ** 0.5
                if not (0.35 <= distance <= 8.0 and -0.5 <= z <= 1.5):
                    continue
                cell = (int(x / 0.08), int(y / 0.08))
                if cell in cells:
                    continue
                cells.add(cell)
                points.append([x, y])
                if len(points) >= 2500:
                    break
            return {"points": points}
        if scan_msg is None:
            return None
        return {
            "ranges": [float(v) for v in scan_msg.ranges],
            "angle_min": float(scan_msg.angle_min),
            "angle_increment": float(scan_msg.angle_increment),
            "range_min": float(scan_msg.range_min),
            "range_max": float(scan_msg.range_max),
        }

    def _image(self, msg):
        with self.lock:
            self._image_msg = msg

    def get_image(self):
        with self.lock:
            msg = self._image_msg
        if msg is None:
            return None
        return {
            "data": base64.b64encode(bytes(msg.data)).decode("ascii"),
            "format": str(msg.format),
            "stamp": {
                "sec": int(msg.header.stamp.sec),
                "nanosec": int(msg.header.stamp.nanosec),
            },
        }

    def _point_cloud(self, msg):
        with self.lock:
            self._points_msg = msg

    def _cmd_monitor(self, msg):
        key = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))
        now = time.monotonic()
        with self.lock:
            if key in self._own_cmd_stamp_set:
                return
            self._last_ext_cmd_mono = now
            self._ext_cmd_count += 1

    def _record_own_stamp(self, stamp):
        key = (int(stamp.sec), int(stamp.nanosec))
        with self.lock:
            if key not in self._own_cmd_stamp_set:
                if len(self._own_cmd_stamps) == self._own_cmd_stamps.maxlen:
                    old = self._own_cmd_stamps.popleft()
                    self._own_cmd_stamp_set.discard(old)
                self._own_cmd_stamps.append(key)
                self._own_cmd_stamp_set.add(key)

    def _inspect_publishers(self):
        pub_count = int(self.count_publishers(self.cmd_topic))
        self_name = str(self.get_name() or "")
        self_count = 0
        blocking_nodes = []
        info_ok = False
        try:
            infos = list(self.get_publishers_info_by_topic(self.cmd_topic))
            info_ok = True
            for info in infos:
                name = str(getattr(info, "node_name", "") or "")
                if name == self_name:
                    self_count += 1
                elif name in PASSIVE_SDK_PUBLISHER_NODES or name in TRANSIENT_UNKNOWN_PUBLISHER_NODES:
                    continue
                else:
                    blocking_nodes.append(name)
        except Exception:
            info_ok = False
        return pub_count, self_count, blocking_nodes, info_ok

    def _publisher_conflict_error(self):
        pub_count, self_count, blocking_nodes, info_ok = (
            self._inspect_publishers()
        )
        if not info_ok:
            if pub_count > 1:
                return (
                    f"chassis_topic_conflict:无法识别其他底盘发布者"
                    f"(共{pub_count}个)，禁止启动导航"
                )
            return None
        if self_count > 1:
            return (
                f"chassis_topic_conflict:检测到重复导航桥接发布者"
                f"({self.get_name()} x{self_count})，禁止启动导航"
            )
        if blocking_nodes:
            who = ", ".join(sorted(set(blocking_nodes)))
            return (
                f"chassis_topic_conflict:检测到其他底盘发布者"
                f"({pub_count}个: {who})，禁止启动导航"
            )
        return None

    def check_exclusive(self, quiet_window_s=0.25):
        window = max(0.0, min(float(quiet_window_s), 2.0))
        err = self._publisher_conflict_error()
        if err:
            return False, err
        with self.lock:
            ext_before = self._ext_cmd_count
            recent_ext = (
                self._last_ext_cmd_mono > 0.0
                and (time.monotonic() - self._last_ext_cmd_mono) <= max(window, 0.30)
            )
        if recent_ext:
            return False, "chassis_topic_conflict:近期检测到外部底盘指令，禁止启动导航"
        if window > 0.0:
            time.sleep(window)
        err = self._publisher_conflict_error()
        if err:
            return False, err
        with self.lock:
            ext_delta = self._ext_cmd_count - ext_before
        if ext_delta > 0:
            return False, (
                f"chassis_topic_conflict:静默窗口({window:.2f}s)内收到{ext_delta}条外部底盘指令，禁止启动导航"
            )
        return True, None

    def check_runtime_exclusive(self, recent_window_s=0.30):
        err = self._publisher_conflict_error()
        if err:
            return False, err
        with self.lock:
            recent_ext = (
                self._last_ext_cmd_mono > 0.0
                and (time.monotonic() - self._last_ext_cmd_mono) <= float(recent_window_s)
            )
        if recent_ext:
            return False, "chassis_topic_conflict:运动中检测到外部底盘指令，已拒绝继续下发并触发刹停"
        return True, None

    def position(self, pose):
        msg = RobotJointController()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.mode = 1
        msg.name = list(CHASSIS_JOINT_NAMES)
        msg.command = [float(x) for x in pose] + [0.0, 0.0, 0.0] + [0.0, 0.0, 0.0]
        self._record_own_stamp(msg.header.stamp)
        self.pub.publish(msg)

    def stop(self, repeat=12, interval_s=0.02):
        # Hold the measured current pose in position mode (mode=1) with zero
        # velocity/acceleration instead of sending velocity mode (mode=2) with
        # command=[0, 0, 0]. Astribot SDK get_desired_joints_position() reads
        # command[0:3] without checking mode, so mode=2 [0, 0, 0] poisons other
        # SDK clients (e.g. teleop) into commanding a jump back to origin (0,0,0).
        hold_pose = self.get_pose()
        if (
            hold_pose is None
            or len(hold_pose) != 3
            or not all(math.isfinite(float(x)) for x in hold_pose)
        ):
            return False
        count = max(1, int(repeat))
        step = max(0.0, float(interval_s))
        for idx in range(count):
            self.position(hold_pose)
            if idx + 1 < count and step > 0.0:
                time.sleep(step)
        return True


def reply(obj, req_id=None):
    if req_id is not None:
        obj = dict(obj)
        obj["id"] = req_id
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


rclpy.init()
node = Bridge()
spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
spin_thread.start()
deadline = time.monotonic() + 8.0
while node.get_pose() is None and time.monotonic() < deadline:
    time.sleep(0.05)
if node.get_pose() is None:
    reply({"ok": False, "error": "no chassis state received from ROS 2"})
else:
    reply({"ok": True, "pose": node.get_pose()})

for raw in sys.stdin:
    req_id = None
    try:
        req = json.loads(raw)
        req_id = req.get("id")
        op = req.get("op")
        if op == "get_pose":
            pose = node.get_pose()
            if pose is None:
                reply({"ok": False, "error": "chassis state unavailable"}, req_id)
            else:
                reply({"ok": True, "pose": pose}, req_id)
        elif op == "check_exclusive":
            ok, err = node.check_exclusive(
                quiet_window_s=req.get("quiet_window_s", 0.25),
            )
            if ok:
                reply({"ok": True, "pose": node.get_pose()}, req_id)
            else:
                reply({"ok": False, "error": err, "pose": node.get_pose()}, req_id)
        elif op == "command":
            pose = req.get("pose")
            if not isinstance(pose, list) or len(pose) != 3:
                reply({"ok": False, "error": "pose must contain x, y, yaw"}, req_id)
            else:
                ok, err = node.check_runtime_exclusive()
                if not ok:
                    node.stop(repeat=12, interval_s=0.02)
                    reply({"ok": False, "error": err, "pose": node.get_pose()}, req_id)
                else:
                    node.position(pose)
                    reply({"ok": True, "pose": node.get_pose()}, req_id)
        elif op == "get_scan":
            reply({"ok": True, "scan": node.get_scan()}, req_id)
        elif op == "get_image":
            reply({"ok": True, "image": node.get_image()}, req_id)
        elif op == "stop":
            held = node.stop(
                repeat=req.get("repeat", 12),
                interval_s=req.get("interval_s", 0.02),
            )
            reply({"ok": True, "held": held, "pose": node.get_pose()}, req_id)
        elif op == "close":
            reply({"ok": True}, req_id)
            break
        else:
            reply({"ok": False, "error": "unknown operation"}, req_id)
    except Exception as exc:
        reply({"ok": False, "error": str(exc)}, req_id)

rclpy.shutdown()
'''


def limit_command_pose(
    current: Pose2D,
    target: Pose2D,
    *,
    max_step_m: float = 0.02,
    max_step_rad: float = math.radians(3.0),
) -> Pose2D:
    """Clamp a chassis command so a caller cannot create a large jump."""
    target = target.normalized()
    dx, dy = target.x - current.x, target.y - current.y
    distance = math.hypot(dx, dy)
    scale = min(1.0, max_step_m / distance) if distance else 1.0
    dyaw = normalize_angle(target.yaw - current.yaw)
    yaw_scale = min(1.0, max_step_rad / abs(dyaw)) if dyaw else 1.0
    return Pose2D(
        current.x + dx * scale,
        current.y + dy * scale,
        normalize_angle(current.yaw + dyaw * yaw_scale),
    )


class Ros2SshBackend:
    """Chassis backend that publishes official ROS 2 messages on the Orin host."""

    is_dry_run = False
    STOP_BURST_COUNT = 12
    STOP_BURST_INTERVAL_S = 0.02
    EXCLUSIVE_QUIET_WINDOW_S = 0.25

    def __init__(
        self,
        *,
        ssh_host: str = "192.168.0.11",
        ssh_user: str = "astribot",
        ssh_timeout_s: float = 8.0,
    ) -> None:
        if not ssh_host or not ssh_user:
            raise ValueError("ssh_host and ssh_user are required")
        self._timeout = float(ssh_timeout_s)
        if not math.isfinite(self._timeout) or self._timeout <= 0:
            raise ValueError("ssh_timeout_s must be positive and finite")
        payload = base64.b64encode(_REMOTE_BRIDGE.encode("utf-8")).decode("ascii")
        remote = (
            "source /opt/astribot_ros/middle_ware/local_setup.bash >/dev/null 2>&1; "
            "source /opt/astribot_ros/software/local_setup.bash >/dev/null 2>&1; "
            "source /opt/astribot_ros/third_pkg/local_setup.bash >/dev/null 2>&1; "
            "source /opt/astribot_ros/robot_system_ctrl/ros_env.sh >/dev/null 2>&1; "
            "export PYTHONPATH=/opt/astribot_ros/middle_ware/local/lib/python3.10/dist-packages:/opt/astribot_ros/middle_ware/lib/python3.10/dist-packages:/opt/astribot_ros/middle_ware/lib/python3.10/site-packages:/opt/astribot_ros/software/astribot_msgs/local/lib/python3.10/dist-packages:$PYTHONPATH; "
            "export LD_LIBRARY_PATH=/opt/astribot_ros/middle_ware/lib:/opt/astribot_ros/software/astribot_msgs/lib:/opt/astribot_ros/software/astribot_base/lib:/opt/astribot_ros/software/astribot_base_third_party/lib:/opt/astribot_ros/third_pkg/pcl_msgs/lib:$LD_LIBRARY_PATH; "
            "exec python3 -u -c "
            f'"import base64; exec(compile(base64.b64decode(\'{payload}\'), \'<nav-bridge>\', \'exec\'))"'
        )
        self._proc = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                f"ConnectTimeout={max(1, int(self._timeout))}",
                f"{ssh_user}@{ssh_host}",
                "bash",
                "-lc",
                remote,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False,
            bufsize=0,
        )
        self._lock = threading.Lock()
        self._pose_lock = threading.Lock()
        self._stdout_buf = bytearray()
        self._next_req_id = 0
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="ros2-bridge-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        try:
            # Give the Orin bridge slightly more than its 8s initial ROS pose wait
            # so any remote "no chassis state received" error arrives intact.
            initial = self._read_response(timeout_s=self._timeout + 4.0)
            if not initial.get("ok"):
                raise RuntimeError(initial.get("error", "ROS 2 bridge failed to start"))
            self._pose = Pose2D(*map(float, initial["pose"])).normalized()
            self._commanded_pose = self._pose
        except Exception:
            self.close()
            raise

    def _pose_guard(self):
        lock = getattr(self, "_pose_lock", None)
        return lock if lock is not None else nullcontext()

    def _drain_stderr(self) -> None:
        stderr = getattr(self._proc, "stderr", None)
        if stderr is None:
            return
        try:
            for raw_line in stderr:
                text = (
                    raw_line.decode("utf-8", errors="replace").strip()
                    if isinstance(raw_line, (bytes, bytearray))
                    else str(raw_line).strip()
                )
                if text:
                    self._stderr_lines.append(text)
        except Exception:
            pass

    def _stderr_tail(self) -> str:
        lines = getattr(self, "_stderr_lines", None)
        if not lines:
            return ""
        return " | ".join(list(lines)[-6:])

    def _terminate_proc(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _write_json_line(self, payload: dict[str, Any]) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("ROS 2 bridge stdin is unavailable")
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()

    def _read_response(
        self,
        *,
        expected_id: int | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        stdout = self._proc.stdout
        if stdout is None:
            raise RuntimeError("ROS 2 bridge stdout is unavailable")
        buf = getattr(self, "_stdout_buf", None)
        if buf is None:
            buf = bytearray()
            self._stdout_buf = buf
        fd = stdout.fileno()
        budget = self._timeout if timeout_s is None else max(0.05, float(timeout_s))
        deadline = time.monotonic() + budget
        while True:
            nl = buf.find(b"\n")
            while nl < 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = self._stderr_tail()
                    raise TimeoutError(detail or "timed out waiting for ROS 2 bridge")
                ready, _, _ = select.select([fd], [], [], remaining)
                if not ready:
                    detail = self._stderr_tail()
                    raise TimeoutError(detail or "timed out waiting for ROS 2 bridge")
                chunk = os.read(fd, 4096)
                if not chunk:
                    detail = self._stderr_tail()
                    raise RuntimeError(detail or "ROS 2 bridge exited")
                buf.extend(chunk)
                nl = buf.find(b"\n")
            line = bytes(buf[:nl]).decode("utf-8", errors="replace").strip()
            del buf[: nl + 1]
            if not line:
                continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError as exc:
                detail = self._stderr_tail()
                raise RuntimeError(
                    detail or f"invalid JSON from ROS 2 bridge: {line[:120]}"
                ) from exc
            if not isinstance(response, dict):
                raise RuntimeError("invalid response payload from ROS 2 bridge")
            if expected_id is not None and response.get("id") != expected_id:
                continue
            return response

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.stdin is None:
            raise RuntimeError("ROS 2 bridge stdin is unavailable")
        with self._lock:
            if self._proc.poll() is not None:
                raise RuntimeError(self._stderr_tail() or "ROS 2 bridge exited")
            self._next_req_id = getattr(self, "_next_req_id", 0) + 1
            req_id = self._next_req_id
            framed = dict(payload)
            framed["id"] = req_id
            try:
                self._write_json_line(framed)
                response = self._read_response(expected_id=req_id)
            except TimeoutError as exc:
                # Close wedged bridge so future callers cannot read a stale
                # response shifted off by one from this timed-out request.
                self._terminate_proc()
                raise RuntimeError(str(exc)) from exc
            except OSError as exc:
                self._terminate_proc()
                raise RuntimeError(self._stderr_tail() or str(exc)) from exc
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "ROS 2 bridge command failed"))
        return response

    def get_pose(self) -> Pose2D:
        response = self._request({"op": "get_pose"})
        pose = response.get("pose")
        if not isinstance(pose, list) or len(pose) != 3:
            raise RuntimeError("invalid chassis pose from ROS 2 bridge")
        measured = Pose2D(*map(float, pose)).normalized()
        with self._pose_guard():
            self._pose = measured
        return measured

    def sync_pose(self) -> Pose2D:
        """Refresh the commanded pose anchor from measured ROS 2 feedback."""
        pose = self.get_pose()
        with self._pose_guard():
            self._commanded_pose = pose
        return pose

    def check_exclusive(self, quiet_window_s: float | None = None) -> None:
        """Verify no other ROS 2 publisher is active on the chassis command topic."""
        window = (
            self.EXCLUSIVE_QUIET_WINDOW_S
            if quiet_window_s is None
            else max(0.0, float(quiet_window_s))
        )
        response = self._request({"op": "check_exclusive", "quiet_window_s": window})
        pose = response.get("pose")
        if isinstance(pose, list) and len(pose) == 3:
            measured = Pose2D(*map(float, pose)).normalized()
            with self._pose_guard():
                self._pose = measured

    def command_pose(self, pose: Pose2D) -> None:
        with self._pose_guard():
            current = getattr(self, "_commanded_pose", self._pose)
            command = limit_command_pose(current, pose)
        response = self._request({"op": "command", "pose": command.as_list()})
        measured = response.get("pose") if isinstance(response, dict) else None
        with self._pose_guard():
            self._commanded_pose = command
            if isinstance(measured, list) and len(measured) == 3:
                self._pose = Pose2D(*map(float, measured)).normalized()

    def last_measured_pose(self) -> Pose2D:
        """Return the latest measured pose cached from ROS 2 feedback."""
        with self._pose_guard():
            return self._pose

    def get_scan(self) -> dict[str, Any] | None:
        response = self._request({"op": "get_scan"})
        scan = response.get("scan")
        return scan if isinstance(scan, dict) else None

    def get_image(self) -> dict[str, Any] | None:
        response = self._request({"op": "get_image"})
        image = response.get("image")
        return image if isinstance(image, dict) else None

    def stop(self) -> None:
        response = self._request({
            "op": "stop",
            "repeat": self.STOP_BURST_COUNT,
            "interval_s": self.STOP_BURST_INTERVAL_S,
        })
        pose = response.get("pose")
        if isinstance(pose, list) and len(pose) == 3:
            measured = Pose2D(*map(float, pose)).normalized()
            with self._pose_guard():
                self._pose = measured
                self._commanded_pose = measured
        else:
            self.sync_pose()

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                lock = getattr(self, "_lock", None)
                acquired = True if lock is None else lock.acquire(timeout=min(self._timeout, 1.0))
                if acquired:
                    try:
                        self._next_req_id = getattr(self, "_next_req_id", 0) + 1
                        req_id = self._next_req_id
                        self._write_json_line({"op": "close", "id": req_id})
                        self._read_response(expected_id=req_id, timeout_s=min(self._timeout, 1.0))
                    finally:
                        if lock is not None:
                            lock.release()
        except Exception:
            pass
        self._terminate_proc()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
