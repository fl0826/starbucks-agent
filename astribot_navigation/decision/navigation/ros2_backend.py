"""ROS 2 bridge backend for the Orin Astribot chassis.

The web service runs on the x86 development host while this backend keeps a
small ROS 2 node on the robot's Orin host over an SSH stdio channel.
"""

from __future__ import annotations

import base64
import json
import math
import select
import subprocess
import threading
from typing import Any

from .controller import Pose2D, normalize_angle


_REMOTE_BRIDGE = r'''
import json
import base64
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from astribot_msgs.msg import RobotJointController, RobotJointState
from sensor_msgs.msg import CompressedImage, LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2


class Bridge(Node):
    def __init__(self):
        super().__init__("infra_navigation_bridge")
        qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.pub = self.create_publisher(
            RobotJointController,
            "/astribot_chassis/joint_space_command",
            qos,
        )
        self.pose = None
        self.scan = None
        self.points = None
        self.image = None
        self.lock = threading.Lock()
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
            with self.lock:
                self.pose = [float(msg.position[0]), float(msg.position[1]), float(msg.position[2])]

    def get_pose(self):
        with self.lock:
            return None if self.pose is None else list(self.pose)

    def _scan(self, msg):
        with self.lock:
            self.scan = {
                "ranges": [float(v) for v in msg.ranges],
                "angle_min": float(msg.angle_min),
                "angle_increment": float(msg.angle_increment),
                "range_min": float(msg.range_min),
                "range_max": float(msg.range_max),
            }

    def get_scan(self):
        with self.lock:
            if self.points is not None:
                return {"points": list(self.points)}
            return None if self.scan is None else dict(self.scan)

    def _image(self, msg):
        with self.lock:
            self.image = {
                "data": base64.b64encode(bytes(msg.data)).decode("ascii"),
                "format": str(msg.format),
                "stamp": {
                    "sec": int(msg.header.stamp.sec),
                    "nanosec": int(msg.header.stamp.nanosec),
                },
            }

    def get_image(self):
        with self.lock:
            return None if self.image is None else dict(self.image)

    def _point_cloud(self, msg):
        with self.lock:
            # Livox publishes a dense 3-D cloud.  Navigation only needs a
            # bounded horizontal obstacle slice; voxelising here prevents the
            # SSH bridge and mapper from accumulating millions of duplicate
            # floor/ceiling returns.
            points = []
            cells = set()
            for p in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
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
            self.points = points

    def position(self, pose):
        msg = RobotJointController()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.mode = 1
        msg.command = [float(x) for x in pose] + [0.0, 0.0, 0.0] + [0.0, 0.0, 0.0]
        self.pub.publish(msg)

    def stop(self, repeat=12, interval_s=0.02):
        count = max(1, int(repeat))
        step = max(0.0, float(interval_s))
        for idx in range(count):
            msg = RobotJointController()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.mode = 2
            msg.name = ["astribot_chassis_x", "astribot_chassis_y", "astribot_chassis_z_rot"]
            msg.command = [0.0, 0.0, 0.0]
            self.pub.publish(msg)
            if idx + 1 < count and step > 0.0:
                time.sleep(step)


def reply(obj):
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
    try:
        req = json.loads(raw)
        op = req.get("op")
        if op == "get_pose":
            pose = node.get_pose()
            if pose is None:
                reply({"ok": False, "error": "chassis state unavailable"})
            else:
                reply({"ok": True, "pose": pose})
        elif op == "command":
            pose = req.get("pose")
            if not isinstance(pose, list) or len(pose) != 3:
                reply({"ok": False, "error": "pose must contain x, y, yaw"})
            else:
                node.position(pose)
                reply({"ok": True, "pose": node.get_pose()})
        elif op == "get_scan":
            reply({"ok": True, "scan": node.get_scan()})
        elif op == "get_image":
            reply({"ok": True, "image": node.get_image()})
        elif op == "stop":
            node.stop(
                repeat=req.get("repeat", 12),
                interval_s=req.get("interval_s", 0.02),
            )
            reply({"ok": True, "pose": node.get_pose()})
        elif op == "close":
            reply({"ok": True})
            break
        else:
            reply({"ok": False, "error": "unknown operation"})
    except Exception as exc:
        reply({"ok": False, "error": str(exc)})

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
            text=True,
            bufsize=1,
        )
        self._lock = threading.Lock()
        try:
            initial = self._read_response()
            if not initial.get("ok"):
                raise RuntimeError(initial.get("error", "ROS 2 bridge failed to start"))
            self._pose = Pose2D(*map(float, initial["pose"])).normalized()
            self._commanded_pose = self._pose
        except Exception:
            self.close()
            raise

    def _read_response(self) -> dict[str, Any]:
        if self._proc.stdout is None:
            raise RuntimeError("ROS 2 bridge stdout is unavailable")
        ready, _, _ = select.select([self._proc.stdout], [], [], self._timeout)
        if not ready:
            detail = ""
            if self._proc.poll() is not None and self._proc.stderr is not None:
                detail = self._proc.stderr.read().strip()
            raise RuntimeError(detail or "timed out waiting for ROS 2 bridge")
        line = self._proc.stdout.readline()
        if not line:
            detail = ""
            if self._proc.stderr is not None:
                detail = self._proc.stderr.read().strip()
            raise RuntimeError(detail or "ROS 2 bridge exited")
        return json.loads(line)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.stdin is None:
            raise RuntimeError("ROS 2 bridge stdin is unavailable")
        with self._lock:
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
            response = self._read_response()
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "ROS 2 bridge command failed"))
        return response

    def get_pose(self) -> Pose2D:
        response = self._request({"op": "get_pose"})
        pose = response.get("pose")
        if not isinstance(pose, list) or len(pose) != 3:
            raise RuntimeError("invalid chassis pose from ROS 2 bridge")
        self._pose = Pose2D(*map(float, pose)).normalized()
        return self._pose

    def sync_pose(self) -> Pose2D:
        """Refresh the commanded pose anchor from measured ROS 2 feedback."""
        pose = self.get_pose()
        self._commanded_pose = pose
        return pose

    def command_pose(self, pose: Pose2D) -> None:
        current = getattr(self, "_commanded_pose", self._pose)
        command = limit_command_pose(current, pose)
        self._request({"op": "command", "pose": command.as_list()})
        self._commanded_pose = command
        self._pose = command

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
                with self._lock:
                    proc.stdin.write('{"op":"close"}\n')
                    proc.stdin.flush()
                    self._read_response()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
