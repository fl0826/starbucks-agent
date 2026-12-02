"""Command-level Astribot S1 chassis navigation.

The vendor chassis state/command is an absolute pose in the robot world frame:
[x_m, y_m, yaw_rad]. This module adds bounded interpolation and relative commands.
It does not use GPS; world means the Astribot SDK world frame.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol


def _finite_float(value: Any, name: str = "value") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def normalize_angle(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float

    def __post_init__(self) -> None:
        for name, value in (("x", self.x), ("y", self.y), ("yaw", self.yaw)):
            _finite_float(value, name)

    def as_list(self) -> list[float]:
        return [float(self.x), float(self.y), float(self.yaw)]

    def normalized(self) -> "Pose2D":
        return Pose2D(self.x, self.y, normalize_angle(self.yaw))


def relative_goal(start: Pose2D, forward_m: float = 0.0,
                  left_m: float = 0.0, turn_deg: float = 0.0) -> Pose2D:
    """Convert robot-frame forward/left/turn into an absolute world goal."""
    forward_m = _finite_float(forward_m, "forward_m")
    left_m = _finite_float(left_m, "left_m")
    turn_deg = _finite_float(turn_deg, "turn_deg")
    c, s = math.cos(start.yaw), math.sin(start.yaw)
    return Pose2D(
        start.x + c * forward_m - s * left_m,
        start.y + s * forward_m + c * left_m,
        normalize_angle(start.yaw + math.radians(turn_deg)),
    )


class ChassisBackend(Protocol):
    is_dry_run: bool

    def get_pose(self) -> Pose2D: ...
    def command_pose(self, pose: Pose2D) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


class DryRunBackend:
    """Pure in-memory backend used by default and by tests."""

    is_dry_run = True

    def __init__(self, initial_pose: Pose2D | None = None):
        self.pose = (initial_pose or Pose2D(0.0, 0.0, 0.0)).normalized()
        self.commands: list[Pose2D] = []
        self.stopped = False

    def get_pose(self) -> Pose2D:
        return self.pose

    def command_pose(self, pose: Pose2D) -> None:
        self.pose = pose.normalized()
        self.commands.append(self.pose)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        return None


class AstribotSdkBackend:
    """Adapter for the official Astribot Python SDK.

    The SDK must be initialized in an environment containing ROS Noetic and the
    vendor message package. Construction is explicit because it acquires robot
    control rights.
    """

    is_dry_run = False

    def __init__(self, freq_hz: float = 30.0):
        freq = _finite_float(freq_hz, "freq_hz")
        if freq <= 0:
            raise ValueError("freq_hz must be positive and finite")
        try:
            from core.astribot_api.astribot_client import Astribot
        except Exception as exc:
            raise RuntimeError(
                "Astribot SDK import failed; source the vendor env.sh on the "
                "ROS-capable control host"
            ) from exc
        self._robot = Astribot(freq=freq)
        self._name = self._robot.chassis_name

    def get_pose(self) -> Pose2D:
        values = self._robot.get_current_joints_position([self._name])[0]
        if len(values) != 3:
            raise RuntimeError(f"unexpected chassis state dimension: {len(values)}")
        return Pose2D(float(values[0]), float(values[1]), float(values[2])).normalized()

    def command_pose(self, pose: Pose2D) -> None:
        self._robot.set_joints_position(
            [self._name],
            [pose.normalized().as_list()],
            control_way="filter",
            use_wbc=False,
            add_default_torso=False,
        )

    def stop(self) -> None:
        self.command_pose(self.get_pose())

    def close(self) -> None:
        interface = getattr(self._robot, "astribot_interface", None)
        shutdown = getattr(interface, "shutdown", None)
        if callable(shutdown):
            shutdown()


class Navigator:
    """Bounded pose navigator with cancellable commands."""

    def __init__(
        self,
        backend: ChassisBackend,
        *,
        max_linear_speed_mps: float = 0.15,
        max_angular_speed_rps: float = math.radians(15.0),
        max_linear_accel_mps2: float = 0.30,
        max_angular_accel_rps2: float = math.radians(30.0),
        rate_hz: float = 30.0,
        max_step_m: float = 0.02,
        max_step_rad: float = math.radians(3.0),
        position_tolerance_m: float = 0.03,
        yaw_tolerance_rad: float = math.radians(3.0),
        max_tracking_error_m: float = 0.15,
        max_tracking_error_rad: float = math.radians(12.0),
        min_duration_s: float = 0.5,
        hold_timeout_s: float = 2.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        values = (
            max_linear_speed_mps, max_angular_speed_rps, rate_hz,
            max_linear_accel_mps2, max_angular_accel_rps2,
            max_step_m, max_step_rad, position_tolerance_m,
            yaw_tolerance_rad, max_tracking_error_m, max_tracking_error_rad,
            min_duration_s, hold_timeout_s,
        )
        if any(isinstance(v, bool) for v in values) or not all(
            math.isfinite(float(v)) and float(v) > 0 for v in values
        ):
            raise ValueError("navigation limits must be positive and finite")
        self.backend = backend
        self.max_linear_speed_mps = float(max_linear_speed_mps)
        self.max_angular_speed_rps = float(max_angular_speed_rps)
        self.max_linear_accel_mps2 = float(max_linear_accel_mps2)
        self.max_angular_accel_rps2 = float(max_angular_accel_rps2)
        self.rate_hz = float(rate_hz)
        self.max_step_m = float(max_step_m)
        self.max_step_rad = float(max_step_rad)
        self.position_tolerance_m = float(position_tolerance_m)
        self.yaw_tolerance_rad = float(yaw_tolerance_rad)
        self.max_tracking_error_m = float(max_tracking_error_m)
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        self.min_duration_s = float(min_duration_s)
        self.hold_timeout_s = float(hold_timeout_s)
        self._sleep = sleep_fn
        self._lock = threading.RLock()
        self._cmd_lock = threading.Lock()
        self._cancel = threading.Event()
        self._closed = False
        self._motion_started = False
        self._stopped_for_cancel = False
        self._active = False
        self._last_error: Optional[str] = None
        self._last_goal: Optional[Pose2D] = None
        self._last_result: Optional[str] = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def _speed_dict_locked(self) -> dict[str, float]:
        return {
            "linear_mps": round(self.max_linear_speed_mps, 4),
            "angular_deg_s": round(math.degrees(self.max_angular_speed_rps), 2),
        }

    def speed(self) -> dict[str, float]:
        with self._lock:
            return self._speed_dict_locked()

    def set_speed(
        self,
        *,
        linear_mps: Optional[float] = None,
        angular_deg_s: Optional[float] = None,
    ) -> dict[str, float]:
        with self._lock:
            if self._active:
                raise RuntimeError("cannot change speed while navigation is active")
            new_lin = self.max_linear_speed_mps
            new_ang = self.max_angular_speed_rps
            if linear_mps is not None:
                if isinstance(linear_mps, bool):
                    raise ValueError("linear_mps must be a number")
                val = float(linear_mps)
                if not math.isfinite(val) or not (0.03 <= val <= 0.30):
                    raise ValueError("linear_mps must be within [0.03, 0.30] m/s")
                new_lin = val
            if angular_deg_s is not None:
                if isinstance(angular_deg_s, bool):
                    raise ValueError("angular_deg_s must be a number")
                val = float(angular_deg_s)
                if not math.isfinite(val) or not (3.0 <= val <= 30.0):
                    raise ValueError("angular_deg_s must be within [3.0, 30.0] deg/s")
                new_ang = math.radians(val)
            self.max_linear_speed_mps = new_lin
            self.max_angular_speed_rps = new_ang
            return self._speed_dict_locked()

    def _status_dict_locked(self, pose: Pose2D) -> dict[str, Any]:
        return {
            "active": self._active,
            "pose": {"x": pose.x, "y": pose.y, "yaw_rad": pose.yaw},
            "goal": None if self._last_goal is None else {
                "x": self._last_goal.x,
                "y": self._last_goal.y,
                "yaw_rad": self._last_goal.yaw,
            },
            "speed": self._speed_dict_locked(),
            "last_result": self._last_result,
            "last_error": self._last_error,
            "dry_run": bool(self.backend.is_dry_run),
        }

    def status(self) -> dict[str, Any]:
        pose = self.backend.get_pose()
        with self._lock:
            return self._status_dict_locked(pose)

    def clear_last_error(self) -> None:
        with self._lock:
            if not self._active:
                self._last_error = None
                self._last_result = None

    def _finish(
        self,
        result: str,
        *,
        error: Optional[str] = None,
        pose: Optional[Pose2D] = None,
    ) -> dict[str, Any]:
        final_pose = pose if pose is not None else self._measured_pose_after_command()
        with self._lock:
            self._last_error = error
            self._last_result = result
            self._active = False
            return self._status_dict_locked(final_pose)

    def cancel(self) -> None:
        with self._cmd_lock:
            self._cancel.set()
            self.backend.stop()
            self._stopped_for_cancel = True
        with self._lock:
            self._last_result = "stopped"

    def cancel_if_active(self, *, closing: bool = False) -> bool:
        """Cancel and brake only if a navigation motion has actually started.

        When ``closing=True``, latches a permanent shutdown flag so no racing
        or subsequent move can clear ``_cancel`` and start during teardown.
        Avoids publishing any chassis frames while idle or during pre-motion
        exclusivity checks.
        """
        with self._cmd_lock:
            self._cancel.set()
            with self._lock:
                if closing:
                    self._closed = True
                if not self._active:
                    return False
            if self._motion_started and not self._stopped_for_cancel:
                self.backend.stop()
                self._stopped_for_cancel = True
        with self._lock:
            self._last_result = "stopped"
        return True

    def _is_cancelled(self, cancel_event: Optional[threading.Event] = None) -> bool:
        return self._cancel.is_set() or (cancel_event is not None and cancel_event.is_set())

    def _ensure_stopped_on_cancel(self) -> None:
        with self._cmd_lock:
            if self._motion_started and not self._stopped_for_cancel:
                self.backend.stop()
                self._stopped_for_cancel = True

    def _send_pose_if_active(
        self,
        pose: Pose2D,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        with self._cmd_lock:
            if self._is_cancelled(cancel_event):
                if self._motion_started and not self._stopped_for_cancel:
                    self.backend.stop()
                    self._stopped_for_cancel = True
                return False
            self._motion_started = True
            self.backend.command_pose(pose)
            return True

    def _stop_chassis(self) -> None:
        with self._cmd_lock:
            self.backend.stop()
            self._stopped_for_cancel = True

    def _sync_start_pose(self) -> Pose2D:
        with self._cmd_lock:
            sync_fn = getattr(self.backend, "sync_pose", None)
            if callable(sync_fn):
                return sync_fn()
            return self.backend.get_pose()

    def _check_exclusive(self) -> None:
        check_fn = getattr(self.backend, "check_exclusive", None)
        if callable(check_fn):
            check_fn()

    def _measured_pose_after_command(self) -> Pose2D:
        fast_pose = getattr(self.backend, "last_measured_pose", None)
        if callable(fast_pose):
            return fast_pose()
        return self.backend.get_pose()

    def _tracking_error_message(self, measured: Pose2D, expected: Pose2D) -> Optional[str]:
        pos_err = math.hypot(measured.x - expected.x, measured.y - expected.y)
        yaw_err = abs(normalize_angle(measured.yaw - expected.yaw))
        if pos_err > self.max_tracking_error_m or yaw_err > self.max_tracking_error_rad:
            return (
                f"tracking_error_exceeded:"
                f"pos={pos_err:.3f}m(limit={self.max_tracking_error_m:.2f}m),"
                f"yaw={math.degrees(yaw_err):.1f}deg(limit={math.degrees(self.max_tracking_error_rad):.1f}deg)"
            )
        return None

    def _waypoints(self, start: Pose2D, goal: Pose2D) -> list[Pose2D]:
        dx, dy = goal.x - start.x, goal.y - start.y
        distance = math.hypot(dx, dy)
        dyaw = normalize_angle(goal.yaw - start.yaw)
        # smoothstep s(u)=3u^2-2u^3 has peak derivative 1.5 at u=0.5, so scale
        # speed durations by 1.5 to keep actual peak velocity within limits.
        duration = max(
            self.min_duration_s,
            1.5 * distance / self.max_linear_speed_mps if distance else 0.0,
            1.5 * abs(dyaw) / self.max_angular_speed_rps if dyaw else 0.0,
            math.sqrt(6.0 * distance / self.max_linear_accel_mps2) if distance else 0.0,
            math.sqrt(6.0 * abs(dyaw) / self.max_angular_accel_rps2) if dyaw else 0.0,
        )
        count = max(
            1,
            int(math.ceil(duration * self.rate_hz)),
            # smoothstep's peak derivative is 1.5, so budget that factor to
            # keep the actual command-to-command delta within the hard limit.
            int(math.ceil(1.5 * distance / self.max_step_m)) if distance else 1,
            int(math.ceil(1.5 * abs(dyaw) / self.max_step_rad)) if dyaw else 1,
        )
        waypoints = []
        for i in range(1, count + 1):
            fraction = i / count
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            waypoints.append(Pose2D(
                start.x + dx * smooth,
                start.y + dy * smooth,
                normalize_angle(start.yaw + dyaw * smooth),
            ))
        return waypoints

    def _at_goal(self, pose: Pose2D, goal: Pose2D) -> bool:
        return (
            math.hypot(pose.x - goal.x, pose.y - goal.y) <= self.position_tolerance_m
            and abs(normalize_angle(pose.yaw - goal.yaw)) <= self.yaw_tolerance_rad
        )

    def _execute_move(
        self,
        goal_resolver: Callable[[Pose2D], Pose2D],
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        # Keep lock order acyclic (_cmd_lock -> _lock) with cancel() so
        # _cancel.clear() cannot wipe a cancel arriving during startup.
        with self._cmd_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("navigator is closing")
                if self._active:
                    raise RuntimeError("another navigation command is active")
                self._active = True
                self._last_error = None
                self._last_result = None
            self._cancel.clear()
            self._motion_started = False
            self._stopped_for_cancel = False

        try:
            if self._is_cancelled(cancel_event):
                self._ensure_stopped_on_cancel()
                return self._finish("stopped")

            self._check_exclusive()
            if self._is_cancelled(cancel_event):
                self._ensure_stopped_on_cancel()
                return self._finish("stopped")

            start = self._sync_start_pose()
            goal = goal_resolver(start).normalized()
            with self._lock:
                self._last_goal = goal

            waypoints = self._waypoints(start, goal)
            dt = 1.0 / self.rate_hz
            for waypoint in waypoints:
                if not self._send_pose_if_active(waypoint, cancel_event):
                    return self._finish("stopped")
                if not self.backend.is_dry_run:
                    measured = self._measured_pose_after_command()
                    tracking_err = self._tracking_error_message(measured, waypoint)
                    if tracking_err is not None:
                        self._stop_chassis()
                        return self._finish("error", error=tracking_err)
                    self._sleep(dt)

            if self.backend.is_dry_run:
                if self._is_cancelled(cancel_event):
                    self._ensure_stopped_on_cancel()
                    return self._finish("stopped")
                return self._finish("reached")

            # Hold the final target until measured feedback enters tolerance.
            # waypoints[-1] is already goal, so holding goal directly avoids
            # pulling the setpoint backwards when feedback lags.
            deadline = time.monotonic() + self.hold_timeout_s
            result = "timeout"
            final_measured: Optional[Pose2D] = None
            while time.monotonic() < deadline:
                if self._is_cancelled(cancel_event):
                    self._ensure_stopped_on_cancel()
                    return self._finish("stopped")
                measured = self.backend.get_pose()
                final_measured = measured
                if self._at_goal(measured, goal):
                    result = "reached"
                    break
                tracking_err = self._tracking_error_message(measured, goal)
                if tracking_err is not None:
                    self._stop_chassis()
                    return self._finish("error", error=tracking_err)
                if not self._send_pose_if_active(goal, cancel_event):
                    return self._finish("stopped")
                self._sleep(dt)
            if result == "timeout":
                if self._is_cancelled(cancel_event):
                    self._ensure_stopped_on_cancel()
                    return self._finish("stopped")
                self._stop_chassis()
                final_measured = None

            if self._is_cancelled(cancel_event):
                self._ensure_stopped_on_cancel()
                return self._finish("stopped")
            return self._finish(result, pose=final_measured)
        except BaseException as exc:
            with self._cmd_lock:
                if (
                    self._motion_started
                    and not self._stopped_for_cancel
                    and "chassis_topic_conflict:" not in str(exc)
                ):
                    try:
                        self.backend.stop()
                        self._stopped_for_cancel = True
                    except Exception:
                        pass
            with self._lock:
                self._last_error = str(exc)
                self._last_result = "error"
            raise
        finally:
            with self._cmd_lock:
                self._motion_started = False
                with self._lock:
                    self._active = False

    def goto(
        self,
        goal: Pose2D,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        normalized = goal.normalized()
        return self._execute_move(lambda _start: normalized, cancel_event=cancel_event)

    def relative(
        self,
        forward_m: float = 0.0,
        left_m: float = 0.0,
        turn_deg: float = 0.0,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        forward_m = _finite_float(forward_m, "forward_m")
        left_m = _finite_float(left_m, "left_m")
        turn_deg = _finite_float(turn_deg, "turn_deg")
        return self._execute_move(
            lambda start: relative_goal(start, forward_m, left_m, turn_deg),
            cancel_event=cancel_event,
        )

    def close(self) -> None:
        self.backend.close()
