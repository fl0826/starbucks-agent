"""Compatibility contract for the 4+1 navigation HTTP endpoints.

The public contract is station-based plus bounded relative micro-adjustment:

* ``GET /status``
* ``GET /location``
* ``POST /go_to`` (synchronous / blocking until arrived, cancelled, or timed out)
* ``POST /move_relative`` (synchronous / blocking bounded body-frame nudge)
* ``POST /cancel`` (idle-idempotent, serialized immediate stop)

The adapter keeps :class:`Navigator` and :class:`WaypointStore` as the source
of truth and serializes both the 4+1 API and legacy ``/command`` operations
under a shared lock.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from typing import Any, Callable, Optional

from .controller import Navigator, Pose2D, _finite_float, normalize_angle
from .places import RouteStore, WaypointStore, ZoneStore

CAPABILITIES = ["go_to", "move_relative", "cancel", "origin", "speed", "routes", "zones"]


def _pose_dict(pose: Pose2D) -> dict[str, float]:
    return {"x": float(pose.x), "y": float(pose.y), "yaw_rad": float(pose.yaw)}


def _pose_list(pose: Pose2D) -> list[float]:
    return [float(pose.x), float(pose.y), float(pose.yaw)]


def _pose_from_value(value: Any) -> Pose2D:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return Pose2D(
            _finite_float(value[0], "x"),
            _finite_float(value[1], "y"),
            _finite_float(value[2], "yaw"),
        )
    if isinstance(value, dict):
        if "x" not in value or "y" not in value:
            raise ValueError("pose requires x and y")
        return Pose2D(
            _finite_float(value["x"], "x"),
            _finite_float(value["y"], "y"),
            _finite_float(value.get("yaw_rad", value.get("yaw", 0.0)), "yaw_rad"),
        )
    raise ValueError("pose must be [x, y, yaw] or an object with x/y")


def _pose_from_status(nav_status: dict[str, Any]) -> Optional[Pose2D]:
    raw = nav_status.get("pose")
    if raw is None:
        return None
    try:
        return _pose_from_value(raw)
    except (TypeError, ValueError):
        return None


class NavigationApi:
    """Expose the 4+1 navigation contract while keeping legacy UI commands safe."""

    def __init__(
        self,
        navigator: Navigator,
        places: WaypointStore,
        *,
        routes: Optional[RouteStore] = None,
        zones: Optional[ZoneStore] = None,
        max_relative_forward_m: float = 0.50,
        max_relative_left_m: float = 0.50,
        max_relative_turn_deg: float = 45.0,
        station_match_distance_m: float = 0.08,
        station_match_yaw_deg: float = 10.0,
    ):
        limits = (
            max_relative_forward_m,
            max_relative_left_m,
            max_relative_turn_deg,
            station_match_distance_m,
            station_match_yaw_deg,
        )
        if any(isinstance(v, bool) for v in limits) or not all(
            math.isfinite(float(v)) and float(v) > 0 for v in limits
        ):
            raise ValueError("NavigationApi limits must be positive and finite")
        self.navigator = navigator
        self.places = places
        self.routes = routes if routes is not None else RouteStore(places.path.with_name("routes.json"))
        self.zones = zones if zones is not None else ZoneStore(places.path.with_name("zones.json"))
        self.max_relative_forward_m = float(max_relative_forward_m)
        self.max_relative_left_m = float(max_relative_left_m)
        self.max_relative_turn_deg = float(max_relative_turn_deg)
        self.station_match_distance_m = float(station_match_distance_m)
        self.station_match_yaw_rad = math.radians(float(station_match_yaw_deg))

        self._lock = threading.RLock()
        self._cancel_done = threading.Condition(self._lock)
        self._cancels_in_flight = 0
        self._motion_seq = 0
        self._origin_raw = Pose2D(0.0, 0.0, 0.0)
        self._origin_calibrated = False
        self._state = "ready"
        self._request_id = ""
        self._cancel_token = ""
        self._target_station = ""
        self._current_station = ""
        self._station_anchor_pose: Optional[Pose2D] = None
        self._last_error: Optional[str] = None
        self._cancel_requested = False
        self._timeout_requested = False
        self._active_cancel_event: Optional[threading.Event] = None

    def _is_busy_locked(self) -> bool:
        return (
            self._state in ("navigating", "stopping")
            or self._cancels_in_flight > 0
            or self.navigator.active
        )

    def _begin_cancel_locked(self) -> None:
        if self._state in ("navigating", "stopping"):
            self._cancel_requested = True
            self._state = "stopping"
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        self._cancels_in_flight += 1

    def _reset_idle_locked(self) -> None:
        self._state = "ready"
        self._cancel_token = ""
        self._active_cancel_event = None
        self._timeout_requested = False
        self._cancel_requested = False

    def shutdown_cancel(self) -> None:
        """Signal any in-flight multi-segment request to stop without sending idle hardware stops."""
        with self._lock:
            if self._state in ("navigating", "stopping"):
                self._cancel_requested = True
                self._state = "stopping"
            if self._active_cancel_event is not None:
                self._active_cancel_event.set()

    def _raw_to_local(self, raw: Pose2D) -> Pose2D:
        with self._lock:
            origin = self._origin_raw
        if origin.x == 0.0 and origin.y == 0.0 and origin.yaw == 0.0:
            return raw.normalized()
        dx = raw.x - origin.x
        dy = raw.y - origin.y
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        return Pose2D(
            c * dx + s * dy,
            -s * dx + c * dy,
            normalize_angle(raw.yaw - origin.yaw),
        )

    def _local_to_raw(self, local: Pose2D) -> Pose2D:
        with self._lock:
            origin = self._origin_raw
        if origin.x == 0.0 and origin.y == 0.0 and origin.yaw == 0.0:
            return local.normalized()
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        return Pose2D(
            origin.x + c * local.x - s * local.y,
            origin.y + s * local.x + c * local.y,
            normalize_angle(origin.yaw + local.yaw),
        )

    def origin_info(self) -> dict[str, Any]:
        with self._lock:
            calibrated = self._origin_calibrated
            raw_origin = self._origin_raw
        pose = self._safe_pose()
        return {
            "ok": True,
            "calibrated": calibrated,
            "raw_origin": _pose_list(raw_origin),
            "pose": _pose_list(pose) if pose is not None else [],
        }

    def set_origin(self) -> dict[str, Any]:
        with self._lock:
            if self._is_busy_locked():
                raise RuntimeError("cannot set origin while navigation is active")
            seq = self._motion_seq
        raw = self.navigator.backend.get_pose().normalized()
        with self._lock:
            if self._is_busy_locked() or self._motion_seq != seq:
                raise RuntimeError("cannot set origin while navigation is active")
            self._origin_raw = raw
            self._origin_calibrated = True
            self._current_station = ""
            self._station_anchor_pose = None
            self._motion_seq += 1
        return {
            "ok": True,
            "calibrated": True,
            "raw_origin": _pose_list(raw),
            "pose": [0.0, 0.0, 0.0],
        }

    def reset_origin(self) -> dict[str, Any]:
        with self._lock:
            if self._is_busy_locked():
                raise RuntimeError("cannot reset origin while navigation is active")
            self._origin_raw = Pose2D(0.0, 0.0, 0.0)
            self._origin_calibrated = False
            self._current_station = ""
            self._station_anchor_pose = None
            self._motion_seq += 1
        return self.origin_info()

    def set_speed(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        with self._lock:
            if self._is_busy_locked():
                raise RuntimeError("cannot change speed while navigation is active")
            speed = self.navigator.set_speed(
                linear_mps=payload.get("linear_mps"),
                angular_deg_s=payload.get("angular_deg_s"),
            )
        return {"ok": True, "speed": speed}

    def save_current_place(self, name: str) -> dict[str, Any]:
        clean = WaypointStore._clean_name(name)
        pose = self._raw_to_local(self.navigator.backend.get_pose())
        saved = self.places.save(clean, pose)
        with self._lock:
            if not self._is_busy_locked():
                self._current_station = clean
                self._station_anchor_pose = pose
        return {"name": clean, "pose": saved}

    def save_place_at(self, name: str, x: float, y: float, yaw_rad: float = 0.0) -> dict[str, Any]:
        clean = WaypointStore._clean_name(name)
        pose = Pose2D(
            _finite_float(x, "x"),
            _finite_float(y, "y"),
            _finite_float(yaw_rad, "yaw_rad"),
        ).normalized()
        saved = self.places.save(clean, pose)
        with self._lock:
            if self._current_station == clean:
                self._current_station = ""
                self._station_anchor_pose = None
        return {"name": clean, "pose": saved}

    def rename_place(self, old_name: str, new_name: str) -> dict[str, Any]:
        old_clean = WaypointStore._clean_name(old_name)
        new_clean = WaypointStore._clean_name(new_name)
        pose = self.places.rename(old_clean, new_clean)
        self.routes.rename_station(old_clean, new_clean)
        with self._lock:
            if self._current_station == old_clean:
                self._current_station = new_clean
        return {"old_name": old_clean, "name": new_clean, "pose": pose}

    def delete_place(self, name: str) -> dict[str, Any]:
        clean = WaypointStore._clean_name(name)
        self.places.delete(clean)
        self.routes.remove_station(clean)
        with self._lock:
            if self._current_station == clean:
                self._current_station = ""
                self._station_anchor_pose = None
        return {"places": self.places.list(), "routes": self.routes.list()}

    def scene_snapshot(self) -> dict[str, Any]:
        with self._lock:
            calibrated = self._origin_calibrated
        return {
            "ok": True,
            "places": self.places.list(),
            "routes": self.routes.list(),
            "zones": self.zones.list(),
            "origin_calibrated": calibrated,
            "speed": self.navigator.speed(),
        }

    @staticmethod
    def _request_id_from(payload: dict[str, Any]) -> str:
        raw = payload.get("request_id")
        if raw is None or str(raw).strip() == "":
            return uuid.uuid4().hex
        value = str(raw).strip()
        if len(value) > 128:
            raise ValueError("request_id must be 1-128 characters")
        return value

    def _within_station_tolerance(self, pose: Pose2D, target: Pose2D) -> bool:
        return (
            math.hypot(pose.x - target.x, pose.y - target.y) <= self.station_match_distance_m
            and abs(normalize_angle(pose.yaw - target.yaw)) <= self.station_match_yaw_rad
        )

    def _match_waypoint(self, pose: Pose2D) -> str:
        best_name = ""
        best_key: Optional[tuple[float, float, str]] = None
        for name, item in self.places.list().items():
            wp = _pose_from_value(item)
            dist = math.hypot(pose.x - wp.x, pose.y - wp.y)
            yaw_err = abs(normalize_angle(pose.yaw - wp.yaw))
            if dist <= self.station_match_distance_m and yaw_err <= self.station_match_yaw_rad:
                key = (dist, yaw_err, name)
                if best_key is None or key < best_key:
                    best_key = key
                    best_name = name
        return best_name

    def _resolve_current_station(self, pose: Pose2D) -> str:
        with self._lock:
            station = self._current_station
            anchor = self._station_anchor_pose
        if station and anchor is not None and self._within_station_tolerance(pose, anchor):
            return station
        return self._match_waypoint(pose)

    def _safe_pose(self, *, prefer_cached: bool = False) -> Optional[Pose2D]:
        try:
            if prefer_cached:
                fast_pose = getattr(self.navigator.backend, "last_measured_pose", None)
                if callable(fast_pose):
                    return self._raw_to_local(fast_pose())
            return self._raw_to_local(self.navigator.backend.get_pose())
        except Exception:
            return None

    def _resolve_target(self, payload: dict[str, Any]) -> tuple[str, str, Pose2D]:
        """Return (display_station, canonical_waypoint_name, local_pose)."""
        station_value = payload.get("station")
        metadata = payload.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")

        raw_station_name = metadata.get("station_name")
        station_name = raw_station_name.strip() if isinstance(raw_station_name, str) else ""

        # The documented form is a named station saved in waypoints.json.
        if isinstance(station_value, str) and station_value.strip():
            station = station_value.strip()
            try:
                saved = self.places.get(station)
                return station, station, _pose_from_value(saved)
            except KeyError:
                pass
            if station_name:
                try:
                    saved = self.places.get(station_name)
                    return station, station_name, _pose_from_value(saved)
                except KeyError:
                    pass
            # Fallback to direct pose in metadata for callers providing scene poses.
            pose_value = metadata.get("pose")
            if pose_value is None and {"x", "y"}.issubset(metadata):
                pose_value = metadata
            if pose_value is None:
                raise ValueError(f"unknown station: {station}")
            return station, "", _pose_from_value(pose_value)

        if station_name:
            try:
                saved = self.places.get(station_name)
                return station_name, station_name, _pose_from_value(saved)
            except KeyError:
                pass

        # Optional direct-pose extension for map-click clients.
        pose_value = metadata.get("pose")
        if pose_value is None and {"x", "y"}.issubset(metadata):
            pose_value = metadata
        if pose_value is None and isinstance(station_value, dict):
            pose_value = station_value
        if pose_value is None:
            raise ValueError("station is required")
        raw_meta_station = metadata.get("station")
        meta_station = raw_meta_station.strip() if isinstance(raw_meta_station, str) else ""
        station = meta_station or station_name or "coordinate-target"
        return station, "", _pose_from_value(pose_value)

    @staticmethod
    def _timeout_seconds(payload: dict[str, Any]) -> Optional[float]:
        limits: list[float] = []
        if payload.get("timeout_s") is not None:
            timeout_s = _finite_float(payload["timeout_s"], "timeout_s")
            if timeout_s <= 0:
                raise ValueError("timeout_s must be positive")
            limits.append(timeout_s)
        if payload.get("deadline_ms") is not None:
            deadline_ms = _finite_float(payload["deadline_ms"], "deadline_ms")
            if deadline_ms < 0:
                raise ValueError("deadline_ms must be non-negative and finite")
            if deadline_ms > 0:
                remaining = deadline_ms / 1000.0 - time.time()
                if remaining <= 0:
                    raise ValueError("deadline has expired")
                limits.append(remaining)
        return min(limits) if limits else None

    def _validate_relative_delta(self, payload: dict[str, Any]) -> tuple[float, float, float]:
        forward_m = _finite_float(payload.get("forward_m", 0.0), "forward_m")
        left_m = _finite_float(payload.get("left_m", 0.0), "left_m")
        turn_deg = _finite_float(payload.get("turn_deg", 0.0), "turn_deg")
        if abs(forward_m) > self.max_relative_forward_m:
            raise ValueError(
                f"forward_m exceeds safety limit ({self.max_relative_forward_m:.2f}m)"
            )
        if abs(left_m) > self.max_relative_left_m:
            raise ValueError(
                f"left_m exceeds safety limit ({self.max_relative_left_m:.2f}m)"
            )
        if abs(turn_deg) > self.max_relative_turn_deg:
            raise ValueError(
                f"turn_deg exceeds safety limit ({self.max_relative_turn_deg:.1f}deg)"
            )
        return forward_m, left_m, turn_deg

    def _finish_navigator_cancel(self) -> None:
        try:
            self.navigator.cancel()
        finally:
            with self._lock:
                self._cancels_in_flight = max(0, self._cancels_in_flight - 1)
                if self._cancels_in_flight == 0:
                    self._cancel_done.notify_all()

    def _wait_cancels_locked(self) -> None:
        while self._cancels_in_flight > 0:
            self._cancel_done.wait()

    def _start_watchdog(
        self,
        request_id: str,
        timeout_s: Optional[float],
        done_event: threading.Event,
        cancel_event: threading.Event,
    ) -> Optional[threading.Thread]:
        if timeout_s is None:
            return None

        def _watch() -> None:
            if done_event.wait(timeout_s):
                return
            with self._lock:
                if (
                    request_id != self._request_id
                    or self._active_cancel_event is not cancel_event
                    or self._state != "navigating"
                ):
                    return
                self._timeout_requested = True
                self._state = "stopping"
                cancel_event.set()
                self._cancels_in_flight += 1
            self._finish_navigator_cancel()

        thread = threading.Thread(
            target=_watch,
            name=f"navigation-timeout-{request_id or 'cmd'}",
            daemon=True,
        )
        thread.start()
        return thread

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = self._state
            request_id = self._request_id
            api_error = self._last_error
            cancels_in_flight = self._cancels_in_flight
            origin_calibrated = self._origin_calibrated
            target_station = self._target_station
        try:
            nav_status = self.navigator.status()
            raw_pose = _pose_from_status(nav_status) or Pose2D(0.0, 0.0, 0.0)
            pose = self._raw_to_local(raw_pose)
            location = self._resolve_current_station(pose)
            if state == "ready":
                if cancels_in_flight > 0:
                    state = "stopping"
                elif nav_status.get("active"):
                    state = "navigating"
            error = api_error or nav_status.get("last_error")
            dry_run = bool(nav_status.get("dry_run"))
            last_result = nav_status.get("last_result")
            speed = nav_status.get("speed") or self.navigator.speed()
            raw_goal = nav_status.get("goal")
            local_goal = None
            if raw_goal is not None:
                try:
                    local_goal = _pose_dict(self._raw_to_local(_pose_from_value(raw_goal)))
                except (TypeError, ValueError):
                    local_goal = raw_goal
            return {
                "state": state,
                "location": location,
                "station": location,
                "pose": _pose_list(pose),
                "pose_dict": _pose_dict(pose),
                "request_id": request_id,
                "error": error,
                "origin_calibrated": origin_calibrated,
                "speed": speed,
                "target_station": target_station if state == "navigating" else "",
                "meta": {
                    "capabilities": list(CAPABILITIES),
                    "dry_run": dry_run,
                    "last_result": last_result,
                    "origin_calibrated": origin_calibrated,
                    "speed": speed,
                },
                "active": bool(nav_status.get("active") or state in ("navigating", "stopping")),
                "goal": local_goal,
                "last_result": last_result,
                "last_error": error,
                "dry_run": dry_run,
            }
        except Exception as exc:
            error_msg = str(exc)
            dry_run = bool(getattr(self.navigator.backend, "is_dry_run", False))
            speed = self.navigator.speed()
            return {
                "state": "error",
                "location": "",
                "station": "",
                "pose": [],
                "pose_dict": None,
                "request_id": request_id,
                "error": error_msg,
                "origin_calibrated": origin_calibrated,
                "speed": speed,
                "target_station": "",
                "meta": {
                    "capabilities": list(CAPABILITIES),
                    "dry_run": dry_run,
                    "last_result": "error",
                    "origin_calibrated": origin_calibrated,
                    "speed": speed,
                },
                "active": False,
                "goal": None,
                "last_result": "error",
                "last_error": error_msg,
                "dry_run": dry_run,
            }

    def location(self) -> dict[str, Any]:
        pose = self._raw_to_local(self.navigator.backend.get_pose())
        station = self._resolve_current_station(pose)
        return {
            "ok": True,
            "station": station,
            "pose": _pose_list(pose),
            "error": None,
        }

    def _run_blocking_request(
        self,
        *,
        request_id: str,
        cancel_token: str,
        timeout_s: Optional[float],
        target_station: str,
        execute_fn: Callable[[threading.Event], dict[str, Any]],
        on_success_station: Callable[[Pose2D, str], str],
        extra_fields: Optional[dict[str, Any]] = None,
        capture_prev_station: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        extras = dict(extra_fields or {})

        prefetched_start_pose: Optional[Pose2D] = None
        if capture_prev_station:
            with self._lock:
                need_prefetch = not self._is_busy_locked() and not self._current_station
            if need_prefetch:
                prefetched_start_pose = self._safe_pose()

        is_busy = False
        with self._lock:
            if self._is_busy_locked():
                is_busy = True
            else:
                prev_station = self._current_station
                if capture_prev_station and not prev_station and prefetched_start_pose is not None:
                    prev_station = self._match_waypoint(prefetched_start_pose)
                cancel_event = threading.Event()
                done_event = threading.Event()
                self._motion_seq += 1
                self._state = "navigating"
                self._request_id = request_id
                self._cancel_token = cancel_token
                self._target_station = target_station
                self._last_error = None
                self._cancel_requested = False
                self._timeout_requested = False
                self._active_cancel_event = cancel_event

        if is_busy:
            busy_pose = self._safe_pose(prefer_cached=True)
            busy_station = self._resolve_current_station(busy_pose) if busy_pose is not None else ""
            resp: dict[str, Any] = {
                "ok": False,
                "request_id": request_id,
                "station": busy_station,
                "pose": _pose_list(busy_pose) if busy_pose is not None else [],
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
                "error": "navigation_busy",
                "meta": {"failure_case": "service_busy"},
            }
            resp.update(extras)
            return resp

        finalized = False
        try:
            watch_thread = self._start_watchdog(request_id, timeout_s, done_event, cancel_event)
            try:
                result = execute_fn(cancel_event)
            except Exception as exc:
                result = {"last_result": "error", "last_error": str(exc)}
            finally:
                done_event.set()
                if watch_thread is not None:
                    watch_thread.join()

            raw_actual = _pose_from_status(result)
            actual_pose = self._raw_to_local(raw_actual) if raw_actual is not None else self._safe_pose()
            actual_pose_list = _pose_list(actual_pose) if actual_pose is not None else []

            with self._lock:
                self._wait_cancels_locked()
                latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                timed_out = self._timeout_requested or result.get("last_result") == "timeout"
                cancelled = (
                    (self._cancel_requested or result.get("last_result") == "stopped")
                    and not timed_out
                )
                reached = result.get("last_result") == "reached" and not timed_out and not cancelled

                if reached:
                    resolved_station = (
                        on_success_station(actual_pose, prev_station)
                        if actual_pose is not None
                        else target_station
                    )
                    self._current_station = resolved_station
                    self._station_anchor_pose = actual_pose if resolved_station else None
                    self._last_error = None
                    response: dict[str, Any] = {
                        "ok": True,
                        "request_id": request_id,
                        "station": resolved_station,
                        "pose": actual_pose_list,
                        "latency_ms": latency_ms,
                        "error": None,
                    }
                elif timed_out:
                    self._current_station = ""
                    self._station_anchor_pose = None
                    self._last_error = "navigation_timeout"
                    response = {
                        "ok": False,
                        "request_id": request_id,
                        "station": "",
                        "pose": actual_pose_list,
                        "latency_ms": latency_ms,
                        "error": "navigation_timeout",
                        "meta": {"failure_case": "timeout"},
                    }
                elif cancelled:
                    self._current_station = ""
                    self._station_anchor_pose = None
                    self._last_error = "cancelled"
                    response = {
                        "ok": False,
                        "request_id": request_id,
                        "station": "",
                        "pose": actual_pose_list,
                        "latency_ms": latency_ms,
                        "error": "cancelled",
                    }
                else:
                    error_msg = str(result.get("last_error") or "navigation_failed")
                    self._current_station = ""
                    self._station_anchor_pose = None
                    self._last_error = error_msg
                    response = {
                        "ok": False,
                        "request_id": request_id,
                        "station": "",
                        "pose": actual_pose_list,
                        "latency_ms": latency_ms,
                        "error": error_msg,
                    }

                self._reset_idle_locked()
                finalized = True

            response.update(extras)
            return response
        finally:
            if not finalized:
                done_event.set()
                with self._lock:
                    self._wait_cancels_locked()
                    self._current_station = ""
                    self._station_anchor_pose = None
                    self._reset_idle_locked()

    def _parse_go_to_plan(
        self, payload: dict[str, Any]
    ) -> tuple[str, str, Optional[list[tuple[str, Pose2D]]], Optional[Pose2D]]:
        """Validate static go_to target/waypoints without touching live robot pose."""
        raw_wps = payload.get("waypoints")
        if raw_wps is not None:
            if not isinstance(raw_wps, list) or not raw_wps:
                raise ValueError("waypoints must be a non-empty list of station names")
            segments: list[tuple[str, Pose2D]] = []
            for item in raw_wps:
                name = WaypointStore._clean_name(item)
                if segments and segments[-1][0] == name:
                    continue
                try:
                    saved = self.places.get(name)
                except KeyError as exc:
                    raise ValueError(f"unknown station: {name}") from exc
                segments.append((name, _pose_from_value(saved)))
            raw_station = payload.get("station")
            station = raw_station.strip() if isinstance(raw_station, str) and raw_station.strip() else segments[-1][0]
            return station, segments[-1][0], segments, None

        station, canonical_target, target = self._resolve_target(payload)
        return station, canonical_target, None, target

    def _plan_live_segments(
        self,
        station: str,
        canonical_target: str,
        explicit_segments: Optional[list[tuple[str, Pose2D]]],
        direct_target: Optional[Pose2D],
    ) -> list[tuple[str, Pose2D]]:
        """Resolve live start-station trimming and saved polyline expansion under navigation lock."""
        cur_pose = self._safe_pose()
        cur_station = self._resolve_current_station(cur_pose) if cur_pose is not None else ""
        if explicit_segments is not None:
            segments = list(explicit_segments)
            if len(segments) >= 2 and cur_station == segments[0][0]:
                segments = segments[1:]
            return segments

        route_target = canonical_target or station
        via_names = self.routes.find_waypoints(cur_station, route_target) if cur_station else None
        if via_names and len(via_names) >= 2:
            try:
                return [(name, _pose_from_value(self.places.get(name))) for name in via_names]
            except (KeyError, ValueError):
                pass
        assert direct_target is not None
        return [(station, direct_target)]

    def go_to(self, payload: dict[str, Any]) -> dict[str, Any]:
        station, canonical_target, explicit_segments, direct_target = self._parse_go_to_plan(payload)
        timeout_s = self._timeout_seconds(payload)
        request_id = self._request_id_from(payload)
        cancel_token = str(payload.get("cancel_token") or "")
        route_names: list[str] = []
        completed_waypoints: list[str] = []

        def _execute(cancel_ev: threading.Event) -> dict[str, Any]:
            if cancel_ev.is_set():
                return {"last_result": "stopped", "last_error": None}
            segments = self._plan_live_segments(
                station, canonical_target, explicit_segments, direct_target
            )
            route_names.extend(name for name, _ in segments)
            last_res: dict[str, Any] = {"last_result": "reached", "last_error": None}
            for wp_name, local_pose in segments:
                if cancel_ev.is_set():
                    return {"last_result": "stopped", "last_error": None}
                with self._lock:
                    self._target_station = wp_name
                last_res = self.navigator.goto(self._local_to_raw(local_pose), cancel_event=cancel_ev)
                if last_res.get("last_result") != "reached" or cancel_ev.is_set():
                    return last_res
                completed_waypoints.append(wp_name)
            return last_res

        return self._run_blocking_request(
            request_id=request_id,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
            target_station=station,
            execute_fn=_execute,
            on_success_station=lambda _pose, _prev: station,
            extra_fields={"route": route_names, "completed_waypoints": completed_waypoints},
        )

    def move_relative(self, payload: dict[str, Any]) -> dict[str, Any]:
        metadata = payload.get("metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        forward_m, left_m, turn_deg = self._validate_relative_delta(payload)
        timeout_s = self._timeout_seconds(payload)
        request_id = self._request_id_from(payload)
        cancel_token = str(payload.get("cancel_token") or "")
        requested_station = str(metadata.get("station") or "").strip()
        delta = {
            "forward_m": forward_m,
            "left_m": left_m,
            "turn_deg": turn_deg,
        }

        def _execute(cancel_ev: threading.Event) -> dict[str, Any]:
            if forward_m == 0.0 and left_m == 0.0 and turn_deg == 0.0:
                pose = self.navigator.backend.get_pose()
                if not cancel_ev.is_set():
                    self.navigator.clear_last_error()
                return {
                    "pose": _pose_dict(pose),
                    "last_result": "stopped" if cancel_ev.is_set() else "reached",
                    "last_error": None,
                }
            return self.navigator.relative(
                forward_m=forward_m,
                left_m=left_m,
                turn_deg=turn_deg,
                cancel_event=cancel_ev,
            )

        def _preserve_station(actual_pose: Pose2D, prev_station: str) -> str:
            if requested_station:
                return requested_station
            if prev_station:
                return prev_station
            return self._match_waypoint(actual_pose)

        return self._run_blocking_request(
            request_id=request_id,
            cancel_token=cancel_token,
            timeout_s=timeout_s,
            target_station=requested_station,
            execute_fn=_execute,
            on_success_station=_preserve_station,
            extra_fields={"delta": delta},
            capture_prev_station=True,
        )

    def cancel(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = str(payload.get("request_id") or "").strip()
        cancel_token = str(payload.get("cancel_token") or "")
        with self._lock:
            active_id = self._request_id
            is_busy = self._state in ("navigating", "stopping") or self.navigator.active
            if not is_busy:
                # Idle E-stop stays idempotent on request_id/cancel_token, but MUST still
                # forward hardware stop to the chassis backend unconditionally.
                self._cancels_in_flight += 1
                effective_id = request_id or active_id or ""
            else:
                if active_id and request_id and request_id != active_id:
                    return {
                        "ok": False,
                        "request_id": request_id,
                        "error": "request_id_mismatch",
                    }
                if self._cancel_token and cancel_token and cancel_token != self._cancel_token:
                    return {
                        "ok": False,
                        "request_id": request_id or active_id or "",
                        "error": "cancel_token_mismatch",
                    }
                self._begin_cancel_locked()
                effective_id = active_id or request_id or ""
        self._finish_navigator_cancel()
        return {"ok": True, "request_id": effective_id}

    def run_legacy_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute legacy ``/command`` operations serialized with the 4+1 API."""
        if not isinstance(payload, dict):
            raise TypeError("JSON body must be an object")
        command = payload.get("command")
        if command == "stop":
            with self._lock:
                self._begin_cancel_locked()
            self._finish_navigator_cancel()
            return self.status()

        place_name = ""
        if command == "goto":
            target = Pose2D(
                _finite_float(payload["x"], "x"),
                _finite_float(payload["y"], "y"),
                _finite_float(payload.get("yaw_rad", 0.0), "yaw_rad"),
            )

            def exec_fn(cancel_ev: threading.Event) -> dict[str, Any]:
                return self.navigator.goto(self._local_to_raw(target), cancel_event=cancel_ev)
        elif command == "relative":
            fwd = _finite_float(payload.get("forward_m", 0.0), "forward_m")
            left = _finite_float(payload.get("left_m", 0.0), "left_m")
            turn = _finite_float(payload.get("turn_deg", 0.0), "turn_deg")

            def exec_fn(cancel_ev: threading.Event) -> dict[str, Any]:
                return self.navigator.relative(fwd, left, turn, cancel_event=cancel_ev)
        elif command in ("goto_place", "goto_name"):
            place_name = WaypointStore._clean_name(payload["name"])
            place = self.places.get(place_name)
            target = Pose2D(place["x"], place["y"], place["yaw_rad"])

            def exec_fn(cancel_ev: threading.Event) -> dict[str, Any]:
                return self.navigator.goto(self._local_to_raw(target), cancel_event=cancel_ev)
        else:
            raise ValueError("command must be goto, relative, goto_place, or stop")

        with self._lock:
            if self._is_busy_locked():
                raise RuntimeError("another navigation command is active")
            cancel_event = threading.Event()
            self._motion_seq += 1
            self._state = "navigating"
            self._request_id = ""
            self._cancel_token = ""
            self._target_station = place_name
            self._last_error = None
            self._cancel_requested = False
            self._timeout_requested = False
            self._active_cancel_event = cancel_event

        finalized = False
        try:
            result = exec_fn(cancel_event)
            raw_actual = _pose_from_status(result)
            actual_pose = self._raw_to_local(raw_actual) if raw_actual is not None else self._safe_pose()
            with self._lock:
                self._wait_cancels_locked()
                if place_name and result.get("last_result") == "reached" and actual_pose is not None:
                    self._current_station = place_name
                    self._station_anchor_pose = actual_pose
                else:
                    self._current_station = ""
                    self._station_anchor_pose = None
                self._last_error = result.get("last_error")
                self._reset_idle_locked()
                finalized = True
            localized = dict(result)
            if actual_pose is not None:
                localized["pose"] = _pose_dict(actual_pose)
            raw_goal = localized.get("goal")
            if raw_goal is not None:
                try:
                    localized["goal"] = _pose_dict(self._raw_to_local(_pose_from_value(raw_goal)))
                except (TypeError, ValueError):
                    pass
            return localized
        except BaseException as exc:
            with self._lock:
                self._wait_cancels_locked()
                self._last_error = str(exc)
                self._current_station = ""
                self._station_anchor_pose = None
                self._reset_idle_locked()
                finalized = True
            raise
        finally:
            if not finalized:
                with self._lock:
                    self._wait_cancels_locked()
                    self._reset_idle_locked()

    def wait_for_idle(self, timeout_s: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            with self._lock:
                if (
                    self._state == "ready"
                    and self._cancels_in_flight == 0
                    and not self.navigator.active
                ):
                    return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
