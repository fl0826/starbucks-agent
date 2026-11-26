"""Quick occupancy-map capture from Astribot pose and ROS LaserScan data.

This is a lightweight mapper for manual drive-and-scan sessions. It uses the
robot world pose as the registration source and exports ROS map_server files.
It is not a loop-closure SLAM implementation.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol


@dataclass(frozen=True)
class Scan2D:
    ranges: tuple[float, ...]
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float


@dataclass(frozen=True)
class PointCloud2D:
    points: tuple[tuple[float, float], ...]


class ScanProvider(Protocol):
    def start(self) -> None: ...
    def latest(self) -> Optional[Scan2D | PointCloud2D]: ...
    def close(self) -> None: ...


class NullScanProvider:
    def start(self) -> None:
        return None

    def latest(self) -> Optional[Scan2D]:
        return None

    def close(self) -> None:
        return None


class RosLaserScanProvider:
    """Latest-message provider for sensor_msgs/LaserScan."""

    def __init__(self, topic: str = "/astribot_lidar/left_scan"):
        self.topic = topic
        self._lock = threading.Lock()
        self._latest: Optional[Scan2D] = None
        self._subscriber = None

    def start(self) -> None:
        try:
            import rospy
            from sensor_msgs.msg import LaserScan
        except Exception as exc:
            raise RuntimeError(
                "ROS LaserScan is unavailable; run the mapper on the ROS-capable "
                "Astribot control host"
            ) from exc
        if not rospy.core.is_initialized():
            rospy.init_node("astribot_quick_mapper", anonymous=True, disable_signals=True)

        def callback(msg: Any) -> None:
            scan = Scan2D(
                tuple(float(v) for v in msg.ranges),
                float(msg.angle_min),
                float(msg.angle_increment),
                float(msg.range_min),
                float(msg.range_max),
            )
            with self._lock:
                self._latest = scan

        self._subscriber = rospy.Subscriber(self.topic, LaserScan, callback, queue_size=1)

    def latest(self) -> Optional[Scan2D]:
        with self._lock:
            return self._latest

    def close(self) -> None:
        subscriber = self._subscriber
        self._subscriber = None
        if subscriber is not None:
            subscriber.unregister()


class Ros2ScanProvider:
    """Fetch the latest scan through a backend that exposes get_scan()."""

    def __init__(self, backend: Any):
        self.backend = backend

    def start(self) -> None:
        return None

    def latest(self) -> Optional[Scan2D | PointCloud2D]:
        value = self.backend.get_scan()
        if value is None:
            return None
        if isinstance(value, Scan2D):
            return value
        if isinstance(value, PointCloud2D):
            return value
        if "points" in value:
            return PointCloud2D(tuple((float(p[0]), float(p[1])) for p in value["points"]))
        return Scan2D(
            tuple(float(v) for v in value["ranges"]),
            float(value["angle_min"]),
            float(value["angle_increment"]),
            float(value["range_min"]),
            float(value["range_max"]),
        )

    def close(self) -> None:
        return None


class MapBuilder:
    """Accumulate 2D scans registered in the Astribot world frame."""

    def __init__(
        self,
        *,
        resolution_m: float = 0.05,
        max_range_m: float = 12.0,
        max_points_per_scan: int = 2000,
        local_radius_m: float = 4.0,
        near_field_radius_m: float = 0.35,
        laser_offset_x_m: float = 0.0,
        laser_offset_y_m: float = 0.0,
        laser_yaw_rad: float = 0.0,
    ):
        if resolution_m <= 0 or not math.isfinite(resolution_m):
            raise ValueError("resolution_m must be positive and finite")
        if max_range_m <= 0 or not math.isfinite(max_range_m):
            raise ValueError("max_range_m must be positive and finite")
        if max_points_per_scan <= 0:
            raise ValueError("max_points_per_scan must be positive")
        if local_radius_m <= 0 or not math.isfinite(local_radius_m):
            raise ValueError("local_radius_m must be positive and finite")
        if near_field_radius_m < 0 or not math.isfinite(near_field_radius_m):
            raise ValueError("near_field_radius_m must be finite and non-negative")
        self.resolution_m = float(resolution_m)
        self.max_range_m = float(max_range_m)
        self.max_points_per_scan = int(max_points_per_scan)
        self.local_radius_m = float(local_radius_m)
        self.near_field_radius_m = float(near_field_radius_m)
        self.offset = (
            float(laser_offset_x_m),
            float(laser_offset_y_m),
            float(laser_yaw_rad),
        )
        self._existing: Optional[dict[str, Any]] = None
        self.clear()

    def clear(self) -> None:
        self._rays: list[tuple[tuple[float, float], tuple[float, float], bool]] = []
        self._poses: list[tuple[float, float]] = []
        self._manual_points: list[tuple[float, float, bool]] = []
        self._scan_count = 0
        self._anchor: Optional[tuple[float, float]] = None
        self._endpoint_cells: set[tuple[int, int]] = set()

    def load_existing(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        occupied_cells, free_cells = data.get("occupied_cells"), data.get("free_cells")
        if not isinstance(occupied_cells, list) or not isinstance(free_cells, list):
            pgm = Path(data.get("pgm", path.with_suffix(".pgm")))
            if not pgm.is_absolute():
                candidate = path.parent / pgm
                pgm = candidate if candidate.is_file() else Path.cwd() / pgm
            if not pgm.is_file():
                return False
            raw = pgm.read_bytes()
            header_end = raw.find(b"\n255\n")
            if header_end < 0:
                return False
            pixel_start = header_end + 5
            header = raw[:pixel_start].split()
            if len(header) < 4 or header[0] != b"P5":
                return False
            width, height = int(header[1]), int(header[2])
            pixels = raw[pixel_start:]
            occupied_cells = []
            free_cells = []
            for row in range(height):
                for col in range(width):
                    value = pixels[row * width + col]
                    if value < 80:
                        occupied_cells.append([col, height - row - 1])
                    elif value > 220:
                        free_cells.append([col, height - row - 1])
        self._existing = {
            "source": str(path),
            "resolution_m": float(data["resolution_m"]),
            "origin": list(data["origin"]),
            "width": int(data["width"]),
            "height": int(data["height"]),
            "occupied_cells": {tuple(map(int, p)) for p in occupied_cells},
            "free_cells": {tuple(map(int, p)) for p in free_cells},
        }
        return True

    def existing_snapshot(self) -> Optional[dict[str, Any]]:
        if self._existing is None:
            return None
        e = self._existing
        return {
            "source": e["source"], "resolution_m": e["resolution_m"], "origin": e["origin"],
            "width": e["width"], "height": e["height"],
            "occupied_cells": [[x, y] for x, y in sorted(e["occupied_cells"])],
            "free_cells": [[x, y] for x, y in sorted(e["free_cells"])],
        }

    def edit_existing(self, x: float, y: float, occupied: bool) -> None:
        if self._existing is None:
            raise RuntimeError("no existing map loaded")
        e = self._existing
        ox, oy = float(e["origin"][0]), float(e["origin"][1])
        res = float(e["resolution_m"])
        cell = (int(math.floor((float(x) - ox) / res)), int(math.floor((float(y) - oy) / res)))
        if not (0 <= cell[0] < e["width"] and 0 <= cell[1] < e["height"]):
            raise ValueError("map edit is outside the existing map")
        if occupied:
            e["occupied_cells"].add(cell)
            e["free_cells"].discard(cell)
        else:
            e["occupied_cells"].discard(cell)
            e["free_cells"].add(cell)

    def save_existing(self, output_dir: str | Path, name: str = "edited_map") -> dict[str, Any]:
        if self._existing is None:
            raise RuntimeError("no existing map loaded")
        e = self._existing
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        width, height = e["width"], e["height"]
        pgm_path, yaml_path, json_path, svg_path = (output / f"{name}{ext}" for ext in (".pgm", ".yaml", ".json", ".svg"))
        with pgm_path.open("wb") as stream:
            stream.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
            for row in range(height - 1, -1, -1):
                for col in range(width):
                    cell = (col, row)
                    value = 0 if cell in e["occupied_cells"] else 254 if cell in e["free_cells"] else 205
                    stream.write(bytes((value,)))
        yaml_path.write_text(f"image: {pgm_path.name}\nresolution: {e['resolution_m']}\norigin: {e['origin']}\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n", encoding="utf-8")
        rects = [f'<rect x="{x}" y="{height-y-1}" width="1" height="1" fill="#161b22"/>' for x,y in sorted(e["occupied_cells"])]
        rects += [f'<rect x="{x}" y="{height-y-1}" width="1" height="1" fill="#e6e6e6"/>' for x,y in sorted(e["free_cells"])]
        svg_path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#9aa1aa"/>' + ''.join(rects) + '</svg>\n', encoding="utf-8")
        meta = {"format": "edited_occupancy_map", "resolution_m": e["resolution_m"], "origin": e["origin"], "width": width, "height": height, "occupied_cells": [[x,y] for x,y in sorted(e["occupied_cells"])], "free_cells": [[x,y] for x,y in sorted(e["free_cells"])], "pgm": str(pgm_path), "yaml": str(yaml_path), "svg": str(svg_path)}
        json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    @property
    def scan_count(self) -> int:
        return self._scan_count

    @property
    def ray_count(self) -> int:
        return len(self._rays)

    @property
    def manual_count(self) -> int:
        return len(self._manual_points)

    @staticmethod
    def _world_point(pose: Any, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return pose.x + c * x - s * y, pose.y + s * x + c * y

    def _in_local_window(self, pose: Any, point: tuple[float, float]) -> bool:
        if self._anchor is None:
            self._anchor = (float(pose.x), float(pose.y))
        return math.hypot(point[0] - self._anchor[0], point[1] - self._anchor[1]) <= self.local_radius_m

    def _near_robot(self, pose: Any, point: tuple[float, float]) -> bool:
        return math.hypot(point[0] - float(pose.x), point[1] - float(pose.y)) < self.near_field_radius_m

    def _grid_key(self, point: tuple[float, float]) -> tuple[int, int]:
        return (int(math.floor(point[0] / self.resolution_m)), int(math.floor(point[1] / self.resolution_m)))

    def scan_points(self, pose: Any, scan: Scan2D | PointCloud2D) -> list[tuple[float, float]]:
        if isinstance(scan, PointCloud2D):
            points = [self._world_point(pose, x, y) for x, y in scan.points]
        else:
            points = []
            for index, value in enumerate(scan.ranges):
                distance = float(value)
                if not math.isfinite(distance) or distance < max(scan.range_min, 0.02):
                    continue
                clipped = min(distance, scan.range_max, self.max_range_m)
                angle = self.offset[2] + scan.angle_min + index * scan.angle_increment
                points.append(self._world_point(pose, clipped * math.cos(angle), clipped * math.sin(angle)))
        # A browser map should show a bounded, spatially thinned cloud rather
        # than every Livox return.  One point per map cell removes duplicate
        # returns while keeping wall shape visible.
        result: list[tuple[float, float]] = []
        cells: set[tuple[int, int]] = set()
        for point in points:
            if self._near_robot(pose, point) or not self._in_local_window(pose, point):
                continue
            cell = self._grid_key(point)
            if cell in cells:
                continue
            cells.add(cell)
            result.append(point)
            if len(result) >= self.max_points_per_scan:
                break
        return result

    def add_scan(self, pose: Any, scan: Scan2D | PointCloud2D) -> bool:
        if isinstance(scan, PointCloud2D):
            if not scan.points:
                return False
            stride = max(1, len(scan.points) // self.max_points_per_scan)
            points = scan.points[::stride][: self.max_points_per_scan]
            sensor = self._world_point(pose, self.offset[0], self.offset[1])
            added = False
            for x, y in points:
                endpoint = self._world_point(pose, x, y)
                if self._near_robot(pose, endpoint) or not self._in_local_window(pose, endpoint):
                    continue
                cell = self._grid_key(endpoint)
                if cell in self._endpoint_cells:
                    continue
                self._endpoint_cells.add(cell)
                self._rays.append((sensor, endpoint, True))
                added = True
            self._poses.append((float(pose.x), float(pose.y)))
            self._scan_count += 1
            return added
        if not scan.ranges or scan.angle_increment == 0:
            return False
        sensor = self._world_point(pose, self.offset[0], self.offset[1])
        self._poses.append((float(pose.x), float(pose.y)))
        added = False
        for index, value in enumerate(scan.ranges):
            distance = float(value)
            if not math.isfinite(distance) or distance < max(scan.range_min, 0.02):
                continue
            clipped = min(distance, scan.range_max, self.max_range_m)
            angle = self.offset[2] + scan.angle_min + index * scan.angle_increment
            end_local = (clipped * math.cos(angle), clipped * math.sin(angle))
            endpoint = self._world_point(pose, *end_local)
            if self._near_robot(pose, endpoint) or not self._in_local_window(pose, endpoint):
                continue
            cell = self._grid_key(endpoint)
            if cell in self._endpoint_cells:
                continue
            self._endpoint_cells.add(cell)
            hit = distance <= min(scan.range_max, self.max_range_m)
            self._rays.append((sensor, endpoint, hit))
            added = True
        self._scan_count += 1
        return added

    def add_manual_point(self, x: float, y: float, occupied: bool = True) -> None:
        if not all(math.isfinite(float(v)) for v in (x, y)):
            raise ValueError("manual map point must be finite")
        self._manual_points.append((float(x), float(y), bool(occupied)))

    def snapshot(self, max_points: int = 6000) -> dict[str, Any]:
        occupied_cells = {self._grid_key(end) for _start, end, hit in self._rays if hit}
        occupied_cells = self._simplify_occupied(occupied_cells)
        occupied = [((cell[0] + 0.5) * self.resolution_m,
                     (cell[1] + 0.5) * self.resolution_m) for cell in occupied_cells]
        if len(occupied) > max_points:
            stride = max(1, len(occupied) // max_points)
            occupied = occupied[::stride][-max_points:]
        poses = self._poses[::max(1, len(self._poses) // 1000)]
        all_points = occupied + [(x, y) for x, y, _ in self._manual_points] + poses
        if not all_points:
            bounds = [-2.0, -2.0, 2.0, 2.0]
        else:
            xs = [p[0] for p in all_points]
            ys = [p[1] for p in all_points]
            margin = max(self.resolution_m * 4.0, 0.5)
            bounds = [min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin]
        return {
            "occupied": [[x, y] for x, y in occupied],
            "manual": [[x, y, occupied] for x, y, occupied in self._manual_points],
            "poses": [[x, y] for x, y in poses],
            "bounds": bounds,
            "resolution_m": self.resolution_m,
            "scan_count": self.scan_count,
            "existing": self.existing_snapshot(),
        }

    @staticmethod
    def _cell(x: float, y: float, min_x: float, min_y: float, resolution: float) -> tuple[int, int]:
        return int(math.floor((x - min_x) / resolution)), int(math.floor((y - min_y) / resolution))

    @staticmethod
    def _bresenham(x0: int, y0: int, x1: int, y1: int):
        dx, sx = abs(x1 - x0), 1 if x0 < x1 else -1
        dy, sy = -abs(y1 - y0), 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            yield x, y
            if x == x1 and y == y1:
                break
            twice = 2 * err
            if twice >= dy:
                err += dy
                x += sx
            if twice <= dx:
                err += dx
                y += sy

    @staticmethod
    def _simplify_occupied(cells: set[tuple[int, int]]) -> set[tuple[int, int]]:
        """Drop isolated single-cell returns from a large point-cloud map."""
        if len(cells) <= 32:
            return set(cells)
        kept = {
            cell for cell in cells
            if any((cell[0] + dx, cell[1] + dy) in cells
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   if dx or dy)
        }
        return kept or set(cells)

    def save(self, output_dir: str | Path, name: str = "quick_map") -> dict[str, Any]:
        if not self._rays and not self._manual_points:
            raise RuntimeError("no valid lidar scans captured")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        points = [p for start, end, hit in self._rays for p in (start, end)]
        points.extend(self._poses)
        points.extend((x, y) for x, y, _ in self._manual_points)
        min_x = min(x for x, _ in points) - self.resolution_m
        min_y = min(y for _, y in points) - self.resolution_m
        max_x = max(x for x, _ in points) + self.resolution_m
        max_y = max(y for _, y in points) + self.resolution_m
        width = max(1, int(math.ceil((max_x - min_x) / self.resolution_m)))
        height = max(1, int(math.ceil((max_y - min_y) / self.resolution_m)))

        free: set[tuple[int, int]] = set()
        occupied: set[tuple[int, int]] = set()
        for start, end, hit in self._rays:
            x0, y0 = self._cell(*start, min_x, min_y, self.resolution_m)
            x1, y1 = self._cell(*end, min_x, min_y, self.resolution_m)
            cells = list(self._bresenham(x0, y0, x1, y1))
            if hit and cells:
                free.update(cells[:-1])
                occupied.add(cells[-1])
            else:
                free.update(cells)
        occupied = self._simplify_occupied(occupied)
        for x, y, is_occupied in self._manual_points:
            cell = self._cell(x, y, min_x, min_y, self.resolution_m)
            if is_occupied:
                occupied.add(cell)
            else:
                occupied.discard(cell)
                free.add(cell)

        pgm_path = output / f"{name}.pgm"
        yaml_path = output / f"{name}.yaml"
        json_path = output / f"{name}.json"
        svg_path = output / f"{name}.svg"
        with pgm_path.open("wb") as stream:
            stream.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
            for row in range(height - 1, -1, -1):
                for col in range(width):
                    cell = (col, row)
                    value = 0 if cell in occupied else 254 if cell in free else 205
                    stream.write(bytes((value,)))
        yaml_path.write_text(
            f"image: {pgm_path.name}\n"
            f"resolution: {self.resolution_m}\n"
            f"origin: [{min_x}, {min_y}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
            encoding="utf-8",
        )
        rects = []
        for col, row in sorted(free):
            rects.append(f'<rect x="{col}" y="{height - row - 1}" width="1" height="1" fill="#e6e6e6"/>')
        for col, row in sorted(occupied):
            rects.append(f'<rect x="{col}" y="{height - row - 1}" width="1" height="1" fill="#161b22"/>')
        svg_path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'preserveAspectRatio="xMidYMid meet"><rect width="100%" height="100%" fill="#9aa1aa"/>'
            + "".join(rects) + "</svg>\n",
            encoding="utf-8",
        )
        metadata = {
            "format": "quick_occupancy_map",
            "resolution_m": self.resolution_m,
            "origin": [min_x, min_y, 0.0],
            "width": width,
            "height": height,
            "scan_count": self._scan_count,
            "ray_count": self.ray_count,
            "occupied_count": len(occupied),
            "free_count": len(free),
            "occupied_cells": [[x, y] for x, y in sorted(occupied)],
            "free_cells": [[x, y] for x, y in sorted(free)],
            "pgm": str(pgm_path),
            "yaml": str(yaml_path),
            "svg": str(svg_path),
        }
        json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata


class MappingSession:
    """Background scan sampler with start/stop/save lifecycle."""

    def __init__(
        self,
        pose_provider: Any,
        scan_provider: ScanProvider,
        *,
        output_dir: str | Path = "data/quick_maps",
        sample_period_s: float = 0.1,
        near_field_radius_m: float = 0.35,
        builder: Optional[MapBuilder] = None,
    ):
        if sample_period_s <= 0 or not math.isfinite(sample_period_s):
            raise ValueError("sample_period_s must be positive and finite")
        if near_field_radius_m < 0 or not math.isfinite(near_field_radius_m):
            raise ValueError("near_field_radius_m must be finite and non-negative")
        self.pose_provider = pose_provider
        self.scan_provider = scan_provider
        self.output_dir = Path(output_dir)
        self.sample_period_s = float(sample_period_s)
        self.near_field_radius_m = float(near_field_radius_m)
        self.builder = builder or MapBuilder()
        self.builder.load_existing(self.output_dir / "edited_map.json")
        if self.builder.existing_snapshot() is None:
            self.builder.load_existing(self.output_dir / "quick_map.json")
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state = "idle"
        self._last_error: Optional[str] = None
        self._last_output: Optional[dict[str, Any]] = None
        self._latest_pose: Any = None
        self._latest_scan: Optional[Scan2D | PointCloud2D] = None
        self._quick_thread: Optional[threading.Thread] = None

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._state == "running":
                return self.status()
            self.builder.clear()
            self._last_error = None
            self._last_output = None
            self._latest_pose = None
            self._latest_scan = None
            self.scan_provider.start()
            self._stop.clear()
            self._state = "running"
            self._thread = threading.Thread(target=self._loop, name="quick-map-sampler", daemon=True)
            self._thread.start()
            return self.status()

    def quick_scan(self, duration_s: float = 8.0) -> dict[str, Any]:
        """Capture a short stationary local scan and save it automatically."""
        duration_s = float(duration_s)
        if not math.isfinite(duration_s) or not 2.0 <= duration_s <= 30.0:
            raise ValueError("quick scan duration must be between 2 and 30 seconds")
        with self._lock:
            if self._state == "running":
                raise RuntimeError("mapping is already running")
        result = self.start()

        def finish() -> None:
            time.sleep(duration_s)
            self.stop(save=True)

        self._quick_thread = threading.Thread(
            target=finish, name="quick-map-timer", daemon=True
        )
        self._quick_thread.start()
        result = dict(result)
        result["quick_scan_duration_s"] = duration_s
        return result

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                scan = self.scan_provider.latest()
                if scan is not None:
                    pose = self.pose_provider.get_pose()
                    self._latest_pose = pose
                    self._latest_scan = scan
                    self.builder.add_scan(pose, scan)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            self._stop.wait(self.sample_period_s)

    def stop(self, save: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._state != "running":
                return self.status()
            self._stop.set()
            thread = self._thread
            self._thread = None
            self._state = "stopped"
        if thread is not None:
            thread.join(timeout=max(1.0, self.sample_period_s * 4))
        self.scan_provider.close()
        if save and self.builder.scan_count:
            try:
                self._last_output = self.builder.save(self.output_dir)
                # Make the newly captured local map the map shown for editing
                # on the next poll.  The previous map remains on disk as
                # edited_map.json or in the user's chosen backup.
                self.builder.load_existing(self.output_dir / "quick_map.json")
            except Exception as exc:
                self._last_error = str(exc)
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "scan_count": self.builder.scan_count,
                "ray_count": self.builder.ray_count,
                "last_error": self._last_error,
                "output": self._last_output,
                "dry_run": isinstance(self.scan_provider, NullScanProvider),
                "manual_count": self.builder.manual_count,
                "near_field_radius_m": self.near_field_radius_m,
            }

    def visual(self) -> dict[str, Any]:
        result = self.builder.snapshot()
        result["existing"] = self.builder.existing_snapshot()
        if self._latest_pose is not None and self._latest_scan is not None:
            raw_radar = self.builder.scan_points(self._latest_pose, self._latest_scan)
            if self.near_field_radius_m:
                radius_sq = self.near_field_radius_m * self.near_field_radius_m
                raw_radar = [
                    point for point in raw_radar
                    if (point[0] - float(self._latest_pose.x)) ** 2
                    + (point[1] - float(self._latest_pose.y)) ** 2 >= radius_sq
                ]
            result["radar"] = [list(p) for p in raw_radar]
            result["radar_near_field_radius_m"] = self.near_field_radius_m
            result["robot"] = {
                "x": float(self._latest_pose.x),
                "y": float(self._latest_pose.y),
                "yaw": float(self._latest_pose.yaw),
            }
        else:
            result["radar"] = []
            result["robot"] = None
        result.update(self.status())
        return result

    def edit(self, x: float, y: float, occupied: bool) -> dict[str, Any]:
        if self.builder.existing_snapshot() is not None:
            self.builder.edit_existing(x, y, occupied)
        else:
            self.builder.add_manual_point(x, y, occupied)
        return self.visual()

    def save(self) -> dict[str, Any]:
        self._last_output = self.builder.save(self.output_dir) if self.builder.scan_count else self.builder.save_existing(self.output_dir)
        return self.status()

    def save_existing(self) -> dict[str, Any]:
        self._last_output = self.builder.save_existing(self.output_dir)
        return self.status()

    def close(self) -> None:
        self.stop(save=False)
        self.scan_provider.close()
