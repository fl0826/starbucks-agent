"""Named navigation places, multi-waypoint routes, and visual table zones."""

from __future__ import annotations

import json
import math
import threading
import uuid
from pathlib import Path
from typing import Any, Optional


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class WaypointStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._places: dict[str, dict[str, float]] = {}
        self._load()

    @staticmethod
    def _clean_name(name: str) -> str:
        if not isinstance(name, str):
            raise ValueError("place name must be a string")
        value = name.strip()
        if not value or len(value) > 80:
            raise ValueError("place name must be 1-80 characters")
        return value

    @staticmethod
    def _pose_dict(pose: Any) -> dict[str, float]:
        raw = (pose.x, pose.y, pose.yaw)
        if any(isinstance(v, bool) for v in raw):
            raise ValueError("place pose values must be numbers")
        values = tuple(float(v) for v in raw)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("place pose must be finite")
        return {"x": values[0], "y": values[1], "yaw_rad": values[2]}

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._places = {}
            return
        if not isinstance(data, dict):
            self._places = {}
            return
        loaded: dict[str, dict[str, float]] = {}
        for name, value in data.items():
            if not isinstance(name, str) or not isinstance(value, dict):
                continue
            try:
                clean = self._clean_name(name)
                loaded[clean] = self._pose_dict_from_json(value)
            except (KeyError, TypeError, ValueError):
                continue
        self._places = loaded

    @staticmethod
    def _pose_dict_from_json(value: dict[str, Any]) -> dict[str, float]:
        raw_x = value["x"]
        raw_y = value["y"]
        raw_yaw = value.get("yaw_rad", value.get("yaw", 0.0))
        if any(isinstance(v, bool) for v in (raw_x, raw_y, raw_yaw)):
            raise ValueError("invalid saved place")
        pose = {
            "x": float(raw_x),
            "y": float(raw_y),
            "yaw_rad": float(raw_yaw),
        }
        if not all(math.isfinite(v) for v in pose.values()):
            raise ValueError("invalid saved place")
        return pose

    def save(self, name: str, pose: Any) -> dict[str, float]:
        clean = self._clean_name(name)
        value = self._pose_dict(pose)
        with self._lock:
            candidate = dict(self._places)
            candidate[clean] = value
            _atomic_write_json(self.path, candidate)
            self._places = candidate
            return dict(value)

    def get(self, name: str) -> dict[str, float]:
        clean = self._clean_name(name)
        with self._lock:
            if clean not in self._places:
                raise KeyError(f"unknown place: {clean}")
            return dict(self._places[clean])

    def rename(self, old_name: str, new_name: str) -> dict[str, float]:
        src = self._clean_name(old_name)
        dst = self._clean_name(new_name)
        with self._lock:
            if src not in self._places:
                raise KeyError(f"unknown place: {src}")
            if src != dst and dst in self._places:
                raise ValueError(f"place already exists: {dst}")
            candidate = dict(self._places)
            value = candidate.pop(src)
            candidate[dst] = value
            _atomic_write_json(self.path, candidate)
            self._places = candidate
            return dict(value)

    def delete(self, name: str) -> None:
        clean = self._clean_name(name)
        with self._lock:
            candidate = dict(self._places)
            candidate.pop(clean, None)
            _atomic_write_json(self.path, candidate)
            self._places = candidate

    def clear(self) -> None:
        with self._lock:
            _atomic_write_json(self.path, {})
            self._places.clear()

    def list(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {name: dict(value) for name, value in sorted(self._places.items())}


class RouteStore:
    """Persistent store for arbitrary-order multi-waypoint polyline routes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._routes: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._routes = []
            return
        items = raw if isinstance(raw, list) else []
        loaded: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                raw_wps = item.get("waypoints")
                if not isinstance(raw_wps, list):
                    continue
                wps: list[str] = []
                for raw_wp in raw_wps:
                    if not isinstance(raw_wp, str):
                        raise ValueError("waypoint must be a string")
                    wp = WaypointStore._clean_name(raw_wp)
                    if wps and wps[-1] == wp:
                        continue
                    wps.append(wp)
                if len(wps) < 2:
                    continue
                raw_id = item.get("id")
                rid = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else f"rt-{uuid.uuid4().hex[:8]}"
                raw_name = item.get("name")
                name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else " → ".join(wps)
                loaded.append({
                    "id": rid,
                    "name": name[:120],
                    "waypoints": wps,
                    "bidirectional": bool(item.get("bidirectional", True)),
                })
            except (TypeError, ValueError):
                continue
        self._routes = loaded

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{**r, "waypoints": list(r["waypoints"])} for r in self._routes]

    def save(
        self,
        waypoints: list[str],
        *,
        name: str = "",
        bidirectional: bool = True,
        route_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(waypoints, list):
            raise ValueError("waypoints must be a list")
        cleaned: list[str] = []
        for raw in waypoints:
            wp = WaypointStore._clean_name(raw)
            if cleaned and cleaned[-1] == wp:
                continue
            cleaned.append(wp)
        if len(cleaned) < 2:
            raise ValueError("route requires at least 2 distinct consecutive waypoints")
        label = str(name or "").strip() or " → ".join(cleaned)
        if len(label) > 120:
            raise ValueError("route name must be <= 120 characters")
        rid = str(route_id or "").strip() or f"rt-{uuid.uuid4().hex[:8]}"
        entry = {
            "id": rid,
            "name": label,
            "waypoints": cleaned,
            "bidirectional": bool(bidirectional),
        }
        with self._lock:
            candidate = [{**r, "waypoints": list(r["waypoints"])} for r in self._routes]
            replaced = False
            for idx, existing in enumerate(candidate):
                if existing["id"] == rid:
                    candidate[idx] = entry
                    replaced = True
                    break
            if not replaced:
                candidate.append(entry)
            _atomic_write_json(self.path, candidate)
            self._routes = candidate
        return {**entry, "waypoints": list(cleaned)}

    def delete(self, route_id: str) -> list[dict[str, Any]]:
        rid = str(route_id or "").strip()
        with self._lock:
            candidate = [r for r in self._routes if r["id"] != rid]
            _atomic_write_json(self.path, candidate)
            self._routes = candidate
            return self.list()

    def rename_station(self, old_name: str, new_name: str) -> None:
        with self._lock:
            changed = False
            candidate: list[dict[str, Any]] = []
            for route in self._routes:
                copy = {**route, "waypoints": list(route["waypoints"])}
                updated = [new_name if wp == old_name else wp for wp in copy["waypoints"]]
                if updated != copy["waypoints"]:
                    old_default = " → ".join(copy["waypoints"])
                    copy["waypoints"] = updated
                    if copy["name"] == old_default:
                        copy["name"] = " → ".join(updated)
                    changed = True
                candidate.append(copy)
            if changed:
                _atomic_write_json(self.path, candidate)
                self._routes = candidate

    def remove_station(self, name: str) -> None:
        with self._lock:
            kept = [r for r in self._routes if name not in r["waypoints"]]
            if len(kept) != len(self._routes):
                _atomic_write_json(self.path, kept)
                self._routes = kept

    def find_waypoints(self, start_station: str, target_station: str) -> Optional[list[str]]:
        """Return ordered targets after start_station if a saved route matches."""
        if not start_station or not target_station or start_station == target_station:
            return None
        with self._lock:
            for route in self._routes:
                wps = route["waypoints"]
                if wps[0] == start_station and wps[-1] == target_station:
                    return list(wps[1:])
                if route.get("bidirectional") and wps[-1] == start_station and wps[0] == target_station:
                    return list(reversed(wps[:-1]))
        return None


class ZoneStore:
    """Persistent store for user-drawn visual obstacle/table rectangles on the 2D canvas."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._zones: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._zones = []
            return
        items = raw if isinstance(raw, list) else []
        loaded: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                raw_vals = [item[k] for k in ("x1", "y1", "x2", "y2")]
                if any(isinstance(v, bool) for v in raw_vals):
                    continue
                vals = [float(v) for v in raw_vals]
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in vals):
                continue
            x1, x2 = sorted((vals[0], vals[2]))
            y1, y2 = sorted((vals[1], vals[3]))
            loaded.append({
                "id": str(item.get("id") or f"zn-{uuid.uuid4().hex[:8]}").strip(),
                "name": str(item.get("name") or "障碍区域").strip()[:80],
                "x1": round(x1, 4),
                "y1": round(y1, 4),
                "x2": round(x2, 4),
                "y2": round(y2, 4),
            })
        self._zones = loaded

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(z) for z in self._zones]

    def save(
        self,
        name: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        zone_id: str | None = None,
    ) -> dict[str, Any]:
        label = str(name or "").strip() or "障碍区域"
        if len(label) > 80:
            raise ValueError("zone name must be <= 80 characters")
        if any(isinstance(v, bool) for v in (x1, y1, x2, y2)):
            raise ValueError("zone coordinates must be numbers")
        nums = [float(x1), float(y1), float(x2), float(y2)]
        if not all(math.isfinite(v) for v in nums):
            raise ValueError("zone coordinates must be finite")
        nx1, nx2 = sorted((nums[0], nums[2]))
        ny1, ny2 = sorted((nums[1], nums[3]))
        if (nx2 - nx1) < 0.05 or (ny2 - ny1) < 0.05:
            raise ValueError("zone must be at least 0.05m x 0.05m")
        zid = str(zone_id or "").strip() or f"zn-{uuid.uuid4().hex[:8]}"
        entry = {
            "id": zid,
            "name": label,
            "x1": round(nx1, 4),
            "y1": round(ny1, 4),
            "x2": round(nx2, 4),
            "y2": round(ny2, 4),
        }
        with self._lock:
            candidate = [dict(z) for z in self._zones]
            replaced = False
            for idx, existing in enumerate(candidate):
                if existing["id"] == zid:
                    candidate[idx] = entry
                    replaced = True
                    break
            if not replaced:
                candidate.append(entry)
            _atomic_write_json(self.path, candidate)
            self._zones = candidate
        return dict(entry)

    def delete(self, zone_id: str) -> list[dict[str, Any]]:
        zid = str(zone_id or "").strip()
        with self._lock:
            candidate = [z for z in self._zones if z["id"] != zid]
            _atomic_write_json(self.path, candidate)
            self._zones = candidate
            return self.list()
