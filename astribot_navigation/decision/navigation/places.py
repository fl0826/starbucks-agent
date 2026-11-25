"""Named navigation places persisted beside quick maps."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any


class WaypointStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._places: dict[str, dict[str, float]] = {}
        self._load()

    @staticmethod
    def _clean_name(name: str) -> str:
        value = str(name).strip()
        if not value or len(value) > 80:
            raise ValueError("place name must be 1-80 characters")
        return value

    @staticmethod
    def _pose_dict(pose: Any) -> dict[str, float]:
        values = (float(pose.x), float(pose.y), float(pose.yaw))
        if not all(math.isfinite(v) for v in values):
            raise ValueError("place pose must be finite")
        return {"x": values[0], "y": values[1], "yaw_rad": values[2]}

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._places = {
                    str(name): self._pose_dict_from_json(value)
                    for name, value in data.items()
                    if isinstance(value, dict)
                }
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            self._places = {}

    @staticmethod
    def _pose_dict_from_json(value: dict[str, Any]) -> dict[str, float]:
        pose = {
            "x": float(value["x"]),
            "y": float(value["y"]),
            "yaw_rad": float(value.get("yaw_rad", value.get("yaw", 0.0))),
        }
        if not all(math.isfinite(v) for v in pose.values()):
            raise ValueError("invalid saved place")
        return pose

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._places, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def save(self, name: str, pose: Any) -> dict[str, float]:
        clean = self._clean_name(name)
        value = self._pose_dict(pose)
        with self._lock:
            self._places[clean] = value
            self._write()
            return dict(value)

    def get(self, name: str) -> dict[str, float]:
        clean = self._clean_name(name)
        with self._lock:
            if clean not in self._places:
                raise KeyError(f"unknown place: {clean}")
            return dict(self._places[clean])

    def delete(self, name: str) -> None:
        clean = self._clean_name(name)
        with self._lock:
            self._places.pop(clean, None)
            self._write()

    def list(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {name: dict(value) for name, value in sorted(self._places.items())}
