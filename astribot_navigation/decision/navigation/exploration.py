"""Safe, read-only frontier exploration preview.

The preview turns a saved occupancy grid into candidate frontier points.  It
does not command the robot.  Motion needs a validated obstacle planner and a
separate operator-confirmed control loop; the HTTP layer keeps that operation
explicitly locked until then.
"""

from __future__ import annotations

import math
from typing import Any


class ExplorationController:
    """Frontier preview and guarded exploration state."""

    def __init__(self, navigator: Any, mapping: Any, *, max_candidates: int = 24) -> None:
        self.navigator = navigator
        self.mapping = mapping
        self.max_candidates = max(1, int(max_candidates))
        self.state = "idle"
        self.last_error: str | None = None
        self.candidates: list[dict[str, float]] = []

    @staticmethod
    def _frontiers(existing: dict[str, Any], pose: Any, limit: int) -> list[dict[str, float]]:
        resolution = float(existing["resolution_m"])
        ox, oy = map(float, existing["origin"][:2])
        free = {tuple(map(int, cell)) for cell in existing.get("free_cells", [])}
        occupied = {tuple(map(int, cell)) for cell in existing.get("occupied_cells", [])}
        known = free | occupied
        if not free:
            return []
        candidates: list[dict[str, float]] = []
        for cell in free:
            unknown = 0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if (cell[0] + dx, cell[1] + dy) not in known:
                    unknown += 1
            if not unknown:
                continue
            x = ox + (cell[0] + 0.5) * resolution
            y = oy + (cell[1] + 0.5) * resolution
            distance = math.hypot(x - float(pose.x), y - float(pose.y))
            candidates.append({"x": x, "y": y, "gain": float(unknown), "distance": distance})
        candidates.sort(key=lambda item: (-item["gain"] / (item["distance"] + 0.25), item["distance"]))
        return candidates[:limit]

    def preview(self) -> dict[str, Any]:
        self.last_error = None
        visual = self.mapping.visual()
        existing = visual.get("existing")
        robot = visual.get("robot")
        if not existing or robot is None:
            self.candidates = []
            self.last_error = "需要已有地图和实时机器人位姿才能生成探索预览"
        else:
            self.candidates = self._frontiers(existing, type("Pose", (), robot)(), self.max_candidates)
        self.state = "preview" if self.candidates else "idle"
        return self.status()

    def start(self, confirmation: str = "") -> dict[str, Any]:
        self.last_error = (
            "自主探索已安全锁定：当前导航器没有经过障碍膨胀和实时激光看门狗验证，"
            "只能先执行探索预览；不会自动发送运动指令。"
        )
        self.state = "blocked"
        return self.status()

    def stop(self) -> dict[str, Any]:
        self.state = "idle"
        self.last_error = None
        self.candidates = []
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "candidates": self.candidates,
            "candidate_count": len(self.candidates),
            "last_error": self.last_error,
            "motion_enabled": False,
        }
