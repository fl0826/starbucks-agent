"""服务协议、杯次状态、运行时和结果统计。"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config
    from .mock import MockPlant


class Verdict(str, Enum):
    """步骤的成功、失败和未知结果。"""

    PASS = "pass"        # 完成已确认
    FAIL = "fail"        # 执行失败或超时
    UNKNOWN = "unknown"  # 尚未确认完成


class TaskState(str, Enum):
    """订单执行状态。"""

    RECEIVING = "receiving"
    PLANNING = "planning"
    NAVIGATING = "navigating"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    DONE = "done"
    ABORTED = "aborted"


@dataclass
class RobotStatus:
    """机器人服务状态。"""

    state: str = "idle"       # idle | navigating | inferencing | error
    location: str = ""
    request_id: str = ""
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    """相机图像及可选的机器人反馈。"""

    images: dict[str, str] = field(default_factory=dict)
    joints: list[float] = field(default_factory=list)
    eef: dict[str, list[float]] = field(default_factory=dict)
    measurements: dict[str, float] = field(default_factory=dict)
    step: str = ""
    source: str = ""
    timestamp_ms: int = 0


@dataclass
class VlaRequest:
    step: str
    instruction: str = ""
    request_id: str = ""
    cancel_token: str = ""


@dataclass
class VlaResult:
    ok: bool
    request_id: str = ""
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class VlaPort(Protocol):
    def status(self, timeout_s: float | None = None) -> RobotStatus: ...

    def infer(self, req: VlaRequest) -> VlaResult: ...

    def cancel(self, request_id: str, cancel_token: str = "") -> bool: ...


class CameraPort(Protocol):
    """只读相机帧；不参与 VLA 动作输入。"""

    def frame(self, step: str = "", timeout_s: float | None = None) -> Observation: ...


@dataclass
class NavGoal:
    step: str
    station: str
    timeout_s: float = 30.0
    request_id: str = ""
    deadline_ms: int | None = None
    cancel_token: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavResult:
    ok: bool
    request_id: str = ""
    station: str = ""
    pose: list[float] = field(default_factory=list)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class NavPort(Protocol):
    def status(self, timeout_s: float | None = None) -> RobotStatus: ...

    def current_location(self, timeout_s: float | None = None) -> NavResult: ...

    def go_to(self, goal: NavGoal) -> NavResult: ...

    def cancel(self, request_id: str, cancel_token: str = "") -> bool: ...


class LlmPort(Protocol):
    def parse_recipe(self, text: str) -> dict[str, Any] | None: ...

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]: ...

    def verify_completion(self, payload: dict[str, Any]) -> dict[str, Any]: ...


@dataclass
class Ports:
    vla: VlaPort
    nav: NavPort
    camera: CameraPort
    llm: LlmPort
    plant: MockPlant | None = None

    def reset(self) -> None:
        if self.plant is not None:
            self.plant.reset()


@dataclass
class StepOutcome:
    ok: bool
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    observation: Observation | None = None
    request_id: str = ""


@dataclass
class StepRecord:
    step: str
    station: str
    verdict: str
    instruction: str = ""
    timeout_s: float = 0.0
    nav_timeout_s: float = 0.0
    completion_polls: int = 0
    completion_latency_ms: list[float] = field(default_factory=list)
    frame_latency_ms: list[float] = field(default_factory=list)
    vision_cycle_latency_ms: list[float] = field(default_factory=list)
    attempts: int = 1
    degraded: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    error: str | None = None
    state: str = ""
    diagnosis: dict[str, Any] = field(default_factory=dict)
    attempt_verdicts: list[str] = field(default_factory=list)


@dataclass
class Ctx:
    """当前一杯的执行状态和步骤记录。"""

    cup_id: str
    station: str = "counter"
    recipe: dict[str, Any] = field(default_factory=dict)
    plan: list[dict[str, Any]] = field(default_factory=list)
    observation: Observation = field(default_factory=Observation)
    records: list[StepRecord] = field(default_factory=list)
    abort: bool = False
    abort_reason: str | None = None
    started: float = 0.0
    state: TaskState = TaskState.RECEIVING
    current_step: str = ""
    transitions: list[dict[str, Any]] = field(default_factory=list)
    current_instruction: str = ""
    completion_check: str = ""
    visual_history: bool = False
    success_example: str = ""
    instruction_override: str = ""
    step_timeout_s: float = 0.0
    active_request_id: str = ""
    active_port: str = ""

    def record(self, rec: StepRecord) -> None:
        self.records.append(rec)

    def transition(self, state: TaskState, *, reason: str = "", step: str = "") -> None:
        self.state = state
        if step:
            self.current_step = step
        self.transitions.append({
            "state": state.value,
            "step": self.current_step,
            "reason": reason,
        })

class Memory:
    """保存各步骤的成功、失败和未知次数。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, dict[str, int]] = {}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def bump(self, step: str, verdict: str) -> None:
        bucket = self.data.setdefault(step, {"pass": 0, "fail": 0, "unknown": 0})
        bucket[verdict] = bucket.get(verdict, 0) + 1

    def stats(self, step: str) -> dict[str, int]:
        return self.data.get(step, {"pass": 0, "fail": 0, "unknown": 0})

    def success_rate(self, step: str) -> float:
        stats = self.stats(step)
        total = sum(stats.values())
        return round(stats.get("pass", 0) / total, 4) if total else 0.0

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8"
            )


@dataclass
class Runtime:
    cfg: Config
    ports: Ports
    memory: Memory
    stop_event: threading.Event = field(default_factory=threading.Event)

    @property
    def vla(self):
        return self.ports.vla

    @property
    def nav(self):
        return self.ports.nav

    @property
    def camera(self):
        return self.ports.camera

    @property
    def llm(self):
        return self.ports.llm

    def reset_episode(self) -> None:
        """重置 mock 被控对象；真服务状态由设备端自行管理。"""
        self.ports.reset()
