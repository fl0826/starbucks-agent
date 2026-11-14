"""端口契约层。

harness 只依赖这里定义的接口，永远不知道对端是 mock 还是真服务。

三条硬约定：
1. 每个请求都带 step 标签 —— 真服务需要它做遥测，mock 需要它做故障注入。
2. 返回值统一在 meta["measure"] 里放"可判定的测量值"，oracle 只读这个字段。
   => oracle 与实现完全无关，换真服务时 oracle 一行都不用改。
3. 服务可以显式声明"我判不了"（meta["uncertain"] = True），
   => 这条路径必须被实现，否则你的 UNKNOWN 分支永远不会被测试到。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class Verdict(str, Enum):
    """一个步骤的判定结果。三态是整个 harness 的核心。"""

    PASS = "pass"        # 有硬信号确认成功 → 直接下一步，不调用 GPT
    FAIL = "fail"        # 有硬信号确认失败 → 走降级链
    UNKNOWN = "unknown"  # 判不了 → 升级给 GPT 诊断


class TaskState(str, Enum):
    """Harness 的业务状态；VLA 的推理/观测属于 EXECUTING 内部细节。"""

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
    """服务状态，预留给真机状态查询和后续统一状态服务。"""

    state: str = "idle"       # idle | navigating | inferencing | error
    location: str = ""
    request_id: str = ""
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------- 观测
@dataclass
class Observation:
    """一帧观测。真机上由相机 + 关节反馈填充。"""

    images: dict[str, str] = field(default_factory=dict)
    joints: list[float] = field(default_factory=list)
    eef: dict[str, list[float]] = field(default_factory=dict)
    measurements: dict[str, float] = field(default_factory=dict)
    step: str = ""
    source: str = ""


# ------------------------------------------------------------------ VLA 端口
@dataclass
class VlaRequest:
    step: str                    # 步骤名，如 "pick_cup"
    task_token: str              # 小脑的任务标识（单模型靠它区分技能）
    instruction: str = ""
    # 可选上下文，不是 VLA 的主视觉输入。真实服务通常在本机读取相机、
    # 关节和末端位姿；Agent 默认不发送上一轮 observation。
    observation: Observation | None = None
    horizon: int = 16
    request_id: str = ""
    deadline_ms: int | None = None
    cancel_token: str = ""
    capture_observation: bool = True


@dataclass
class VlaResult:
    ok: bool
    request_id: str = ""
    chunk: list[list[float]] = field(default_factory=list)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class VlaPort(Protocol):
    def status(self, timeout_s: float | None = None) -> RobotStatus: ...

    def observe(self, step: str = "", timeout_s: float | None = None) -> Observation: ...

    def infer(self, req: VlaRequest) -> VlaResult: ...

    def cancel(self, request_id: str, cancel_token: str = "") -> bool: ...


# ------------------------------------------------------------------ 导航端口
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


# ------------------------------------------------------------------- LLM 端口
class LlmPort(Protocol):
    def parse_recipe(self, text: str) -> dict[str, Any] | None: ...

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]: ...

