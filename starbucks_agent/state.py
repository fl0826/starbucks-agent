"""服务协议、杯次状态、运行时和结果统计。"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config
    from .mock import MockPlant


MAX_AUXILIARY_FRAMES = 6


def finite_float(value: Any, *, default: float | None = None) -> float | None:
    """把非布尔数值转为有限 float；非法值返回 default。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def normalize_pose(raw: Any) -> list[float]:
    """兼容 [x, y, yaw] 列表和 {x, y, yaw_rad|yaw} 字典两种位姿格式。"""
    if isinstance(raw, dict):
        if "x" not in raw and "y" not in raw:
            return []
        raw_yaw = raw.get("yaw_rad")
        if raw_yaw is None:
            raw_yaw = raw.get("yaw")
        x = finite_float(raw.get("x", 0.0))
        y = finite_float(raw.get("y", 0.0))
        yaw = finite_float(raw_yaw, default=0.0)
        if x is None or y is None or yaw is None:
            return []
        return [x, y, yaw]
    if isinstance(raw, (list, tuple)):
        out: list[float] = []
        for item in raw:
            val = finite_float(item)
            if val is None:
                return []
            out.append(val)
        return out
    return []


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
    eef: dict[str, Any] = field(default_factory=dict)
    measurements: dict[str, Any] = field(default_factory=dict)
    step: str = ""
    source: str = ""
    timestamp_ms: int = 0


@dataclass
class VlaRequest:
    """给 VLA 的一次子任务请求。

    只带指令文本，不带图像——图像由 VLA 服务端自己去取，
    Agent 侧不参与动作层的感知。
    """

    step: str
    instruction: str = ""
    request_id: str = ""
    cancel_token: str = ""
    quantities: dict[str, float] | None = None  # 离线模拟使用，不进入远程 /infer。


@dataclass
class VlaResult:
    """VLA 的应答。

    ok 只表示「请求被受理」，不代表动作完成。动作是否完成由视觉验收判断。
    """

    ok: bool
    request_id: str = ""
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class VlaPort(Protocol):
    """VLA/遥操服务的接口约定。"""

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        """查询服务是否空闲；忙碌时不应重复下发指令。"""
        ...

    def infer(self, req: VlaRequest) -> VlaResult:
        """下发一条子任务指令。"""
        ...

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        """结束当前子任务会话（视觉确认完成后调用）。"""
        ...


class CameraPort(Protocol):
    """只读相机帧；不参与 VLA 动作输入。"""

    def frame(self, step: str = "", timeout_s: float | None = None) -> Observation:
        """取一帧当前画面；取不到时返回 source="unavailable"。"""
        ...


@dataclass
class NavGoal:
    """一次导航请求：去哪个站点、预算多久。"""

    step: str
    station: str
    timeout_s: float = 30.0
    request_id: str = ""
    deadline_ms: int | None = None
    cancel_token: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavRelativeMove:
    """一次底盘相对微调请求（机器人本体坐标系 REP-103：+forward_m 前进，+left_m 左移，+turn_deg 左转）。"""

    step: str
    forward_m: float = 0.0
    left_m: float = 0.0
    turn_deg: float = 0.0
    timeout_s: float = 10.0
    request_id: str = ""
    deadline_ms: int | None = None
    cancel_token: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavResult:
    """导航结果；station 必须是**实际到达**的站点，不能回显目标站点。"""

    ok: bool
    request_id: str = ""
    station: str = ""
    pose: list[float] = field(default_factory=list)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class NavPort(Protocol):
    """导航服务接口约定；单桌模式默认不启用。"""

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        """查询底盘是否空闲。"""
        ...

    def current_location(self, timeout_s: float | None = None) -> NavResult:
        """读取当前位置，用于判断要不要移动。"""
        ...

    def go_to(self, goal: NavGoal) -> NavResult:
        """导航到目标站点。"""
        ...

    def move_relative(self, move: NavRelativeMove) -> NavResult:
        """执行底盘本体坐标系下的有界相对微调。"""
        ...

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        """取消一次进行中的导航。"""
        ...


class LlmPort(Protocol):
    """多模态模型接口约定：解析订单、诊断异常、视觉验收。"""

    def parse_recipe(self, text: str) -> dict[str, Any] | None:
        """把订单文字解析成结构化选项；失败返回 None，由本地规则兜底。"""
        ...

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]:
        """异常诊断：只能从 allowed_actions 里选一个动作。"""
        ...

    def verify_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """视觉验收：看当前帧判断这一步动作是否已经结束。"""
        ...


class AnomalyLlmPort(Protocol):
    """通道 2 独立视觉异常检测接口：只判断是否发生失败/危险异常，不干预成功验收。"""

    def detect_anomaly(self, payload: dict[str, Any]) -> dict[str, Any]:
        """看最新画面与近期对照帧，返回 {anomaly: 'none'|case_id, reason: '...'}。"""
        ...


@dataclass
class Ports:
    """四个基础端口及可选通道 2 异常检测端口；engine 只通过它访问外部服务。"""

    vla: VlaPort
    nav: NavPort
    camera: CameraPort
    llm: LlmPort
    plant: MockPlant | None = None   # 只在 mock 模式下存在，用来模拟"咖啡台状态"
    anomaly_llm: AnomalyLlmPort | None = None  # 通道 2 独立失败识别模型（可选）

    def reset(self) -> None:
        """每杯开始时重置 mock 被控对象；真机状态由设备端自己管。"""
        if self.plant is not None:
            self.plant.reset()


@dataclass
class StepOutcome:
    """一步执行完之后的原始结果，还没经过判定。"""

    ok: bool                                     # 请求是否被受理（不等于动作完成）
    meta: dict[str, Any] = field(default_factory=dict)  # 服务返回的扩展信息，含 measure / failure_case
    error: str | None = None
    observation: Observation | None = None        # 这一步结束时的观测（用于诊断和记账）
    request_id: str = ""


@dataclass
class StepRecord:
    """一步的账本条目，最终会写进 runs/<cup>.json。"""

    step: str
    station: str
    verdict: str                    # pass / fail / unknown
    instruction: str = ""           # 当时下发给遥操员的原话
    timeout_s: float = 0.0          # 开始验收前的预留时间
    nav_timeout_s: float = 0.0
    completion_polls: int = 0       # 一共问了几轮视觉模型
    completion_latency_ms: list[float] = field(default_factory=list)  # 每轮视觉调用耗时
    frame_latency_ms: list[float] = field(default_factory=list)       # 每轮取帧耗时
    vision_cycle_latency_ms: list[float] = field(default_factory=list)  # 每轮"取帧+验收"总耗时
    attempts: int = 1
    degraded: list[str] = field(default_factory=list)   # 降级原因，如 timeout / retry#1
    elapsed_s: float = 0.0
    error: str | None = None
    state: str = ""                 # 记录时所在的 TaskState
    diagnosis: dict[str, Any] = field(default_factory=dict)
    attempt_verdicts: list[str] = field(default_factory=list)  # 每次尝试各自的判定
    vision_reason: str = ""         # 最后一轮视觉核验的说明或未通过项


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
    completion_criteria: dict[str, str] = field(default_factory=dict)
    visual_history: bool = False
    success_example: str = ""
    instruction_override: str = ""
    step_timeout_s: float = 0.0
    completion_confirmations: int = 1
    stillness_interval_s: float = 0.0
    failure_cases: list[Any] | None = None
    active_request_id: str = ""
    active_port: str = ""
    step_index: int | None = None
    on_progress: Callable[[dict], None] | None = None

    def report(self, phase: str, polls: int = 0, last_poll: str | None = None, *,
               confirm_streak: int = 0, confirm_required: int = 1,
               last_vision_ms: float | None = None, vision_reason: str = "",
               anomaly_state: str = "", anomaly_case: str = "",
               anomaly_streak: int = 0, anomaly_required: int = 0,
               anomaly_reason: str = "", anomaly_ms: float | None = None,
               anomaly_polls: int = 0) -> None:
        """给下单页发布当前杯次的轻量快照。"""
        if self.on_progress:
            snap: dict[str, Any] = {
                "cup": self.cup_id, "phase": phase, "step_index": self.step_index,
                "steps": [{"id": step.get("id"), "station": step.get("station", ""),
                           "instruction": step.get("instruction", ""),
                           "verdict": self.records[i].verdict if i < len(self.records) else None,
                           "elapsed_s": round(self.records[i].elapsed_s, 1) if i < len(self.records) else None}
                          for i, step in enumerate(self.plan)],
                "polls": polls, "last_poll": last_poll,
            }
            if confirm_required > 1 or confirm_streak > 0:
                snap["confirm_streak"] = confirm_streak
                snap["confirm_required"] = confirm_required
            if last_vision_ms is not None:
                snap["last_vision_ms"] = round(last_vision_ms)
            if vision_reason:
                snap["vision_reason"] = vision_reason
            if anomaly_state:
                snap["anomaly_state"] = anomaly_state
            if anomaly_case and anomaly_case != "none":
                snap["anomaly_case"] = anomaly_case
            if anomaly_streak > 0 or anomaly_required > 0:
                snap["anomaly_streak"] = anomaly_streak
                snap["anomaly_required"] = anomaly_required
            if anomaly_reason:
                snap["anomaly_reason"] = anomaly_reason
            if anomaly_ms is not None:
                snap["anomaly_ms"] = round(anomaly_ms)
            if anomaly_polls > 0:
                snap["anomaly_polls"] = anomaly_polls
            if self.station and self.station != "counter":
                snap["robot_station"] = self.station
            pose = normalize_pose(self.observation.eef.get("pose"))
            if len(pose) >= 3:
                snap["robot_pose"] = [round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)]
            self.on_progress(snap)

    def record(self, rec: StepRecord) -> None:
        """追加一条步骤账本，并顺手把进度推给网页。"""
        self.records.append(rec)
        self.report(self.state.value, rec.completion_polls)

    def transition(self, state: TaskState, *, reason: str = "", step: str = "") -> None:
        """切换执行状态并留痕；transitions 会原样进 summary，方便复盘卡在哪一步。"""
        self.state = state
        if step:
            self.current_step = step
        self.transitions.append({
            "state": state.value,
            "step": self.current_step,
            "reason": reason,
        })
        self.report(state.value)

class Memory:
    """保存各步骤的成功、失败和未知次数。"""

    def __init__(self, path: str | Path | None = None) -> None:
        """path 为空表示只做内存统计，不落盘。"""
        self.path = Path(path) if path else None
        self.data: dict[str, dict[str, int]] = {}
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    sanitized: dict[str, dict[str, int]] = {}
                    for step, bucket in loaded.items():
                        if not isinstance(step, str) or not isinstance(bucket, dict):
                            continue
                        clean_bucket: dict[str, int] = {"pass": 0, "fail": 0, "unknown": 0}
                        for key, count in bucket.items():
                            if isinstance(key, str) and type(count) is int and count >= 0:
                                clean_bucket[key] = count
                        sanitized[step] = clean_bucket
                    self.data = sanitized
            except (OSError, ValueError):
                self.data = {}

    def bump(self, step: str, verdict: str) -> None:
        """记一次结果，用于跨杯统计成功率。"""
        bucket = self.data.setdefault(step, {"pass": 0, "fail": 0, "unknown": 0})
        bucket[verdict] = bucket.get(verdict, 0) + 1

    def stats(self, step: str) -> dict[str, int]:
        """取某一步的历史计数。"""
        return self.data.get(step, {"pass": 0, "fail": 0, "unknown": 0})

    def success_rate(self, step: str) -> float:
        """某一步的历史通过率；没有样本时返回 0。"""
        stats = self.stats(step)
        total = sum(stats.values())
        return round(stats.get("pass", 0) / total, 4) if total else 0.0

    def save(self) -> None:
        """把统计写回磁盘；没配路径时什么都不做。"""
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8"
            )


@dataclass
class Runtime:
    """一次运行所需的全部依赖：配置、端口、跨杯统计和停止信号。"""

    cfg: Config
    ports: Ports
    memory: Memory
    stop_event: threading.Event = field(default_factory=threading.Event)

    @property
    def vla(self):
        """当前生效的 VLA/遥操端口（mock 或 remote）。"""
        return self.ports.vla

    @property
    def nav(self):
        """当前生效的导航端口。"""
        return self.ports.nav

    @property
    def camera(self):
        """当前生效的相机端口。"""
        return self.ports.camera

    @property
    def llm(self):
        """当前生效的多模态模型端口（通道 1：成功验收 / 订单解析）。"""
        return self.ports.llm

    @property
    def anomaly_llm(self):
        """当前生效的通道 2 异常检测模型端口（未启用时为 None）。"""
        return self.ports.anomaly_llm

    def reset_episode(self) -> None:
        """重置 mock 被控对象；真服务状态由设备端自行管理。"""
        self.ports.reset()
