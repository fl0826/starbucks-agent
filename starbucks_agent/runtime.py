"""运行时：上下文、记忆、复核队列、账本。

这里的每一样都是"纯代码"—— 不含任何智能。智能只在 LLM 那三个调用点上。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .adapters import Ports
from .config import Config
from .contracts import Observation, TaskState


# --------------------------------------------------------------------- 单步结果
@dataclass
class StepOutcome:
    ok: bool
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    observation: Observation | None = None
    chunk: list[list[float]] = field(default_factory=list)
    request_id: str = ""
    source: str = "vla"


# --------------------------------------------------------------------- 上下文
@dataclass
class StepRecord:
    step: str
    station: str
    verdict: str
    attempts: int = 1
    degraded: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    error: str | None = None
    state: str = ""
    diagnosis: dict[str, Any] = field(default_factory=dict)


@dataclass
class Ctx:
    """一杯咖啡的上下文。跨杯的东西一律放 Memory，不要放这里。"""

    cup_id: str
    station: str = "counter"
    recipe: dict[str, Any] = field(default_factory=dict)
    observation: Observation = field(default_factory=Observation)
    records: list[StepRecord] = field(default_factory=list)
    abort: bool = False
    abort_reason: str | None = None
    started: float = 0.0
    state: TaskState = TaskState.RECEIVING
    current_step: str = ""
    transitions: list[dict[str, Any]] = field(default_factory=list)
    last_error: str | None = None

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

    @property
    def done(self) -> list[str]:
        return [r.step for r in self.records if r.verdict == "pass"]


# --------------------------------------------------------------------- 记忆
class Memory:
    """跨杯经验。只做统计，不做语义 —— 语义留给 LLM 的 diagnose。

    注意：这里按 task 隔离。换一个任务（比如做茶），这份经验就不该被复用。
    """

    def __init__(self, path: str | Path | None = None, task: str = "coffee") -> None:
        self.task = task
        self.path = Path(path) if path else None
        self.data: dict[str, dict[str, int]] = {}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def bump(self, step: str, verdict: str) -> None:
        bucket = self.data.setdefault(step, {"pass": 0, "fail": 0, "unknown": 0})
        bucket[verdict] = bucket.get(verdict, 0) + 1

    def stats(self, step: str) -> dict[str, int]:
        return self.data.get(step, {"pass": 0, "fail": 0, "unknown": 0})

    def verification_interval(self, step: str) -> int:
        """根据历史质量给出审计间隔；失败越多，间隔越短。"""
        stats = self.stats(step)
        failures = stats.get("fail", 0) + stats.get("unknown", 0)
        total = sum(stats.values())
        if total < 3 or failures:
            return 1
        if stats.get("pass", 0) >= 6:
            return 4
        if stats.get("pass", 0) >= 3:
            return 2
        return 1

    def should_audit(self, step: str, attempt_number: int) -> bool:
        interval = self.verification_interval(step)
        if interval <= 1:
            return True
        total = sum(self.stats(step).values())
        # attempt_number 只用于保留接口兼容；审计频率按跨杯历史样本决定。
        return (total + 1) % interval == 0

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8"
            )


# --------------------------------------------------------------------- 复核队列
class ReviewQueue:
    """UNKNOWN 的步骤进这里，不阻塞主流程。一杯结束后统一消化。

    单线程、确定性 —— 这样才可测试。上线程是后面的事。
    """

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def put(self, item: dict[str, Any]) -> None:
        self.items.append(item)

    def drain(self, llm: Any) -> list[dict[str, Any]]:
        out = []
        while self.items:
            item = self.items.pop(0)
            try:
                result = llm.review(item)
            except Exception as exc:  # noqa: BLE001 - 复核失败不能拖垮主流程
                result = {"verdict": "error", "note": f"{type(exc).__name__}"}
            out.append({"item": item, "result": result})
        return out


# --------------------------------------------------------------------- 运行时
@dataclass
class Runtime:
    cfg: Config
    ports: Ports
    memory: Memory
    reviews: ReviewQueue = field(default_factory=ReviewQueue)

    @property
    def vla(self):
        return self.ports.vla

    @property
    def nav(self):
        return self.ports.nav

    @property
    def llm(self):
        return self.ports.llm

    def reset_episode(self) -> None:
        """重置 mock 被控对象；真服务状态由设备端自行管理。"""
        reset = getattr(self.ports, "reset", None)
        if reset is not None:
            reset()

