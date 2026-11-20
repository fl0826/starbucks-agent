"""离线机器人状态、模拟端口和故障注入。"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from .plan import parse_local_recipe
from .state import NavGoal, NavResult, Observation, RobotStatus, VlaRequest, VlaResult


@dataclass
class MockPlant:
    """记录 mock 咖啡台的当前状态。"""

    station: str = "counter"
    cup_ready: bool = False
    syrup_pumps: int = 0
    coffee_g: float = 0.0
    coffee_poured: bool = False
    water_ml: float = 0.0
    milk_ml: float = 0.0
    ice_cubes: int = 0
    lid_ok: bool = False
    delivered: bool = False
    packaged: bool = False

    def reset(self) -> None:
        """开始新一杯时恢复模拟状态默认值。"""
        self.__dict__.update(asdict(MockPlant()))


def _measure(plant: MockPlant) -> dict[str, Any]:
    """把模拟状态转成 measure 字典；station 是位置不是配料，所以剔除。"""
    return {key: value for key, value in asdict(plant).items() if key != "station"}


def _observation(plant: MockPlant, *, step: str = "") -> dict[str, Any]:
    """Mock 的观测形状与真实 VLA 服务保持一致。"""
    return {
        "images": {"front": "mock://front"},
        "joints": [],
        "eef": {"station": plant.station},
        "measurements": _measure(plant),
        "step": step,
        "source": "mock",
    }


def _apply_effect(plant: MockPlant, step: str, params: dict[str, Any]) -> None:
    """把一步动作的效果写进模拟状态，让前后两次 measure 相互自洽。

    例如 add_milk 会同时增加奶量和糖浆泵数，因为拿铁那一步是"加糖浆+倒奶"合并的。
    """
    if step == "prepare_cup":
        plant.cup_ready = True
    elif step == "add_syrup":
        plant.syrup_pumps += int(params.get("pumps", 2))
    elif step == "brew":
        plant.coffee_g += float(params.get("grams", 18.0))
    elif step == "add_water":
        plant.water_ml += float(params.get("ml", 240.0))
    elif step == "pour_coffee":
        plant.coffee_poured = True
    elif step == "add_milk":
        plant.milk_ml += float(params.get("ml", 30.0))
        plant.syrup_pumps += int(params.get("pumps", 0))
    elif step == "add_ice":
        plant.ice_cubes += int(params.get("cubes", 4))
    elif step == "seal_lid":
        plant.lid_ok = True
    elif step == "deliver":
        plant.delivered = True
    elif step == "package":
        plant.packaged = True


def _vla_params(req: VlaRequest) -> dict[str, Any]:
    """从 instruction 提取 mock 所需的配料数量。"""
    match = re.search(r"(\d+(?:\.\d+)?)\s*ml", req.instruction)
    if match and req.step in {"add_water", "add_milk"}:
        syrup = re.search(r"(\d+)\s*泵", req.instruction)
        return {"ml": float(match.group(1)), "pumps": int(syrup.group(1)) if syrup else 0}
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:泵|泵数)", req.instruction)
    if match and req.step == "add_syrup":
        return {"pumps": int(float(match.group(1)))}
    match = re.search(r"(\d+(?:\.\d+)?)\s*g", req.instruction)
    if match and req.step == "brew":
        return {"grams": float(match.group(1))}
    match = re.search(r"(\d+)\s*块", req.instruction)
    if match and req.step == "add_ice":
        return {"cubes": int(match.group(1))}
    return {}


class FaultPlan:
    """按“步骤:端口:结果[:次数]”注入 mock 故障。"""

    VALID = {"ok", "fail", "unknown", "timeout"}

    def __init__(self, specs: list[str] | None = None) -> None:
        """解析注入规格并排进队列；格式不对当场报错，不拖到运行中。"""
        self._q: dict[tuple[str, str], list[str]] = {}
        for spec in specs or []:
            parts = spec.split(":")
            if len(parts) < 3:
                raise ValueError(f"bad fault spec: {spec!r} (want step:port:outcome[:times])")
            step, port, outcome = parts[0], parts[1], parts[2]
            if outcome not in self.VALID:
                raise ValueError(f"bad outcome {outcome!r}, want one of {sorted(self.VALID)}")
            times = int(parts[3]) if len(parts) > 3 else 1
            self._q.setdefault((port, step), []).extend([outcome] * times)

    def take(self, port: str, step: str) -> str:
        """取出这一步该注入的结果；没有排到就返回 ok。"""
        q = self._q.get((port, step))
        return q.pop(0) if q else "ok"

    def remaining(self) -> int:
        """还剩多少次注入没用掉，用于命令行提示。"""
        return sum(len(v) for v in self._q.values())


class VlaMock:
    """离线 VLA 替身：不执行真动作，只按故障计划返回受理结果。"""

    def __init__(self, plant: MockPlant, faults: FaultPlan, latency_ms: float = 50.0) -> None:
        """记录收到的请求和已取消的 request_id，便于测试断言。"""
        self.plant = plant
        self.faults = faults
        self.latency_ms = latency_ms
        self.requests: list[VlaRequest] = []
        self._cancelled: set[str] = set()

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        """替身永远空闲。"""
        return RobotStatus(state="idle", meta={"source": "mock"})

    def infer(self, req: VlaRequest) -> VlaResult:
        """按故障计划返回结果；正常时把动作效果写进模拟状态。

        实现细节：先查是否已被取消，再按 ok/fail/timeout 分支返回，
        这样测试可以精确模拟"请求已发出但会话被取消"的时序。
        """
        self.requests.append(req)
        t0 = time.perf_counter()
        rid = req.request_id or f"vla-{req.step}-{int(t0 * 1e6)}"
        mode = self.faults.take("vla", req.step)
        # timeout 故障使用三倍 mock 延迟。
        time.sleep((self.latency_ms * (3.0 if mode == "timeout" else 1.0)) / 1000.0)
        el = (time.perf_counter() - t0) * 1000.0

        if rid in self._cancelled:
            self._cancelled.discard(rid)
            return VlaResult(ok=False, request_id=rid, latency_ms=el, error="cancelled")
        if mode == "timeout":
            return VlaResult(ok=False, request_id=rid, latency_ms=el, error="timeout")
        if mode == "fail":
            return VlaResult(
                ok=False, request_id=rid, latency_ms=el, error="vla_failed",
                meta={"measure": _measure(self.plant),
                      "observation": _observation(self.plant, step=req.step),
                      "vla_status": "failure", "task_status": "failed"},
            )

        _apply_effect(self.plant, req.step, _vla_params(req))
        meta: dict[str, Any] = {
            "measure": _measure(self.plant),
            "observation": _observation(self.plant, step=req.step),
            "vla_status": "success", "task_status": "completed",
        }
        if mode == "unknown":
            meta["uncertain"] = True
            meta["vla_status"] = "unknown"
            meta["task_status"] = "unknown"

        return VlaResult(
            ok=True,
            request_id=rid,
            latency_ms=el,
            meta=meta,
        )

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        """记录已取消的请求；下次同 id 的 infer 会返回 cancelled。"""
        self._cancelled.add(request_id)
        return True


class CameraMock:
    """离线相机替身：返回固定帧，形状与真实相机一致。"""

    def __init__(self, plant: MockPlant) -> None:
        """只需要共享的模拟状态，用来生成对应 measure。"""
        self.plant = plant

    def frame(self, step: str = "", timeout_s: float | None = None) -> Observation:
        """返回一帧模拟观测；真实相机不可用时也返回同样的空壳结构。"""
        return Observation(**_observation(self.plant, step=step))


class NavMock:
    """离线导航替身；单桌模式默认用不到。"""

    def __init__(self, plant: MockPlant, faults: FaultPlan, latency_ms: float = 50.0) -> None:
        """和 VlaMock 一样支持按步骤注入故障。"""
        self.plant = plant
        self.faults = faults
        self.latency_ms = latency_ms
        self._cancelled: set[str] = set()

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        """替身永远空闲，并报告当前站点。"""
        return RobotStatus(state="idle", location=self.plant.station,
                           meta={"source": "mock"})

    def current_location(self, timeout_s: float | None = None) -> NavResult:
        """直接返回模拟站点，不需要真的移动。"""
        return NavResult(ok=True, station=self.plant.station, pose=[0.0, 0.0, 0.0],
                         meta={"measure": {"station": self.plant.station}, "source": "mock"})

    def go_to(self, goal: NavGoal) -> NavResult:
        """按故障计划返回；成功时把模拟站点改到目标。"""
        request_id = goal.request_id or f"nav-{uuid.uuid4().hex}"
        t0 = time.perf_counter()
        mode = self.faults.take("nav", goal.step)
        time.sleep((self.latency_ms * (3.0 if mode == "timeout" else 1.0)) / 1000.0)
        el = (time.perf_counter() - t0) * 1000.0

        if request_id in self._cancelled:
            self._cancelled.discard(request_id)
            return NavResult(ok=False, request_id=request_id, station=self.plant.station,
                             latency_ms=el, error="cancelled")

        if mode == "timeout":
            return NavResult(ok=False, request_id=request_id,
                             station=self.plant.station, latency_ms=el, error="timeout")
        if mode == "fail":
            return NavResult(ok=False, request_id=request_id,
                             station=self.plant.station, latency_ms=el, error="nav_failed")

        self.plant.station = goal.station
        return NavResult(
            ok=True, request_id=request_id, station=goal.station, pose=[0.0, 0.0, 0.0],
            latency_ms=el, meta={"measure": {"station": goal.station}},
        )

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        """标记该次导航已取消。"""
        self._cancelled.add(request_id)
        return True


class LlmMock:
    """模拟订单解析、视觉验收和异常诊断。"""

    def __init__(self, latency_ms: float = 50.0, recipes: dict[str, dict[str, Any]] | None = None,
                 drinks: dict[str, dict[str, Any]] | None = None) -> None:
        """drinks 是饮品 YAML 目录；diagnoses 保留每次诊断入参，供测试断言。"""
        self.latency_ms = latency_ms
        self.recipes = recipes
        self.drinks = drinks or {}
        self.diagnoses: list[dict[str, Any]] = []

    def _sleep(self) -> None:
        """统一模拟一次网络往返的延迟。"""
        time.sleep(self.latency_ms / 1000.0)

    def parse_recipe(self, text: str) -> dict[str, Any] | None:
        """用本地规则解析订单，不调用任何模型。"""
        self._sleep()
        return parse_local_recipe(text, self.recipes, self.drinks)

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]:
        """默认返回 retry；测试可以按 case 断言调用参数。"""
        self._sleep()
        self.diagnoses.append(dict(payload))
        return {"action": "retry", "case_id": payload.get("case_id", "default_failure"),
                "reason": "mock diagnosis"}

    def verify_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """替身永远判"已完成"，让离线流程能一路走到底。"""
        self._sleep()
        return {"completed": True, "reason": "mock completion verifier"}
