"""适配器层：mock 与 remote 两套实现，形状完全一致。

关键点：mock 不是"永远返回成功"，而是可以被注入故障。
一个只会返回成功的 mock，只能证明代码不崩，证明不了降级链是对的。
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any

from .config import Config
from .contracts import (
    NavGoal,
    NavResult,
    Observation,
    RobotStatus,
    VlaRequest,
    VlaResult,
)
from .recipes import mock_recipe


# ===================================================================== 被控对象
@dataclass
class MockPlant:
    """一个极简的"虚拟咖啡台"，让 mock 返回的测量值前后自洽。

    真机上线后这个类直接删掉，它不属于契约层。
    """

    station: str = "counter"
    cup_in_hand: bool = False
    cup_at_brewer: bool = False
    label_ok: bool = False
    syrup_pumps: int = 0
    coffee_g: float = 0.0
    water_ml: float = 0.0
    milk_ml: float = 0.0
    ice_cubes: int = 0
    lid_ok: bool = False
    delivered: bool = False
    packaged: bool = False

    def reset(self) -> None:
        """开始新一杯时清空上一杯的状态。"""
        self.station = "counter"
        self.cup_in_hand = False
        self.cup_at_brewer = False
        self.label_ok = False
        self.syrup_pumps = 0
        self.coffee_g = 0.0
        self.water_ml = 0.0
        self.milk_ml = 0.0
        self.ice_cubes = 0
        self.lid_ok = False
        self.delivered = False
        self.packaged = False


def _measure(plant: MockPlant) -> dict[str, Any]:
    return {
        "cup_in_hand": plant.cup_in_hand,
        "cup_at_brewer": plant.cup_at_brewer,
        "label_ok": plant.label_ok,
        "syrup_pumps": plant.syrup_pumps,
        "coffee_g": plant.coffee_g,
        "water_ml": plant.water_ml,
        "milk_ml": plant.milk_ml,
        "ice_cubes": plant.ice_cubes,
        "lid_ok": plant.lid_ok,
        "delivered": plant.delivered,
        "packaged": plant.packaged,
    }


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
    if step == "pick_cup":
        plant.cup_in_hand = True
    elif step == "label_cup":
        plant.label_ok = True
    elif step == "add_syrup":
        plant.syrup_pumps += int(params.get("pumps", 2))
    elif step == "brew":
        plant.coffee_g += float(params.get("grams", 18.0))
        plant.cup_at_brewer = True
    elif step == "add_water":
        plant.water_ml += float(params.get("ml", 240.0))
    elif step == "add_milk":
        plant.milk_ml += float(params.get("ml", 30.0))
    elif step == "add_ice":
        plant.ice_cubes += int(params.get("cubes", 4))
    elif step == "seal_lid":
        plant.lid_ok = True
    elif step == "deliver":
        plant.delivered = True
    elif step == "package":
        plant.packaged = True


def _vla_params(req: VlaRequest) -> dict[str, Any]:
    """从技能指令提取 mock 需要的数量参数。

    真 VLA 会从 instruction 生成动作；mock 只需把同一数量反映到虚拟
    设备测量值，避免动态配方又退回固定的 30 ml。
    """
    match = re.search(r"(\d+(?:\.\d+)?)\s*ml", req.instruction)
    if match and req.step in {"add_water", "add_milk"}:
        return {"ml": float(match.group(1))}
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


# ===================================================================== 故障注入
class FaultPlan:
    """按 (端口, 步骤) 排队注入故障。

    规格写法："步骤:端口:结果[:次数]"
        pick_cup:vla:fail:2      取杯的 VLA 连调 2 次都失败
        seal_lid:vla:unknown     压盖动作判不了
        brew:vla:timeout         咖啡机操作超时
    """

    VALID = {"ok", "fail", "unknown", "timeout"}

    def __init__(self, specs: list[str] | None = None) -> None:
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
        q = self._q.get((port, step))
        return q.pop(0) if q else "ok"

    def remaining(self) -> int:
        return sum(len(v) for v in self._q.values())


# ===================================================================== mock 端口
class VlaMock:
    def __init__(self, plant: MockPlant, faults: FaultPlan, latency_ms: float = 50.0) -> None:
        self.plant = plant
        self.faults = faults
        self.latency_ms = latency_ms
        self.requests: list[VlaRequest] = []
        self._cancelled: set[str] = set()

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        return RobotStatus(state="idle", meta={"source": "mock"})

    def observe(self, step: str = "", timeout_s: float | None = None) -> Observation:
        raw = _observation(self.plant, step=step)
        return Observation(images=raw["images"], joints=raw["joints"], eef=raw["eef"],
                           measurements=raw["measurements"], step=step, source="mock")

    def infer(self, req: VlaRequest) -> VlaResult:
        self.requests.append(req)
        t0 = time.perf_counter()
        rid = req.request_id or f"vla-{req.step}-{int(t0 * 1e6)}"
        mode = self.faults.take("vla", req.step)
        # 超时比正常慢，逼近真实超时的感觉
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
            chunk=[[0.0] * 7 for _ in range(req.horizon)],
            latency_ms=el,
            meta=meta,
        )

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        self._cancelled.add(request_id)
        return True


class NavMock:
    def __init__(self, plant: MockPlant, faults: FaultPlan, latency_ms: float = 50.0) -> None:
        self.plant = plant
        self.faults = faults
        self.latency_ms = latency_ms
        self._cancelled: set[str] = set()

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        return RobotStatus(state="idle", location=self.plant.station,
                           meta={"source": "mock"})

    def current_location(self, timeout_s: float | None = None) -> NavResult:
        return NavResult(ok=True, station=self.plant.station, pose=[0.0, 0.0, 0.0],
                         meta={"measure": {"station": self.plant.station}, "source": "mock"})

    def go_to(self, goal: NavGoal) -> NavResult:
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
        self._cancelled.add(request_id)
        return True


class LlmMock:
    """大脑的两种角色：订单解析和异常诊断。"""

    def __init__(self, latency_ms: float = 50.0, recipes: dict[str, dict[str, Any]] | None = None,
                 drinks: dict[str, dict[str, Any]] | None = None) -> None:
        self.latency_ms = latency_ms
        self.calls = 0
        self.recipes = recipes
        self.drinks = drinks or {}
        self.diagnoses: list[dict[str, Any]] = []

    def _sleep(self) -> None:
        self.calls += 1
        time.sleep(self.latency_ms / 1000.0)

    def parse_recipe(self, text: str) -> dict[str, Any] | None:
        self._sleep()
        return mock_recipe(text, self.recipes, self.drinks)

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._sleep()
        self.diagnoses.append(dict(payload))
        return {"action": "retry", "case_id": payload.get("case_id", "default_failure"),
                "reason": "mock diagnosis"}

# ================================================================== remote 端口
class _Http:
    def __init__(self, base: str, timeout_s: float, headers: dict[str, str] | None = None) -> None:
        self.base = base.rstrip("/")
        self.timeout_s = timeout_s
        self.headers = headers or {}

    def post(self, path: str, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + path, data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get(self, path: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(self.base + path, headers=self.headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


class VlaRemote:
    def __init__(self, base: str, timeout_s: float, model: str = "") -> None:
        self.http = _Http(base, timeout_s)
        self.model = model

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        try:
            body = self.http.get("/status", timeout_s=timeout_s)
            return RobotStatus(
                state=str(body.get("state", body.get("status", "idle"))),
                request_id=str(body.get("request_id", "")),
                error=body.get("error"),
                meta=dict(body.get("meta", {})),
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError) as exc:
            return RobotStatus(state="error", error=f"transport:{type(exc).__name__}")

    def observe(self, step: str = "", timeout_s: float | None = None) -> Observation:
        try:
            request_id = f"vla-observe-{uuid.uuid4().hex}"
            deadline = int(time.time() * 1000) + int(self.http.timeout_s * 1000)
            body = self.http.post("/observation", {
                "step": step,
                "request_id": request_id,
                "deadline_ms": deadline,
                "cancel_token": "",
            }, timeout_s=timeout_s)
            meta = body.get("meta", {}) if isinstance(body.get("meta", {}), dict) else {}
            raw = body.get("observation", meta.get("observation", body))
            return Observation(images=dict(raw.get("images", {})),
                               joints=list(raw.get("joints", [])),
                               eef=dict(raw.get("eef", {})),
                               measurements=dict(raw.get("measurements", raw.get("measure", {}))),
                               step=step, source="camera")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError):
            return Observation(step=step, source="unavailable")

    def infer(self, req: VlaRequest) -> VlaResult:
        request_id = req.request_id or f"vla-{uuid.uuid4().hex}"
        deadline = req.deadline_ms or int(time.time() * 1000) + int(self.http.timeout_s * 1000)
        payload = {
            "step": req.step,
            "task_token": req.task_token,
            "instruction": req.instruction,
            "horizon": req.horizon,
            "request_id": request_id,
            "deadline_ms": deadline,
            "cancel_token": req.cancel_token,
            "capture_observation": req.capture_observation,
        }
        # 默认由 VLA 服务在机器人侧读取实时相机、关节和末端位姿。
        # 只有调用方明确提供上下文时才附带，避免把上一轮状态误当成当前视觉输入。
        if req.observation is not None:
            payload["context_observation"] = {
                "images": req.observation.images,
                "joints": req.observation.joints,
                "eef": req.observation.eef,
                "measurements": req.observation.measurements,
            }
        if self.model:
            payload["model"] = self.model
        t0 = time.perf_counter()
        try:
            remaining_s = max(0.001, (deadline - int(time.time() * 1000)) / 1000.0)
            body = self.http.post("/infer", payload, timeout_s=remaining_s)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self.cancel(request_id, req.cancel_token)
            return VlaResult(ok=False, request_id=request_id,
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             error=f"transport:{type(exc).__name__}")
        meta = dict(body.get("meta", {}))
        if "observation" in body and "observation" not in meta:
            meta["observation"] = body["observation"]
        if "measure" in body and "measure" not in meta:
            meta["measure"] = body["measure"]
        for key in ("uncertain", "vla_status", "task_status"):
            if key in body and key not in meta:
                meta[key] = body[key]
        return VlaResult(
            ok=bool(body.get("ok", False)),
            request_id=str(body.get("request_id", request_id)),
            chunk=body.get("chunk", []),
            latency_ms=float(body.get("latency_ms", (time.perf_counter() - t0) * 1000)),
            meta=meta,
            error=body.get("error"),
        )

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        try:
            body = self.http.post(
                "/cancel", {"request_id": request_id, "cancel_token": cancel_token},
                timeout_s=min(self.http.timeout_s, 1.0),
            )
            return bool(body.get("ok", False))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False


class NavRemote:
    def __init__(self, base: str, timeout_s: float) -> None:
        self.http = _Http(base, timeout_s)

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        try:
            body = self.http.get("/status", timeout_s=timeout_s)
            return RobotStatus(
                state=str(body.get("state", body.get("status", "idle"))),
                location=str(body.get("location", body.get("station", ""))),
                request_id=str(body.get("request_id", "")),
                error=body.get("error"),
                meta=dict(body.get("meta", {})),
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError) as exc:
            return RobotStatus(state="error", error=f"transport:{type(exc).__name__}")

    def current_location(self, timeout_s: float | None = None) -> NavResult:
        try:
            body = self.http.get("/location", timeout_s=timeout_s)
            meta = dict(body.get("meta", {}))
            if "measure" in body and "measure" not in meta:
                meta["measure"] = body["measure"]
            return NavResult(
                ok=bool(body.get("ok", True)),
                request_id=str(body.get("request_id", "")),
                station=str(body.get("station", body.get("location", ""))),
                pose=list(body.get("pose", [])),
                meta=meta,
                error=body.get("error"),
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError) as exc:
            failure_case = "timeout" if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower() else "default_failure"
            return NavResult(ok=False, error=f"transport:{type(exc).__name__}",
                             meta={"failure_case": failure_case})

    def go_to(self, goal: NavGoal) -> NavResult:
        request_id = goal.request_id or f"nav-{uuid.uuid4().hex}"
        deadline = goal.deadline_ms or int(time.time() * 1000) + int(self.http.timeout_s * 1000)
        t0 = time.perf_counter()
        try:
            remaining_s = max(0.001, (deadline - int(time.time() * 1000)) / 1000.0)
            body = self.http.post("/go_to", {
                "step": goal.step, "station": goal.station, "timeout_s": goal.timeout_s,
                "request_id": request_id, "deadline_ms": deadline,
                "cancel_token": goal.cancel_token,
                "metadata": goal.metadata,
            }, timeout_s=remaining_s)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            self.cancel(request_id, goal.cancel_token)
            failure_case = "timeout" if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower() else "default_failure"
            return NavResult(ok=False, request_id=request_id, station=goal.station,
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             error=f"transport:{type(exc).__name__}",
                             meta={"failure_case": failure_case})
        meta = dict(body.get("meta", {}))
        if "measure" in body and "measure" not in meta:
            meta["measure"] = body["measure"]
        if "uncertain" in body and "uncertain" not in meta:
            meta["uncertain"] = body["uncertain"]
        return NavResult(
            ok=bool(body.get("ok", False)),
            request_id=str(body.get("request_id", request_id)),
            station=str(body.get("station", goal.station)),
            pose=body.get("pose", []),
            latency_ms=float(body.get("latency_ms", 0.0)),
            meta=meta,
            error=body.get("error"),
        )

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        try:
            body = self.http.post(
                "/cancel", {"request_id": request_id, "cancel_token": cancel_token},
                timeout_s=min(self.http.timeout_s, 1.0),
            )
            return bool(body.get("ok", False))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False


# ===================================================================== 组装
@dataclass
class Ports:
    vla: Any
    nav: Any
    llm: Any
    plant: MockPlant | None = None

    def reset(self) -> None:
        if self.plant is not None:
            self.plant.reset()


class _Counting:
    """透明代理：给任何端口加一个 calls 计数器。

    记账需要"这杯用了几次推理"，而这件事不该写进每个适配器里。
    """

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "calls", 0)

    def __getattr__(self, name: str):
        target = getattr(self.inner, name)
        if not callable(target):
            return target

        def wrapper(*args, **kwargs):
            if name not in {"observe", "status", "current_location"}:
                object.__setattr__(self, "calls", self.calls + 1)
            return target(*args, **kwargs)

        return wrapper


def build_ports(cfg: Config, plant: MockPlant | None = None,
                faults: FaultPlan | None = None) -> Ports:
    """唯一需要改的地方：真服务上线后改环境变量，这个函数不用动。"""
    plant = plant or MockPlant()
    faults = faults or FaultPlan()
    lat = cfg.mock_latency_ms

    def pick(name: str, mock_factory, remote_factory):
        return mock_factory() if cfg.impl_for(name) == "mock" else remote_factory()

    return Ports(
        vla=_Counting(pick("vla",
                           lambda: VlaMock(plant, faults, lat),
                           lambda: VlaRemote(cfg.endpoints.vla, cfg.timeout_s, cfg.vla_model))),
        nav=_Counting(pick("nav",
                           lambda: NavMock(plant, faults, lat),
                           lambda: NavRemote(cfg.endpoints.nav, cfg.timeout_s))),
        llm=_Counting(pick("llm",
                           lambda: LlmMock(lat, cfg.recipes, cfg.drinks),
                           lambda: _LlmRemote(
                               cfg.endpoints.llm, cfg.timeout_s, cfg.llm_api_key,
                               cfg.llm_model, cfg.recipes, cfg.drinks))),
        plant=plant,
    )


class _LlmRemote:
    def __init__(self, base: str, timeout_s: float, api_key: str = "",
                 model: str = "", recipes: dict[str, dict[str, Any]] | None = None,
                 drinks: dict[str, dict[str, Any]] | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self.http = _Http(base, timeout_s, headers=headers)
        self.model = model
        self.recipes = recipes or {}
        self.drinks = drinks or {}
        self.calls = 0

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = dict(payload)
        if self.model:
            request.setdefault("model", self.model)
        return self.http.post(path, request)

    def parse_recipe(self, text: str) -> dict[str, Any] | None:
        self.calls += 1
        try:
            body = self._post("/parse_recipe", {"text": text})
            recipe = body.get("recipe") if isinstance(body, dict) else None
            return recipe if isinstance(recipe, dict) else body
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            # 配方解析可以使用本地 YAML 目录，避免 LLM 服务未启动时阻断整杯流程。
            return mock_recipe(text, self.recipes, self.drinks)

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        try:
            return self._post("/diagnose", payload)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return {"action": "retry", "reason": "llm_unavailable"}

