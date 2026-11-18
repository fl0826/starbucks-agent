"""VLA、导航、相机和 LLM 的 HTTP 客户端及端口装配。"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

import httpx
from PIL import Image, ImageDraw

from .config import Config
from .mock import CameraMock, FaultPlan, LlmMock, MockPlant, NavMock, VlaMock
from .plan import parse_local_recipe
from .state import NavGoal, NavResult, Observation, Ports, RobotStatus, VlaRequest, VlaResult


class _Http:
    def __init__(self, base: str, timeout_s: float) -> None:
        self.base = base.rstrip("/")
        self.timeout_s = timeout_s

    def post(self, path: str, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + path, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get(self, path: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        with urllib.request.urlopen(self.base + path, timeout=timeout_s or self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


class _RobotRemote:
    """导航和 VLA 共用的状态查询和会话取消。"""

    def __init__(self, base: str, timeout_s: float) -> None:
        self.http = _Http(base, timeout_s)

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        try:
            body = self.http.get("/status", timeout_s=timeout_s)
            return RobotStatus(
                state=str(body.get("state", body.get("status", "error"))),
                location=str(body.get("location", body.get("station", ""))),
                request_id=str(body.get("request_id", "")),
                error=body.get("error"),
                meta=dict(body.get("meta", {})),
            )
        except (OSError, ValueError, TypeError) as exc:
            return RobotStatus(state="error", error=f"transport:{type(exc).__name__}")

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        try:
            body = self.http.post(
                "/cancel", {"request_id": request_id, "cancel_token": cancel_token},
                timeout_s=min(self.http.timeout_s, 1.0),
            )
            return bool(body.get("ok", False))
        except (OSError, ValueError):
            return False


class VlaRemote(_RobotRemote):
    def infer(self, req: VlaRequest) -> VlaResult:
        request_id = req.request_id or f"vla-{uuid.uuid4().hex}"
        payload = {
            "step": req.step,
            "instruction": req.instruction,
            "request_id": request_id,
            "cancel_token": req.cancel_token,
        }
        t0 = time.perf_counter()
        try:
            # 仅限制 HTTP 接收等待，不给当前物理子任务设置截止时间。
            body = self.http.post("/infer", payload, timeout_s=self.http.timeout_s)
        except (OSError, ValueError) as exc:
            self.cancel(request_id, req.cancel_token)
            return VlaResult(ok=False, request_id=request_id,
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             error=f"transport:{type(exc).__name__}")
        meta = dict(body.get("meta", {}))
        for key in ("observation", "measure", "uncertain", "vla_status", "task_status"):
            if key in body and key not in meta:
                meta[key] = body[key]
        return VlaResult(
            ok=bool(body.get("ok", False)),
            request_id=request_id,
            latency_ms=float(body.get("latency_ms", (time.perf_counter() - t0) * 1000)),
            meta=meta,
            error=body.get("error"),
        )


class CameraRemote:
    def __init__(self, base: str, timeout_s: float, views: tuple[str, ...] = ("head",)) -> None:
        self.http = _Http(base, timeout_s)
        self.views = tuple(view for view in views if view)

    def frame(self, step: str = "", timeout_s: float | None = None) -> Observation:
        try:
            path = "/frame?step=" + urllib.parse.quote(step)
            if self.views:
                path += "&camera=" + urllib.parse.quote(",".join(self.views))
            body = self.http.get(path, timeout_s=timeout_s)
            meta = body.get("meta", {}) if isinstance(body.get("meta", {}), dict) else {}
            raw = body.get("observation", meta.get("observation", body))
            return Observation(
                images=dict(raw.get("images", {})),
                joints=list(raw.get("joints", [])),
                eef=dict(raw.get("eef", {})),
                measurements=dict(raw.get("measurements", raw.get("measure", {}))),
                step=step,
                source="camera",
                timestamp_ms=int(raw.get("timestamp_ms", 0) or 0),
            )
        except (OSError, ValueError, TypeError):
            return Observation(step=step, source="unavailable")


class NavRemote(_RobotRemote):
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
        except (OSError, ValueError, TypeError) as exc:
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
        except (OSError, ValueError) as exc:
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


class _LlmHttp:
    """复用 LLM 的 HTTPS 连接，避免每张图重新建立 TLS 连接。"""

    def __init__(self, base: str, timeout_s: float, headers: dict[str, str] | None) -> None:
        self.base = base.rstrip("/")
        self.client = httpx.Client(headers=headers, timeout=timeout_s)

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.client.post(self.base + path, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise urllib.error.URLError(type(exc).__name__) from exc

    def close(self) -> None:
        self.client.close()


class LlmRemote:
    def __init__(self, base: str, timeout_s: float, api_key: str = "",
                 model: str = "", recipes: dict[str, dict[str, Any]] | None = None,
                 drinks: dict[str, dict[str, Any]] | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self.http = _LlmHttp(base, timeout_s, headers=headers)
        self._deepseek = urllib.parse.urlparse(base).hostname == "api.deepseek.com"
        self.model = model
        self.recipes = recipes or {}
        self.drinks = drinks or {}

    def close(self) -> None:
        self.http.close()

    def parse_recipe(self, text: str) -> dict[str, Any] | None:
        try:
            return self._chat_json(
                system=("你是咖啡订单解析器。只提取用户明确说出的饮品和规格，"
                        "严格返回 JSON，不要解释："
                        "{\"drink_id\":\"latte或americano\",\"size\":\"small/medium/large\","
                        "\"sweetness\":\"none/3/5/7/standard/full\","
                        "\"serving\":\"hot/none/less/standard/extra\"}。"
                        "没有明确说出的字段不要猜，省略即可。"),
                text=text,
            )
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return parse_local_recipe(text, self.recipes, self.drinks)

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._chat_json(
                system=("你是机器人咖啡异常诊断器。只能从 allowed_actions 中选择一个 action，"
                        "严格返回 JSON：{\"action\":\"retry/reobserve/manual/abort\","
                        "\"case_id\":\"当前case_id\",\"reason\":\"简短原因\"}。"
                        "不要生成机器人底层动作。"),
                text=json.dumps({
                    "step": payload.get("step"),
                    "instruction": payload.get("instruction"),
                    "verdict": payload.get("verdict"),
                    "case_id": payload.get("case_id"),
                    "allowed_actions": payload.get("allowed_actions"),
                    "error": payload.get("error"),
                    "measure": payload.get("measure"),
                }, ensure_ascii=False),
                observation=payload.get("observation", {}),
            )
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return {"action": "manual", "reason": "llm_unavailable"}

    @staticmethod
    def _image_content(observation: dict[str, Any]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for value in (observation or {}).get("images", {}).values():
            if isinstance(value, dict):
                value = value.get("url", value.get("data", ""))
            if not isinstance(value, str) or not value:
                continue
            if not value.startswith(("http://", "https://", "data:")):
                value = "data:image/jpeg;base64," + value
            content.append({"type": "image_url", "image_url": {"url": value}})
        return content

    def _chat_json(self, *, system: str, text: str,
                   observation: dict[str, Any] | None = None,
                   max_tokens: int | None = None) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        content.extend(self._image_content(observation or {}))
        request = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        # 官方 DeepSeek 支持此字段；更换其他中转地址时不发送厂商专用参数。
        if self._deepseek:
            request["thinking"] = {"type": "disabled"}
        body = self.http.post("/chat/completions", request)
        message = body.get("choices", [{}])[0].get("message", {})
        raw = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(raw, list):
            raw = "".join(str(part.get("text", "")) for part in raw if isinstance(part, dict))
        raw = str(raw).strip()
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _evidence_view(payload: dict[str, Any]) -> dict[str, Any]:
        observation = payload.get("observation", {})
        history, example = payload.get("history", []), payload.get("success_example")
        if not history and not example:
            return observation
        # 当前 head 大图在上，历史/示例缩略图在下；API 仍只需支持单图。
        current = observation["images"].get("head")
        if not current:
            raise ValueError("head_frame_missing")
        tiles = list(history)
        if example:
            tiles.append(("EXAMPLE (not this cup)", None))
        with Image.open(io.BytesIO(base64.b64decode(current.split(",", 1)[-1], validate=True))) as img:
            img.thumbnail((1280, 720))
            current_image = img.convert("RGB")
        cols = min(4, len(tiles))
        offset = 24 + current_image.height
        sheet = Image.new("RGB", (max(current_image.width, cols * 320),
                                  offset + ((len(tiles) + cols - 1) // cols) * 204), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 4), "NOW - current cup", fill="black")
        sheet.paste(current_image, (0, 24))
        for i, (label, data) in enumerate(tiles):
            source = io.BytesIO(base64.b64decode(data.split(",", 1)[-1], validate=True)) if data is not None else example
            with Image.open(source) as img:
                img.thumbnail((320, 180))
                x, y = i % cols * 320, offset + i // cols * 204
                sheet.paste(img.convert("RGB"), (x, y + 24))
                draw.text((x + 4, y + 4), label, fill="black")
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=78)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"images": {"head": "data:image/jpeg;base64," + encoded}}

    def verify_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._image_content(payload.get("observation", {})):
            return {"completed": False, "reason": "camera_image_unavailable"}
        try:
            return self._chat_json(
                system=("验收本杯的当前指令，跟踪同一目标饮用杯，区分饮用杯和接浓缩的小杯。"
                        "单图是此刻；如为拼图，上方 NOW 才是此刻，BEFORE 是指令下发前，DURING/POLL 是本步较早画面，"
                        "EXAMPLE 是另一杯的完成示意，绝不是本杯的证据。缺少的时刻不可脑补。"
                        "按判据逐项检查动作证据和最终状态，仍在操作、对象不明、遮挡或缺证都返回"
                        " {\"completed\":false}；全部有证据才返回 {\"completed\":true}。只输出 JSON。"),
                text=json.dumps({
                    "instruction": payload.get("instruction"),
                    "completion_check": payload.get("completion_check", ""),
                }, ensure_ascii=False),
                observation=self._evidence_view(payload),
                max_tokens=32,
            )
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return {"completed": False, "reason": "llm_unavailable"}


class _Counting:
    """统计端口调用次数。"""

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "calls", 0)

    def __getattr__(self, name: str):
        target = getattr(self.inner, name)
        if not callable(target):
            return target

        def wrapper(*args, **kwargs):
            if name not in {"frame", "status", "current_location", "close"}:
                object.__setattr__(self, "calls", self.calls + 1)
            return target(*args, **kwargs)

        return wrapper


def build_ports(cfg: Config, plant: MockPlant | None = None,
                faults: FaultPlan | None = None) -> Ports:
    """按配置选择各端口的 mock 或 remote 实现。"""
    plant = plant or MockPlant()
    faults = faults or FaultPlan()
    lat = cfg.mock_latency_ms

    def pick(name: str, mock_factory, remote_factory):
        return mock_factory() if cfg.impl_for(name) == "mock" else remote_factory()

    return Ports(
        vla=_Counting(pick("vla",
                           lambda: VlaMock(plant, faults, lat),
                           lambda: VlaRemote(cfg.endpoints.vla, cfg.timeout_s))),
        nav=_Counting(pick("nav",
                           lambda: NavMock(plant, faults, lat),
                           lambda: NavRemote(cfg.endpoints.nav, cfg.timeout_s))),
        camera=_Counting(pick("camera",
                             lambda: CameraMock(plant),
                             lambda: CameraRemote(cfg.endpoints.camera, cfg.timeout_s, cfg.camera_views))),
        llm=_Counting(pick("llm",
                           lambda: LlmMock(lat, cfg.recipes, cfg.drinks),
                           lambda: LlmRemote(
                               cfg.endpoints.llm, cfg.timeout_s, cfg.llm_api_key,
                               cfg.llm_model, cfg.recipes, cfg.drinks))),
        plant=plant,
    )
