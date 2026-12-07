"""VLA、导航、相机和 LLM 的 HTTP 客户端及端口装配。"""

from __future__ import annotations

import base64
import http.client
import io
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .mock import CameraMock, FaultPlan, LlmMock, MockPlant, NavMock, VlaMock
from .plan import parse_local_recipe
from .state import (
    MAX_AUXILIARY_FRAMES, NavGoal, NavRelativeMove, NavResult, Observation, Ports, RobotStatus,
    VlaRequest, VlaResult, finite_float as _finite_float, normalize_pose as _normalize_pose,
)

# 相机、VLA 和导航位于机器人局域网。
open_robot_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
_TRANSPORT_ERRORS = (OSError, http.client.HTTPException, ValueError, TypeError)


def _clean_str(value: Any) -> str:
    """把可选 JSON 字符串字段规整为 str；None 一律转空串，绝不变成 'None'。"""
    return "" if value is None else str(value)


def _safe_archive_run_id(raw: Any) -> str:
    """将 run_id 规范为安全文件名片段，保留单号与后缀避免同日多单相互覆盖。"""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "run")).strip("_")
    if not cleaned:
        return "run"
    if len(cleaned) <= 32:
        return cleaned
    return f"{cleaned[:18]}_{cleaned[-12:]}"


def _is_timeout(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()


def _read_http_error_json(exc: urllib.error.HTTPError) -> dict[str, Any] | None:
    """尽力解析 HTTPError 的 JSON 错误响应体并关闭底层连接；解析失败返回 None。"""
    try:
        raw = exc.read()
        if not raw:
            return None
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, http.client.HTTPException, ValueError, TypeError):
        return None
    finally:
        try:
            exc.close()
        except Exception:
            pass


class _Http:
    """基于标准库的极简 JSON 客户端，用于 VLA / 导航 / 相机这些内网服务。

    内网直连，不走系统代理，也不重试：超时由上层 watchdog 决定。
    """

    def __init__(self, base: str, timeout_s: float) -> None:
        """base 是服务根地址，末尾斜杠会被去掉，方便后面直接拼路径。"""
        self.base = base.rstrip("/")
        self.timeout_s = timeout_s

    def post(self, path: str, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        """POST 一个 JSON，返回解析后的 JSON。"""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + path, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with open_robot_url(req, timeout=timeout_s or self.timeout_s) as resp:
            return json.load(resp)

    def get(self, path: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        """GET 一个 JSON。"""
        with open_robot_url(self.base + path, timeout=timeout_s or self.timeout_s) as resp:
            return json.load(resp)


class _RobotRemote:
    """导航和 VLA 共用的状态查询和会话取消。"""

    def __init__(self, base: str, timeout_s: float) -> None:
        """base 是服务根地址，如 http://192.168.0.3:8001。"""
        self.http = _Http(base, timeout_s)

    def status(self, timeout_s: float | None = None) -> RobotStatus:
        """查询服务是否空闲；用于下发前预检，避免忙时重复派单。"""
        try:
            body = self.http.get("/status", timeout_s=timeout_s)
            if not isinstance(body, dict):
                raise TypeError("invalid status payload")
            raw_state = body.get("state")
            if raw_state is None:
                raw_state = body.get("status")
            raw_loc = body.get("location")
            if raw_loc is None:
                raw_loc = body.get("station")
            raw_meta = body.get("meta")
            meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            pose = _normalize_pose(body.get("pose"))
            if pose and "pose" not in meta:
                meta["pose"] = pose
            return RobotStatus(
                state=_clean_str(raw_state) or "error",
                location=_clean_str(raw_loc),
                request_id=_clean_str(body.get("request_id")),
                error=None if body.get("error") is None else str(body.get("error")),
                meta=meta,
            )
        except _TRANSPORT_ERRORS as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            return RobotStatus(state="error", error=f"transport:{type(exc).__name__}")

    def cancel(self, request_id: str, cancel_token: str = "") -> bool:
        """取消一次会话；给足底层连发刹停帧的裕量，同时避免长时间阻塞主流程。"""
        try:
            body = self.http.post(
                "/cancel", {"request_id": request_id, "cancel_token": cancel_token},
                timeout_s=min(self.http.timeout_s, 2.0),
            )
            return bool(body.get("ok", False)) if isinstance(body, dict) else False
        except _TRANSPORT_ERRORS as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            return False


class VlaRemote(_RobotRemote):
    """真实 VLA/遥操服务：只负责把指令递过去，不判断动作是否完成。"""

    def infer(self, req: VlaRequest) -> VlaResult:
        """下发一条子任务指令。

        注意：这里的 HTTP 超时只限制「等应答」的时间，不限制物理动作的时长；
        动作做多久由遥操员决定，完成与否由视觉验收判断。
        """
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
            if not isinstance(body, dict):
                raise ValueError("vla_infer_non_dict")
        except urllib.error.HTTPError as exc:
            err_body = _read_http_error_json(exc)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if exc.code in (400, 409):
                err_msg = _clean_str((err_body or {}).get("error")) or f"http_{exc.code}"
                meta = {"failure_case": "service_busy"} if exc.code == 409 else {}
                return VlaResult(ok=False, request_id=request_id, latency_ms=elapsed_ms,
                                 meta=meta, error=err_msg)
            self.cancel(request_id, req.cancel_token)
            return VlaResult(ok=False, request_id=request_id, latency_ms=elapsed_ms,
                             error=f"transport:{type(exc).__name__}")
        except _TRANSPORT_ERRORS as exc:
            self.cancel(request_id, req.cancel_token)
            return VlaResult(ok=False, request_id=request_id,
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             error=f"transport:{type(exc).__name__}")
        raw_meta = body.get("meta")
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        for key in ("observation", "measure", "uncertain", "vla_status", "task_status"):
            if key in body and key not in meta:
                meta[key] = body[key]
        lat = _finite_float(body.get("latency_ms"))
        return VlaResult(
            ok=bool(body.get("ok", False)),
            request_id=request_id,
            latency_ms=lat if lat is not None else (time.perf_counter() - t0) * 1000,
            meta=meta,
            error=body.get("error"),
        )


class CameraRemote:
    """真实相机服务：从 Orin 上的桥接服务取最新一帧。"""

    def __init__(self, base: str, timeout_s: float, views: tuple[str, ...] = ("head",)) -> None:
        """views 决定取哪几路画面；单桌遥操只要 head。"""
        self.http = _Http(base, timeout_s)
        self.views = tuple(view for view in views if view)

    def frame(self, step: str = "", timeout_s: float | None = None) -> Observation:
        """取一帧；取不到时返回 source="unavailable"，由上层决定重试还是中止。

        timestamp_ms 很重要：engine 靠它判断"是不是新的一帧"，
        避免同一张图反复送给视觉模型、白花 API 费用。
        """
        try:
            path = "/frame?step=" + urllib.parse.quote(step)
            if self.views:
                path += "&camera=" + urllib.parse.quote(",".join(self.views))
            body = self.http.get(path, timeout_s=timeout_s)
            if not isinstance(body, dict):
                raise ValueError("camera_frame_non_dict")
            meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
            raw = body.get("observation", meta.get("observation", body))
            if not isinstance(raw, dict):
                raise ValueError("camera_observation_non_dict")
            images = dict(raw.get("images") or {})
            raw_stamps = meta.get("timestamps_ms")
            timestamps_ms = raw_stamps if isinstance(raw_stamps, dict) else {}
            head_ts = 0
            if "head" in images and "head" in timestamps_ms:
                try:
                    head_ts = int(timestamps_ms["head"] or 0)
                except (TypeError, ValueError):
                    head_ts = 0
            if head_ts > 0:
                # 丢弃明显滞后于主视角 head 的陈旧辅视角帧（>2s），自动降级单 head。
                for view in list(images):
                    if view == "head" or view not in timestamps_ms:
                        continue
                    try:
                        aux_ts = int(timestamps_ms[view] or 0)
                    except (TypeError, ValueError):
                        aux_ts = 0
                    if aux_ts <= 0 or (head_ts - aux_ts) > 2000:
                        images.pop(view, None)
            timestamp_ms = head_ts if head_ts > 0 else int(raw.get("timestamp_ms") or 0)
            return Observation(
                images=images,
                joints=list(raw.get("joints") or []),
                eef=dict(raw.get("eef") or {}),
                measurements=dict(raw.get("measurements") or raw.get("measure") or {}),
                step=step,
                source="camera",
                timestamp_ms=timestamp_ms,
            )
        except (*_TRANSPORT_ERRORS, AttributeError) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            return Observation(step=step, source="unavailable")


class NavRemote(_RobotRemote):
    """真实导航服务；单桌模式下默认不启用。"""

    @staticmethod
    def _nav_station(body: dict[str, Any]) -> str:
        raw = body.get("station")
        if raw is None:
            raw = body.get("location")
        return _clean_str(raw)

    @staticmethod
    def _parse_nav_meta(body: dict[str, Any]) -> dict[str, Any]:
        raw_meta = body.get("meta")
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        for key in ("measure", "uncertain", "delta"):
            if key in body and key not in meta:
                meta[key] = body[key]
        return meta

    def _http_error_result(self, exc: urllib.error.HTTPError, *, request_id: str,
                           elapsed_ms: float, cancel_token: str = "") -> NavResult:
        """把 409/400 等业务 HTTP 错误转为结构化 NavResult，避免误发 /cancel；5xx 仍触发 /cancel。"""
        body = _read_http_error_json(exc)
        if body is not None:
            meta = self._parse_nav_meta(body)
            meta["http_status"] = exc.code
            if exc.code == 409:
                meta.setdefault("failure_case", "service_busy")
            elif exc.code == 400:
                meta.setdefault("failure_case", "nav_failure")
            elif exc.code >= 500:
                meta.setdefault("failure_case", "default_failure")
                meta["cancelled"] = self.cancel(request_id, cancel_token) if request_id else False
            raw_lat = _finite_float(body.get("latency_ms"))
            return NavResult(
                ok=False,
                request_id=_clean_str(body.get("request_id")) or request_id,
                station=self._nav_station(body),
                pose=_normalize_pose(body.get("pose")),
                latency_ms=raw_lat if raw_lat is not None else elapsed_ms,
                meta=meta,
                error=_clean_str(body.get("error")) or f"http_{exc.code}",
            )
        if exc.code == 409:
            return NavResult(
                ok=False, request_id=request_id, latency_ms=elapsed_ms,
                error="navigation_busy", meta={"failure_case": "service_busy", "http_status": 409},
            )
        if exc.code == 400:
            return NavResult(
                ok=False, request_id=request_id, latency_ms=elapsed_ms,
                error="http_400", meta={"failure_case": "nav_failure", "http_status": 400},
            )
        cancelled = self.cancel(request_id, cancel_token) if request_id else False
        return NavResult(
            ok=False, request_id=request_id, latency_ms=elapsed_ms,
            error=f"transport:{type(exc).__name__}",
            meta={"failure_case": "default_failure", "cancelled": cancelled, "http_status": exc.code},
        )

    def current_location(self, timeout_s: float | None = None) -> NavResult:
        """读取当前位置，用来判断这一杯要不要移动。"""
        t0 = time.perf_counter()
        try:
            body = self.http.get("/location", timeout_s=timeout_s)
            if not isinstance(body, dict):
                raise TypeError("invalid location payload")
            meta = self._parse_nav_meta(body)
            return NavResult(
                ok=bool(body.get("ok", True)),
                request_id=_clean_str(body.get("request_id")),
                station=self._nav_station(body),
                pose=_normalize_pose(body.get("pose")),
                meta=meta,
                error=None if body.get("error") is None else str(body.get("error")),
            )
        except urllib.error.HTTPError as exc:
            return self._http_error_result(
                exc, request_id="", elapsed_ms=(time.perf_counter() - t0) * 1000,
            )
        except _TRANSPORT_ERRORS as exc:
            failure_case = "timeout" if _is_timeout(exc) else "default_failure"
            return NavResult(ok=False, error=f"transport:{type(exc).__name__}",
                             meta={"failure_case": failure_case})

    def _post_move(self, path: str, payload: dict[str, Any], *, request_id: str,
                   timeout_s: float, deadline_ms: int | None, cancel_token: str = "") -> NavResult:
        """向导航服务发送同步移动请求（/go_to 或 /move_relative）并统一处理超时与错误。"""
        budget_s = max(0.001, float(timeout_s or self.http.timeout_s))
        deadline = deadline_ms or int(time.time() * 1000) + int(budget_s * 1000)
        body_payload = {
            **payload,
            "timeout_s": budget_s,
            "request_id": request_id,
            "deadline_ms": deadline,
            "cancel_token": cancel_token,
        }
        t0 = time.perf_counter()
        try:
            # 留出 0.4s 读裕量，让 8002 超时刹停帧（~0.24s）完成后正常返回 JSON，避免重复 /cancel。
            remaining_s = max(0.001, (deadline - int(time.time() * 1000)) / 1000.0) + 0.4
            body = self.http.post(path, body_payload, timeout_s=remaining_s)
            if not isinstance(body, dict):
                raise TypeError(f"invalid {path} payload")
        except urllib.error.HTTPError as exc:
            return self._http_error_result(
                exc, request_id=request_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                cancel_token=cancel_token,
            )
        except _TRANSPORT_ERRORS as exc:
            cancelled = self.cancel(request_id, cancel_token)
            failure_case = "timeout" if _is_timeout(exc) else "default_failure"
            return NavResult(ok=False, request_id=request_id, station="",
                             latency_ms=(time.perf_counter() - t0) * 1000,
                             error=f"transport:{type(exc).__name__}",
                             meta={"failure_case": failure_case, "cancelled": cancelled})
        elapsed_ms = (time.perf_counter() - t0) * 1000
        raw_lat = _finite_float(body.get("latency_ms"))
        return NavResult(
            ok=bool(body.get("ok", False)),
            request_id=_clean_str(body.get("request_id")) or request_id,
            station=self._nav_station(body),
            pose=_normalize_pose(body.get("pose")),
            latency_ms=raw_lat if raw_lat is not None else elapsed_ms,
            meta=self._parse_nav_meta(body),
            error=None if body.get("error") is None else str(body.get("error")),
        )

    def go_to(self, goal: NavGoal) -> NavResult:
        """同步导航到目标站点；绝不把缺失的 station 回显为目标站点。"""
        request_id = goal.request_id or f"nav-{uuid.uuid4().hex}"
        return self._post_move(
            "/go_to",
            {"step": goal.step, "station": goal.station, "metadata": goal.metadata},
            request_id=request_id,
            timeout_s=goal.timeout_s,
            deadline_ms=goal.deadline_ms,
            cancel_token=goal.cancel_token,
        )

    def move_relative(self, move: NavRelativeMove) -> NavResult:
        """同步执行底盘本体坐标系下的有界相对微调（POST /move_relative）。"""
        request_id = move.request_id or f"navrel-{uuid.uuid4().hex}"
        return self._post_move(
            "/move_relative",
            {
                "step": move.step,
                "forward_m": float(move.forward_m),
                "left_m": float(move.left_m),
                "turn_deg": float(move.turn_deg),
                "metadata": move.metadata,
            },
            request_id=request_id,
            timeout_s=move.timeout_s,
            deadline_ms=move.deadline_ms,
            cancel_token=move.cancel_token,
        )


class _LlmHttp:
    """复用 LLM 的 HTTPS 连接，避免每张图重新建立 TLS 连接。"""

    def __init__(self, base: str, timeout_s: float, headers: dict[str, str] | None) -> None:
        """校验端点必须是完整的 HTTP(S) 地址，并禁用系统代理（trust_env=False）。

        禁用代理很重要：视觉模型走公网，机器人服务走内网，
        如果沿用系统代理设置，内网请求会被错误地绕出去。
        """
        endpoint = httpx.URL(base)
        if endpoint.scheme not in {"http", "https"} or not endpoint.host:
            raise httpx.InvalidURL("LLM endpoint requires an absolute HTTP(S) URL")
        self.client = httpx.Client(base_url=endpoint, headers=headers, timeout=timeout_s, trust_env=False)

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """发一次 JSON 请求；把 httpx 异常统一成 URLError，方便上层统一catch。"""
        try:
            response = self.client.post(path, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code if exc.response is not None else 0
            raise urllib.error.URLError(f"HTTPStatusError:{code}") from exc
        except httpx.HTTPError as exc:
            raise urllib.error.URLError(type(exc).__name__) from exc

    def close(self) -> None:
        """关闭连接池；每单结束由 app 调用。"""
        self.client.close()


def _parse_json_object(raw: str) -> dict[str, Any]:
    """从模型文本响应中解析首个 JSON 对象，兼容 markdown 代码块包装。"""
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise
        parsed, _ = json.JSONDecoder().raw_decode(text, start)
    return parsed if isinstance(parsed, dict) else {}


class LlmRemote:
    """多模态模型客户端（OpenAI 兼容的 /chat/completions）。

    三个用途共用一个连接：解析订单、异常诊断、视觉验收。
    """

    def __init__(self, base: str, timeout_s: float, api_key: str = "",
                 model: str = "", recipes: dict[str, dict[str, Any]] | None = None,
                 drinks: dict[str, dict[str, Any]] | None = None,
                 archive_dir: str = "") -> None:
        """recipes 是旧版平面目录（兼容用），drinks 是饮品 YAML 目录（主路径）。"""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._deepseek = urllib.parse.urlparse(base).hostname == "api.deepseek.com"
        self.http = _LlmHttp(base, timeout_s, headers=headers)
        self.model = model
        self.recipes = recipes or {}
        self.drinks = drinks or {}
        self.archive_dir = archive_dir.strip()

    @classmethod
    def from_config(cls, cfg: Config) -> LlmRemote:
        """按全局配置构造；视觉模型使用独立的有效超时配置。"""
        return cls(cfg.endpoints.llm, cfg.effective_llm_timeout_s, cfg.llm_api_key, cfg.llm_model,
                   cfg.recipes, cfg.drinks, archive_dir=cfg.vision_archive_dir)

    def close(self) -> None:
        """释放连接池。"""
        self.http.close()

    def parse_recipe(self, text: str) -> dict[str, Any] | None:
        """让模型把订单文字解析成结构化选项。

        只让模型做「抽取」，不让它算配方——数量和步骤一律由 YAML 决定。
        调用失败时回退到本地文字解析，保证没有网络也能接单。
        """
        menu = {drink_id: [drink.get("name", drink_id), *drink.get("aliases", [])]
                for drink_id, drink in self.drinks.items()}
        try:
            return self._chat_json(
                system=("你是咖啡订单解析器。只输出 JSON 对象，省略用户没有明确指定的字段。"
                        "drink_id 使用菜单中与订单匹配的 ID，size 可选 small/medium/large，"
                        "sweetness 可选 none/3/standard/full（对应不另外加糖/少糖/标准糖/多糖，亦兼容 5/7），"
                        "serving 可选 hot/none/less/standard/extra。"
                        "sweetness 只指额外加入的糖浆。未提加糖时省略 sweetness；明确不加糖或无糖填 none，"
                        "只说要加糖而未选甜度填 standard。"
                        f"饮品菜单（ID 对应名称和别名）：{json.dumps(menu, ensure_ascii=False)}。"),
                text=text,
            )
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return parse_local_recipe(text, self.recipes, self.drinks)

    def diagnose(self, payload: dict[str, Any]) -> dict[str, Any]:
        """异常诊断：让模型从 allowed_actions 里挑一个动作。

        模型不能自己生成机器人动作，只能选「重试 / 重新观察 / 人工 / 中止」；
        选完还要由 engine 再校验一遍是否在白名单里。
        """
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

    @classmethod
    def _image_content(cls, observation: dict[str, Any]) -> list[dict[str, Any]]:
        """把观测里的图片转成 API 要求的 image_url 结构。

        兼容三种来源：http 链接、data: 前缀的完整串、以及裸 base64（自动补前缀）。
        """
        content: list[dict[str, Any]] = []
        images = (observation or {}).get("images") or {}
        if not isinstance(images, dict):
            return content
        for value in images.values():
            url = cls._unwrap_image(value)
            if not url:
                continue
            if not url.startswith(("http://", "https://", "data:")):
                url = "data:image/jpeg;base64," + url
            content.append({"type": "image_url", "image_url": {"url": url}})
        return content

    def _chat_json(self, *, system: str, text: str,
                   observation: dict[str, Any] | None = None,
                   max_tokens: int | None = None) -> dict[str, Any]:
        """发一次 chat/completions 并解析出 JSON。

        temperature 固定 0：验收和诊断都要求可复现，不要随机性。
        返回值不是 JSON 对象时抛异常，由各调用方决定兜底方式。
        """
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
        if not isinstance(body, dict):
            raise ValueError("llm_response_non_dict")
        choices = body.get("choices")
        first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = first.get("message")
        raw = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(raw, list):
            raw = "".join(str(part.get("text", "")) for part in raw if isinstance(part, dict))
        raw = str(raw).strip()
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            if start < 0:
                raise
            parsed, _ = json.JSONDecoder().raw_decode(raw, start)
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
        """跨平台清晰标题字体；兼容 Pillow 10.1+ 与旧版本回退。"""
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    @staticmethod
    def _unwrap_image(value: Any) -> str:
        """从观测值中提取图像字符串（兼容 dict 包装）。"""
        if isinstance(value, dict):
            value = value.get("url", value.get("data", ""))
        return value if isinstance(value, str) else ""

    @staticmethod
    def _decode_image(data: str) -> Image.Image:
        """把 base64/data URL 解码为 RGB 图像。"""
        raw = base64.b64decode(data.split(",", 1)[-1], validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")

    @classmethod
    def _evidence_view(cls, payload: dict[str, Any]) -> dict[str, Any]:
        """构造 7 帧（1+6）高对比拼图；有腰部画面时顶部左右并排展示双视角。"""
        observation = payload.get("observation") or {}
        images = observation.get("images") or {}
        history, example = payload.get("history", []), payload.get("success_example")
        torso = cls._unwrap_image(images.get("torso"))
        if not history and not example and not torso:
            return observation
        current = cls._unwrap_image(images.get("head"))
        if not current:
            raise ValueError("head_frame_missing")

        tiles = list(history)
        if example:
            tiles = tiles[:MAX_AUXILIARY_FRAMES - 1]
            tiles.append(("EXAMPLE - REFERENCE ONLY", None))
        else:
            tiles = tiles[-MAX_AUXILIARY_FRAMES:]

        now_bar, tile_bar = 34, 28
        tile_w, tile_h, cols = 400, 225, 3
        now_font = cls._font(20)
        tile_font = cls._font(16)

        head_img = cls._decode_image(current)
        torso_img = None
        if torso:
            try:
                torso_img = cls._decode_image(torso)
            except (OSError, ValueError):
                torso_img = None

        if torso_img is not None:
            for side in ("head", "torso"):
                img = head_img if side == "head" else torso_img
                if img.width >= 320 and img.width != 600:
                    img = img.resize((600, max(1, round(img.height * 600 / img.width))), Image.Resampling.LANCZOS)
                if side == "head":
                    head_img = img
                else:
                    torso_img = img
            top_w = head_img.width + torso_img.width
            top_h = max(head_img.height, torso_img.height)
        else:
            target_w = min(cols, len(tiles)) * tile_w if tiles else 1200
            if head_img.width > 1200:
                head_img = head_img.resize((1200, max(1, round(head_img.height * 1200 / head_img.width))), Image.Resampling.LANCZOS)
            elif tiles and 320 <= head_img.width < target_w:
                head_img = head_img.resize((target_w, max(1, round(head_img.height * target_w / head_img.width))), Image.Resampling.LANCZOS)
            top_w, top_h = head_img.width, head_img.height

        now_section_h = now_bar + top_h
        rows = (len(tiles) + cols - 1) // cols if tiles else 0
        grid_w = min(cols, len(tiles)) * tile_w if tiles else 0
        sheet_w = max(top_w, grid_w)
        cell_h = tile_bar + tile_h
        sheet_h = now_section_h + rows * cell_h

        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        if torso_img is not None:
            split_x = head_img.width
            draw.rectangle((0, 0, split_x - 1, now_bar - 1), fill="#183f35")
            draw.text((8, 6), "NOW - HEAD (TOP VIEW)", fill="white", font=now_font)
            sheet.paste(head_img, (0, now_bar))
            draw.rectangle((split_x, 0, sheet_w - 1, now_bar - 1), fill="#1d4b5a")
            draw.text((split_x + 8, 6), "NOW - TORSO (FRONT VIEW)", fill="white", font=now_font)
            sheet.paste(torso_img, (split_x, now_bar))
            draw.line((split_x, 0, split_x, now_section_h - 1), fill="white", width=2)
        else:
            draw.rectangle((0, 0, sheet_w - 1, now_bar - 1), fill="#183f35")
            draw.text((8, 6), "NOW - LATEST FRAME", fill="white", font=now_font)
            sheet.paste(head_img, (0, now_bar))

        for i, (label, data) in enumerate(tiles):
            row, col = divmod(i, cols)
            x = col * tile_w
            y = now_section_h + row * cell_h
            is_example = data is None
            bar_color = "#8a4f16" if is_example else "#2f3b36"
            draw.rectangle((x, y, x + tile_w - 1, y + tile_bar - 1), fill=bar_color)
            caption = label if is_example else f"#{i + 1} {label}"
            draw.text((x + 8, y + 5), caption, fill="white", font=tile_font)
            if is_example:
                with Image.open(example) as img:
                    tile_img = img.convert("RGB")
            else:
                tile_img = cls._decode_image(data)
            tile_img.thumbnail((tile_w, tile_h))
            sheet.paste(tile_img, (x, y + tile_bar))
            draw.rectangle((x, y, x + tile_w - 1, y + cell_h - 1), outline="#d0d5d2", width=1)

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=80)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"images": {"head": "data:image/jpeg;base64," + encoded}}

    def _archive_vision(self, payload: dict[str, Any], evidence: dict[str, Any], result: dict[str, Any]) -> None:
        """按需保存送审拼图和模型判定结果，便于现场排查误判。"""
        if not self.archive_dir:
            return
        try:
            folder = Path(self.archive_dir)
            folder.mkdir(parents=True, exist_ok=True)
            run_id = _safe_archive_run_id(payload.get("run_id"))
            cup = str(payload.get("cup") or "cup")
            step = str(payload.get("step") or "step")
            poll = int(payload.get("poll_index") or 0)
            stem = f"{run_id}_{cup}_{step}_p{poll:03d}"
            head_url = self._unwrap_image(((evidence or {}).get("images") or {}).get("head"))
            if head_url and "," in head_url:
                (folder / f"{stem}.jpg").write_bytes(base64.b64decode(head_url.split(",", 1)[1]))
            meta = {
                "step": step,
                "poll_index": poll,
                "instruction": payload.get("instruction", ""),
                "completion_check": payload.get("completion_check", ""),
                "completion_criteria": payload.get("completion_criteria", {}),
                "result": result,
            }
            (folder / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def verify_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """视觉验收：这一步的动作现在结束了没有。

        判定以顶部 NOW 大图为主；下方 #1..#6 PAST 小图按时间从早到晚排列，
        用于确认"确实做过这个动作"。若配置了 completion_criteria，则要求模型逐项返回布尔值，
        由代码做全真聚合，降低非思考快模型提前误判风险。
        """
        if not self._image_content(payload.get("observation", {})):
            return {"completed": False, "reason": "camera_image_unavailable"}
        criteria_raw = payload.get("completion_criteria")
        criteria = (
            {str(k): str(v) for k, v in criteria_raw.items() if str(k).strip()}
            if isinstance(criteria_raw, dict) and criteria_raw
            else {}
        )
        try:
            evidence = self._evidence_view(payload)
            if criteria:
                user_payload = {
                    "instruction": payload.get("instruction"),
                    "completion_check": payload.get("completion_check", ""),
                    "completion_criteria": criteria,
                }
                system = (
                    "上方绿色标题大图 NOW 是本轮拍到的最新画面，代表现在（若并排出现 HEAD 与 TORSO，则分别代表俯视与腰部平视的同一时刻）。"
                    "下方深色标题格 #1~#6 PAST 全部拍在 NOW 之前，按从左到右、从上到下由早到晚排列，仅辅助确认目标和已做过的动作；"
                    "每格的 PAST Ns 表示拍于本步开始后第 N 秒。如有橙色标题 EXAMPLE，它只是参考示例。"
                    "请严格按 NOW 画面结合历史证据，对 completion_criteria 中的每一项逐一给出 JSON 布尔 true 或 false。"
                    "严禁臆测画面中未发生的动作：必须先核对每个子项对应的物体实际所在位置（例如在白色底盒上、木桌上还是咖啡机托盘上）与机械臂手部姿态，再独立判定 true/false。"
                    "只有所有子项都明确满足时 completed 才为 true；任何一项不满足、动作仍在进行、手未松开或无法确认时，对应子项填 false 且 completed 填 false。"
                    "看目标位置、容器姿态、液色变化和手部状态即可，无需读清文字或估测毫升数。"
                    "只输出 JSON 对象，格式为：{\"checks\":{\"子项键\":true/false,...},\"completed\":true/false,\"reason\":\"不超过20字依据\"}。"
                )
                max_tokens = 192
            else:
                user_payload = {
                    "instruction": payload.get("instruction"),
                    "completion_check": payload.get("completion_check", ""),
                }
                system = (
                    "上方大图 NOW 是本轮拍到的最后一帧，代表现在。以这张图和 completion_check 判断动作现在是否已结束。"
                    "下方 PAST 小图全部拍在 NOW 之前，从左到右、从上到下由早到晚，仅辅助确认目标和做过的动作。"
                    "每张小图上方的 PAST Ns 表示它拍摄于本步开始后的第 N 秒；"
                    "相邻两格的间隔不一定相同，不要把它们的间隔当成等间隔连续画面。"
                    "即使 PAST 里还在操作，也要用 NOW 判断动作现在是否已经收尾。"
                    "如有 EXAMPLE，它是参考示例。若只有单图，按当前画面判断。"
                    "看目标位置、容器姿态和手部动作即可，无需看清文字、液流或精确用量。"
                    "NOW 已显示本步结果，或历史显示做过本步动作且 NOW 显示动作已结束，返回 {\"completed\":true}。"
                    "动作仍在进行、看错对象，或画面无法区分已做和未做，返回 {\"completed\":false}。"
                    "字段名必须是 completed，值必须是 JSON 布尔 true 或 false，不要使用 done、success 或中文字段。只输出 JSON。"
                )
                max_tokens = 96

            result = self._chat_json(
                system=system,
                text=json.dumps(user_payload, ensure_ascii=False),
                observation=evidence,
                max_tokens=max_tokens,
            )
            parsed = self._normalize_completion(result, criteria)
            self._archive_vision(payload, evidence, parsed)
            return parsed
        except ValueError as exc:
            if str(exc) == "head_frame_missing":
                return {"completed": False, "reason": "camera_image_unavailable"}
            return {"completed": False, "reason": "llm_unavailable"}
        except (OSError, TypeError, KeyError, IndexError, AttributeError):
            return {"completed": False, "reason": "llm_unavailable"}

    @staticmethod
    def _normalize_completion(result: Any, criteria: dict[str, str]) -> dict[str, Any]:
        """校验视觉模型输出；分项核验模式下由代码做严格全真聚合。"""
        if not isinstance(result, dict):
            return {"completed": False, "reason": "invalid_completion_schema"}
        reason = result.get("reason") if isinstance(result.get("reason"), str) else ""
        if criteria:
            checks_raw = result.get("checks")
            if not isinstance(checks_raw, dict):
                return {"completed": False, "reason": "invalid_completion_schema"}
            checks: dict[str, bool] = {}
            for key in criteria:
                val = checks_raw.get(key)
                if not isinstance(val, bool):
                    return {"completed": False, "reason": "invalid_completion_schema"}
                checks[key] = val
            model_completed = result.get("completed")
            explicit_false = model_completed is False or (
                isinstance(model_completed, str) and model_completed.strip().lower() == "false"
            )
            # 只有所有子项都为 true 且模型未显式给 completed=false 才通过。
            completed = all(checks.values()) and not explicit_false
            out: dict[str, Any] = {"completed": completed, "checks": checks}
            if reason:
                out["reason"] = reason
            return out
        if isinstance(result.get("completed"), bool):
            return result
        for key in ("done", "success", "完成"):
            if isinstance(result.get(key), bool):
                normalized: dict[str, Any] = {"completed": result[key]}
                if reason:
                    normalized["reason"] = reason
                return normalized
        return {"completed": False, "reason": "invalid_completion_schema"}


class AnomalyLlmRemote:
    """通道 2 独立视觉异常检测客户端（默认 Gemini 原生协议，亦兼容 OpenAI 协议）。

    与通道 1（LlmRemote.verify_completion）完全解耦：
    - 独立端点、独立模型、独立连接池、独立 prompt 与近期对照拼图；
    - 只输出是否发生配置的严重异常（anomaly: 'none' | case_id），绝不干预成功验收逻辑。
    """

    def __init__(
        self,
        base: str,
        timeout_s: float,
        api_key: str = "",
        model: str = "",
        provider: str = "",
        image_mode: str = "auto",
        archive_dir: str = "",
    ) -> None:
        self.provider = self._detect_provider(provider, base, model)
        self.model = model
        self._deepseek = (
            str(provider or "").strip().lower() == "deepseek"
            or (urllib.parse.urlparse(base).hostname or "").lower() == "api.deepseek.com"
        )
        clean_mode = str(image_mode or "auto").strip().lower()
        if clean_mode in {"montage", "separate"}:
            self.image_mode = clean_mode
        else:
            self.image_mode = "separate" if self._deepseek else "montage"
        self.archive_dir = archive_dir.strip()
        if self.provider == "gemini":
            headers = {"content-type": "application/json"}
            if api_key:
                headers["x-goog-api-key"] = api_key
        else:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self.http = _LlmHttp(base, timeout_s, headers=headers)

    @staticmethod
    def _detect_provider(provider: str, base: str, model: str) -> str:
        clean = str(provider or "").strip().lower()
        if clean in {"gemini", "google"}:
            return "gemini"
        if clean in {"openai", "deepseek"}:
            return "openai"
        host = (urllib.parse.urlparse(base).hostname or "").lower()
        model_l = str(model or "").lower()
        if "googleapis.com" in host or "gemini" in model_l:
            return "gemini"
        return "openai"

    @classmethod
    def from_config(cls, cfg: Config) -> "AnomalyLlmRemote":
        """按全局配置构造通道 2 异常检测客户端。"""
        return cls(
            cfg.effective_anomaly_llm_url,
            cfg.effective_anomaly_llm_timeout_s,
            api_key=cfg.effective_anomaly_llm_api_key,
            model=cfg.effective_anomaly_llm_model,
            provider=cfg.anomaly_llm_provider,
            image_mode=cfg.effective_anomaly_llm_image_mode,
            archive_dir=cfg.vision_archive_dir,
        )

    def close(self) -> None:
        self.http.close()

    @staticmethod
    def _extract_b64_image(data_url: str) -> tuple[str, str]:
        """提取 (media_type, raw_base64)；支持 data URL 或裸 base64。"""
        if data_url.startswith("data:") and "," in data_url:
            header, raw_b64 = data_url.split(",", 1)
            mime = header[5:].split(";", 1)[0] or "image/jpeg"
            return mime, raw_b64
        return "image/jpeg", data_url

    @classmethod
    def _anomaly_evidence_view(cls, payload: dict[str, Any]) -> dict[str, Any]:
        """构造通道 2 专用的 1+3 拼图：顶部高清 NOW（支持 head+torso），下方为起点与最近 2 帧对照。"""
        observation = payload.get("observation") or {}
        images = observation.get("images") or {}
        history = list(payload.get("history") or [])
        torso = LlmRemote._unwrap_image(images.get("torso"))
        if not history and not torso:
            return observation
        current = LlmRemote._unwrap_image(images.get("head"))
        if not current:
            raise ValueError("head_frame_missing")

        tiles = history[:3]
        now_bar, tile_bar = 34, 28
        tile_w, tile_h = 400, 225
        cols = max(1, min(3, len(tiles))) if tiles else 1
        now_font = LlmRemote._font(20)
        tile_font = LlmRemote._font(16)

        head_img = LlmRemote._decode_image(current)
        torso_img = None
        if torso:
            try:
                torso_img = LlmRemote._decode_image(torso)
            except (OSError, ValueError):
                torso_img = None

        if torso_img is not None:
            for side in ("head", "torso"):
                img = head_img if side == "head" else torso_img
                if img.width >= 320 and img.width != 600:
                    img = img.resize((600, max(1, round(img.height * 600 / img.width))), Image.Resampling.LANCZOS)
                if side == "head":
                    head_img = img
                else:
                    torso_img = img
            top_w = head_img.width + torso_img.width
            top_h = max(head_img.height, torso_img.height)
        else:
            target_w = cols * tile_w if tiles else 1200
            if head_img.width > 1200:
                head_img = head_img.resize((1200, max(1, round(head_img.height * 1200 / head_img.width))), Image.Resampling.LANCZOS)
            elif tiles and 320 <= head_img.width < target_w:
                head_img = head_img.resize((target_w, max(1, round(head_img.height * target_w / head_img.width))), Image.Resampling.LANCZOS)
            top_w, top_h = head_img.width, head_img.height

        now_section_h = now_bar + top_h
        rows = 1 if tiles else 0
        grid_w = len(tiles) * tile_w if tiles else 0
        sheet_w = max(top_w, grid_w)
        cell_h = tile_bar + tile_h
        sheet_h = now_section_h + rows * cell_h

        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        if torso_img is not None:
            split_x = head_img.width
            draw.rectangle((0, 0, split_x - 1, now_bar - 1), fill="#7c2d12")
            draw.text((8, 6), "NOW - HEAD (SAFETY CHECK)", fill="white", font=now_font)
            sheet.paste(head_img, (0, now_bar))
            draw.rectangle((split_x, 0, sheet_w - 1, now_bar - 1), fill="#1d4b5a")
            draw.text((split_x + 8, 6), "NOW - TORSO (FRONT VIEW)", fill="white", font=now_font)
            sheet.paste(torso_img, (split_x, now_bar))
            draw.line((split_x, 0, split_x, now_section_h - 1), fill="white", width=2)
        else:
            draw.rectangle((0, 0, sheet_w - 1, now_bar - 1), fill="#7c2d12")
            draw.text((8, 6), "NOW - LATEST FRAME (SAFETY CHECK)", fill="white", font=now_font)
            sheet.paste(head_img, (0, now_bar))

        for i, (label, data) in enumerate(tiles):
            x = i * tile_w
            y = now_section_h
            draw.rectangle((x, y, x + tile_w - 1, y + tile_bar - 1), fill="#2f3b36")
            draw.text((x + 8, y + 5), f"#{i + 1} {label}", fill="white", font=tile_font)
            tile_img = LlmRemote._decode_image(data)
            tile_img.thumbnail((tile_w, tile_h))
            sheet.paste(tile_img, (x, y + tile_bar))
            draw.rectangle((x, y, x + tile_w - 1, y + cell_h - 1), outline="#d0d5d2", width=1)

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=80)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"images": {"head": "data:image/jpeg;base64," + encoded}}

    @staticmethod
    def _normalize_separate_image(data: str, max_w: int = 1200) -> str:
        """规范化独立多图模式下的单张画面：保证 data URL 前缀并在超宽时按比例压到 max_w。"""
        clean = LlmRemote._unwrap_image(data)
        if not clean:
            return ""
        url = clean if clean.startswith(("http://", "https://", "data:")) else ("data:image/jpeg;base64," + clean)
        if not url.startswith("data:image/"):
            return url
        try:
            img = LlmRemote._decode_image(url)
            if img.width <= max_w:
                return url
            resized = img.resize((max_w, max(1, round(img.height * max_w / img.width))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=82)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except (OSError, ValueError):
            return url

    def _chat_json(
        self,
        *,
        system: str,
        text: str,
        observation: dict[str, Any] | None = None,
        content_blocks: list[tuple[str, str]] | None = None,
        max_tokens: int = 256,
    ) -> dict[str, Any]:
        if content_blocks is not None:
            blocks = list(content_blocks)
        else:
            blocks = [("text", text)]
            for item in LlmRemote._image_content(observation or {}):
                if isinstance(item.get("image_url"), dict) and item["image_url"].get("url"):
                    blocks.append(("image", str(item["image_url"]["url"])))

        if self.provider == "gemini":
            parts: list[dict[str, Any]] = []
            for kind, value in blocks:
                if kind == "text":
                    parts.append({"text": value})
                else:
                    mime, raw_b64 = self._extract_b64_image(value)
                    parts.append({"inlineData": {"mimeType": mime, "data": raw_b64}})
            gen_cfg: dict[str, Any] = {
                "temperature": 0,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            }
            model_l = self.model.lower()
            if (
                "robotics-er" in model_l
                or any(tag in model_l for tag in ("gemini-3.8-", "gemini-3.7-", "gemini-3.6-"))
                or ("gemini-2.5-flash" in model_l and "lite" not in model_l)
                or model_l == "gemini-flash-latest"
            ):
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
            elif "gemini-3-flash" in model_l or "gemini-3.1-pro" in model_l or "gemini-3-pro" in model_l:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
            path = f"/v1beta/models/{urllib.parse.quote(self.model, safe='')}:generateContent"
            body = self.http.post(path, {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            })
            if not isinstance(body, dict):
                raise ValueError("gemini_response_non_dict")
            candidates = body.get("candidates") or []
            first = candidates[0] if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict) else {}
            content_obj = first.get("content") if isinstance(first.get("content"), dict) else {}
            out_parts = content_obj.get("parts") if isinstance(content_obj.get("parts"), list) else []
            raw = "".join(
                str(part.get("text", ""))
                for part in out_parts
                if isinstance(part, dict) and not part.get("thought")
            )
            return _parse_json_object(raw)

        content_oa: list[dict[str, Any]] = []
        for kind, value in blocks:
            if kind == "text":
                content_oa.append({"type": "text", "text": value})
            else:
                content_oa.append({"type": "image_url", "image_url": {"url": value}})
        req_body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content_oa},
            ],
        }
        if self._deepseek:
            req_body["thinking"] = {"type": "disabled"}
        body = self.http.post("/chat/completions", req_body)
        if not isinstance(body, dict):
            raise ValueError("llm_response_non_dict")
        choices = body.get("choices")
        first_c = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = first_c.get("message")
        raw = message.get("content", "") if isinstance(message, dict) else ""
        if isinstance(raw, list):
            raw = "".join(str(part.get("text", "")) for part in raw if isinstance(part, dict))
        return _parse_json_object(str(raw))

    def _archive_anomaly(self, payload: dict[str, Any], evidence: dict[str, Any], result: dict[str, Any]) -> None:
        """按需保存通道 2 异常送审拼图与判定 JSON，便于现场调优。"""
        if not self.archive_dir:
            return
        try:
            folder = Path(self.archive_dir)
            folder.mkdir(parents=True, exist_ok=True)
            run_id = _safe_archive_run_id(payload.get("run_id"))
            cup = str(payload.get("cup") or "cup")
            step = str(payload.get("step") or "step")
            poll = int(payload.get("poll_index") or 0)
            stem = f"{run_id}_{cup}_{step}_anom_p{poll:03d}"
            head_url = LlmRemote._unwrap_image(((evidence or {}).get("images") or {}).get("head"))
            if head_url and "," in head_url:
                (folder / f"{stem}.jpg").write_bytes(base64.b64decode(head_url.split(",", 1)[1]))
            meta = {
                "channel": "anomaly",
                "provider": self.provider,
                "model": self.model,
                "image_mode": self.image_mode,
                "step": step,
                "poll_index": poll,
                "instruction": payload.get("instruction", ""),
                "cases": payload.get("cases", {}),
                "result": result,
            }
            (folder / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _normalize_anomaly(result: Any, allowed_cases: dict[str, str]) -> dict[str, Any]:
        """严格校验通道 2 输出：仅允许 'none' 或当前步白名单中的 case_id。"""
        if not isinstance(result, dict):
            return {"anomaly": "none", "error": True, "reason": "invalid_anomaly_schema"}
        raw_anom = result.get("anomaly")
        if not isinstance(raw_anom, str):
            return {"anomaly": "none", "error": True, "reason": "invalid_anomaly_schema"}
        clean = raw_anom.strip()
        reason = str(result.get("reason") or "").strip()
        if clean.lower() in {"", "none", "ok", "normal"}:
            return {"anomaly": "none", "reason": reason}
        if clean not in allowed_cases:
            return {"anomaly": "none", "error": True, "reason": f"unknown_anomaly_case:{clean}"}
        return {"anomaly": clean, "reason": reason}

    def detect_anomaly(self, payload: dict[str, Any]) -> dict[str, Any]:
        """通道 2 异常巡检：仅判断画面是否出现明确严重失败，绝不干预成功验收。"""
        if not LlmRemote._image_content(payload.get("observation", {})):
            return {"anomaly": "none", "error": True, "reason": "camera_image_unavailable"}
        raw_cases = payload.get("cases")
        cases = (
            {str(k): str(v) for k, v in raw_cases.items() if str(k).strip()}
            if isinstance(raw_cases, dict) and raw_cases
            else {}
        )
        if not cases:
            return {"anomaly": "none", "reason": "no_cases_configured"}
        try:
            user_payload = {
                "step": payload.get("step", ""),
                "instruction": payload.get("instruction", ""),
                "elapsed_s": round(float(payload.get("elapsed_s", 0.0) or 0.0), 1),
                "cases": cases,
            }
            user_text = json.dumps(user_payload, ensure_ascii=False)
            common_rules = (
                "请采取严格保守原则（宁可漏报也不误报）："
                "1）动作刚开始尚未拿到杯子、动作正常进行中、机械臂或手部短暂遮挡杯子、正常稳握容器倾斜倒液、杯架卡槽内原本斜放/横放叠着的备用杯、桌上平放的备用空杯盖，均属于正常，必须输出 \"anomaly\":\"none\"；"
                "2）地面通常在镜头视野之外：若 PAST 中明确可见机械手曾握着目标饮用杯（或桌面工作区原本放着目标杯），而 NOW 中机械手已松开变空且桌面既无正立也无横倒的该杯子（杯子凭空消失），也属于非常清晰的掉出桌面/掉地证据，应按 cases 定义输出对应 case_id；"
                "3）除上述明确视觉证据外严禁臆测，anomaly 字段只能是 \"none\" 或 cases 中的某个键名。"
                "只输出 JSON 对象：{\"anomaly\":\"none或case_id\",\"reason\":\"不超过25字中文依据\"}。"
            )
            if self.image_mode == "separate":
                images_map = (payload.get("observation") or {}).get("images") or {}
                head_url = self._normalize_separate_image(images_map.get("head"))
                if not head_url:
                    raise ValueError("head_frame_missing")
                torso_url = self._normalize_separate_image(images_map.get("torso"))
                blocks: list[tuple[str, str]] = [("text", user_text)]
                for i, (label, raw_img) in enumerate(list(payload.get("history") or [])[:3]):
                    norm_hist = self._normalize_separate_image(raw_img)
                    if norm_hist:
                        blocks.append(("text", f"历史帧 #{i + 1} ({label}):"))
                        blocks.append(("image", norm_hist))
                blocks.append(("text", "当前最新画面 (NOW):"))
                blocks.append(("image", head_url))
                if torso_url:
                    blocks.append(("text", "当前腰部平视画面 (NOW - TORSO):"))
                    blocks.append(("image", torso_url))
                system = (
                    "你是机器人咖啡制作的安全异常检测器（通道2）。你只负责检测是否发生了明确、严重的物理失误，"
                    "不要判断当前步骤是否已完成。"
                    "接下来按时间先后给你发多张独立画面：前面几张标注 PAST 的是历史帧，最后一张标注 NOW 的是当前最新画面，请对比它们判断杯子是否突然摔倒或脱手消失。"
                    + common_rules
                )
                raw_result = self._chat_json(
                    system=system,
                    text=user_text,
                    content_blocks=blocks,
                    max_tokens=256,
                )
                parsed = self._normalize_anomaly(raw_result, cases)
                if self.archive_dir:
                    try:
                        archive_ev = self._anomaly_evidence_view(payload)
                    except Exception:
                        archive_ev = {"images": {"head": head_url}}
                    self._archive_anomaly(payload, archive_ev, parsed)
                return parsed

            evidence = self._anomaly_evidence_view(payload)
            system = (
                "你是机器人咖啡制作的安全异常检测器（通道2）。你只负责检测是否发生了明确、严重的物理失误，"
                "不要判断当前步骤是否已完成。"
                "上方标题大图 NOW 是本轮拍到的最新画面（若并排出现 HEAD 与 TORSO，则分别是同一时刻的俯视与腰部平视）。"
                "下方 #1~#3 PAST 是在 NOW 之前按时间从早到晚拍摄的对照帧（覆盖本步起点、过程与最近画面），用于对比物体是否突然摔倒或脱手消失。"
                + common_rules
            )
            raw_result = self._chat_json(
                system=system,
                text=user_text,
                observation=evidence,
                max_tokens=256,
            )
            parsed = self._normalize_anomaly(raw_result, cases)
            self._archive_anomaly(payload, evidence, parsed)
            return parsed
        except ValueError as exc:
            if str(exc) == "head_frame_missing":
                return {"anomaly": "none", "error": True, "reason": "camera_image_unavailable"}
            return {"anomaly": "none", "error": True, "reason": f"anomaly_llm_error:{type(exc).__name__}"}
        except urllib.error.URLError as exc:
            detail = str(getattr(exc, "reason", "") or type(exc).__name__)
            return {"anomaly": "none", "error": True, "reason": f"anomaly_llm_unavailable:{detail}"}
        except (OSError, TypeError, KeyError, IndexError, AttributeError) as exc:
            return {"anomaly": "none", "error": True, "reason": f"anomaly_llm_error:{type(exc).__name__}"}


class _Counting:
    """给端口套一层调用计数，用于账本里的 calls 统计。

    frame / status / current_location / close 不计数：
    它们是轮询类的轻量调用，算进去会让「这杯用了几次推理」失去意义。
    """

    def __init__(self, inner: Any) -> None:
        """包住真实端口，调用时累加计数。"""
        self.inner = inner
        self.calls = 0

    def __getattr__(self, name: str):
        """转发任意方法；只对「有代价的调用」计数。"""
        target = getattr(self.inner, name)
        if not callable(target) or name in {"frame", "status", "current_location", "close"}:
            return target

        def wrapper(*args, **kwargs):
            """真正被调用的替身：先计数再转发。"""
            self.calls += 1
            return target(*args, **kwargs)

        return wrapper


def build_ports(cfg: Config, plant: MockPlant | None = None,
                faults: FaultPlan | None = None) -> Ports:
    """按配置选择各端口的 mock 或 remote 实现。"""
    station_poses = {
        sid: pose
        for sid, scfg in (cfg.stations or {}).items()
        if isinstance(scfg, dict) and len(pose := _normalize_pose(scfg.get("pose"))) == 3
    }
    if plant is None:
        plant = MockPlant(station_poses=station_poses)
    elif station_poses and not plant.station_poses:
        plant.station_poses = dict(station_poses)
    faults = faults or FaultPlan()
    lat = cfg.mock_latency_ms

    vla = (VlaMock(plant, faults, lat) if cfg.impl_for("vla") == "mock"
           else VlaRemote(cfg.endpoints.vla, cfg.timeout_s))
    nav = (NavMock(plant, faults, lat, station_poses=station_poses) if cfg.impl_for("nav") == "mock"
           else NavRemote(cfg.endpoints.nav, cfg.timeout_s))
    camera = (CameraMock(plant) if cfg.impl_for("camera") == "mock"
              else CameraRemote(cfg.endpoints.camera, cfg.timeout_s, cfg.camera_views))
    llm = (LlmMock(lat, cfg.recipes, cfg.drinks) if cfg.impl_for("llm") == "mock"
           else LlmRemote.from_config(cfg))
    anomaly_llm: Any = None
    if cfg.failure_detection_mode != "off":
        if cfg.impl_for("llm") == "mock":
            anomaly_llm = _Counting(LlmMock(lat, cfg.recipes, cfg.drinks))
        elif cfg.effective_anomaly_llm_url or cfg.effective_anomaly_llm_api_key:
            anomaly_llm = _Counting(AnomalyLlmRemote.from_config(cfg))
    return Ports(
        vla=_Counting(vla), nav=_Counting(nav), camera=_Counting(camera),
        llm=_Counting(llm), plant=plant, anomaly_llm=anomaly_llm,
    )
