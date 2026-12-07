"""网页与命令行入口、运行装配和串行杯次调度。"""

from __future__ import annotations

import argparse
import base64
import getpass
import http.client
import json
import os
import signal
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlsplit

import httpx

from . import clients
from .config import Config, Endpoints, load_settings, parse_camera_views
from .engine import Orchestrator, configure_vision_log
from .mock import FaultPlan
from .plan import SKILLS
from .queue_manager import OrderQueueManager
from .state import Memory, NavRelativeMove, Runtime


@dataclass
class OrderJob:
    """队列里的一张单：订单文字、杯号、状态和结果。"""

    order: str
    cup_id: str
    attempts: int = 0
    status: str = "queued"          # queued / making / completed / stopped / failed
    summary: dict[str, Any] | None = None
    start_step_index: int = 0
    prior_steps: list[dict[str, Any]] | None = None


class OrderScheduler:
    """按杯次串行执行，最终失败时暂停后续杯次。

    一台机器人同一时刻只能做一杯，所以这里刻意不做并行；
    将来多机器人时，把 run_cup 换成独立 worker 再开并行即可。
    """

    def __init__(self, orchestrator: Orchestrator, config: Config) -> None:
        """orchestrator 负责真正做一杯，config 提供重排和暂停策略。"""
        self.orchestrator = orchestrator
        self.config = config
        self.queue: deque[OrderJob] = deque()
        self.jobs: dict[str, OrderJob] = {}
        self.results: list[dict[str, Any]] = []
        self.paused = False
        self.active_cup: str | None = None

    def submit(
        self,
        order: str,
        cup_id: str,
        *,
        start_step_index: int = 0,
        prior_steps: list[dict[str, Any]] | None = None,
    ) -> OrderJob:
        """把一张单加进队列；杯号重复直接报错，避免结果互相覆盖。"""
        if cup_id in self.jobs:
            raise ValueError(f"duplicate cup_id: {cup_id}")
        job = OrderJob(
            order=order,
            cup_id=cup_id,
            start_step_index=max(0, int(start_step_index or 0)),
            prior_steps=prior_steps,
        )
        self.jobs[cup_id] = job
        self.queue.append(job)
        return job

    def run_pending(self) -> list[dict[str, Any]]:
        """按顺序执行待处理杯次。"""
        while self.queue and not self.paused:
            if self.orchestrator.rt.stop_event.is_set():
                self.paused = True
                break
            job = self.queue.popleft()
            self.active_cup = job.cup_id
            job.status = "making"
            job.attempts += 1
            if job.attempts == 1 and job.start_step_index > 0:
                summary = self.orchestrator.run_cup(
                    job.order,
                    job.cup_id,
                    start_step_index=job.start_step_index,
                    prior_steps=job.prior_steps,
                )
            else:
                summary = self.orchestrator.run_cup(job.order, job.cup_id)
            job.summary = summary
            abort_reason = str(summary.get("abort_reason") or "")
            non_retriable_abort = (
                "chassis_topic_conflict" in abort_reason
                or "tracking_error_exceeded" in abort_reason
                or abort_reason.startswith((
                    "manual_intervention_required:",
                    "navigation_disabled:",
                    "station_missing:",
                    "plan_invalid:",
                ))
                or abort_reason in {"recipe_not_found", "plan_missing"}
            )
            if self.orchestrator.rt.stop_event.is_set() or abort_reason == "manual_stop":
                job.status = "completed" if summary.get("ok") else "stopped"
                self.paused = True
            elif abort_reason.startswith("visual_poll_limit_reached:"):
                job.status = "stopped"
                self.paused = True
            elif summary.get("ok"):
                job.status = "completed"
            elif (
                not non_retriable_abort
                and self.config.recovery_enabled
                and job.attempts <= self.config.order_retries
            ):
                job.status = "queued"
                self.queue.appendleft(job)
            else:
                job.status = "failed"
                if self.config.pause_on_order_failure or non_retriable_abort:
                    self.paused = True
            if job.status != "queued":
                self.results.append(summary)
            self.active_cup = None
        return list(self.results)

    def status(self, cup_id: str | None = None) -> dict[str, Any]:
        """查询某杯或整个队列的状态，给网页轮询用。"""
        if cup_id is not None:
            job = self.jobs[cup_id]
            return {"cup": job.cup_id, "order": job.order, "status": job.status,
                    "attempts": job.attempts, "summary": job.summary}
        return {
            "paused": self.paused,
            "active_cup": self.active_cup,
            "queued": [job.cup_id for job in self.queue],
            "orders": {key: self.status(key) for key in self.jobs},
        }


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def _run_config(payload: dict[str, Any], config_path: str | None,
                default_impl: str | None) -> Config:
    """把网页/命令行传来的参数叠加到基准配置上。

    优先级：请求显式指定 > 启动参数 --impl > YAML 配置。
    这样同一个进程里可以临时用页面切换 mock/remote，不用改配置文件。
    """
    base_cfg = Config.from_env(config_path)
    requested_impl = payload.get("impl") or default_impl
    ports = ("nav", "vla", "camera", "llm")
    request_overrides = dict.fromkeys(ports, str(requested_impl)) if requested_impl else {}
    for port in ports:
        value = payload.get(f"{port}_impl")
        if value:
            request_overrides[port] = str(value)
    return replace(
        base_cfg,
        impl=str(requested_impl or base_cfg.impl),
        request_impl_overrides=request_overrides,
        mock_latency_ms=float(payload.get("latency_ms", base_cfg.mock_latency_ms)),
        step_timeout_s=float(payload.get("step_timeout_s", base_cfg.step_timeout_s)),
        nav_timeout_s=float(payload.get("nav_timeout_s", base_cfg.nav_timeout_s)),
        camera_views=parse_camera_views(payload.get("camera_views", base_cfg.camera_views)),
        degrade_retries=int(payload.get("degrade_retries", base_cfg.degrade_retries)),
    )


def run_orders(payload: dict[str, Any], *, config_path: str | None = None,
               default_impl: str | None = None, memory_path: str | None = None,
               output_dir: str | None = None,
               stop_event: threading.Event | None = None,
               on_progress: Callable[[dict], None] | None = None, run_id: str | None = None) -> dict[str, Any]:
    """组装运行环境并执行杯次；网页与 CLI 共用此入口。"""
    cfg = _run_config(payload, config_path, default_impl)
    order = str(payload.get("order", "拿铁"))
    cups = max(1, min(int(payload.get("cups", 1)), 20))
    faults = FaultPlan(payload.get("inject", []))
    memory = Memory(memory_path)
    stop_event = stop_event if stop_event is not None else threading.Event()
    rt = Runtime(cfg=cfg, ports=clients.build_ports(cfg, faults=faults), memory=memory,
                 stop_event=stop_event)
    try:
        def report(snapshot: dict) -> None:
            """在进度快照上补齐订单信息，再转给网页。"""
            on_progress({**snapshot, "order": order, "cups": cups,
                         "cup_number": int(snapshot["cup"].removeprefix("cup"))})

        orch = Orchestrator(rt, report if on_progress else None, run_id=run_id)
        scheduler = OrderScheduler(orch, cfg)
        start_step_index = max(0, int(payload.get("start_step_index", 0) or 0))
        prior_steps = payload.get("prior_steps") if isinstance(payload.get("prior_steps"), list) else None
        for i in range(1, cups + 1):
            scheduler.submit(
                order,
                f"cup{i:03d}",
                start_step_index=start_step_index if i == 1 else 0,
                prior_steps=prior_steps if i == 1 else None,
            )
        summaries = scheduler.run_pending()
    finally:
        for port_obj in (rt.llm, rt.anomaly_llm):
            close = getattr(port_obj, "close", None)
            if close:
                close()
    if output_dir:
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        for summary in summaries:
            (folder / f"{summary['cup']}.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    memory.save()
    return {
        "ok": all(item["ok"] for item in summaries) and not scheduler.paused,
        "summaries": summaries,
        "queue": scheduler.status(),
        "stopped": stop_event.is_set(),
        "faults_remaining": faults.remaining(),
    }


def _exception_diagnostic(exc: BaseException) -> str:
    """只记录异常类型、固定提示和代码位置，异常原文可能带有请求内容或凭据。"""
    parts = []
    seen = set()
    error: BaseException | None = exc
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        label = type(error).__name__
        if isinstance(error, ImportError) and "socksio" in str(error).lower():
            label += "（缺少 SOCKS 代理依赖 socksio）"
        elif isinstance(error, httpx.InvalidURL):
            label += ("（URL 端口格式无效）" if str(error).startswith("Invalid port:")
                      else "（请检查模型服务 URL 的协议、主机和端口）")
        elif isinstance(error, json.JSONDecodeError):
            label += f"（JSON 第 {error.lineno} 行，第 {error.colno} 列）"
        elif isinstance(error, OSError) and isinstance(error.errno, int):
            label += f" errno={error.errno}"
        locations = [f"{Path(frame.f_code.co_filename).name}:{line} ({frame.f_code.co_name})"
                     for frame, line in traceback.walk_tb(error.__traceback__)]
        parts.append(" -> ".join([label, *locations]))
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return " | caused by ".join(parts)


class Handler(BaseHTTPRequestHandler):
    """下单页和状态接口的 HTTP 处理器。

    类属性即进程级共享状态：运行锁保证一次只有一张单在跑，
    progress/result 让网页在请求断开后仍能拿到进度和最终结果。
    """

    config_path: str | None = None
    default_impl: str | None = None
    orders_db_path: str | Path | None = None
    run_lock = threading.Lock()
    control_lock = threading.Lock()
    active_stop_event: threading.Event | None = None
    run_id: str | None = None
    progress: dict | None = None
    result: dict | None = None
    queue_manager: OrderQueueManager | None = None
    _camera_cfg_cache: tuple[tuple[Any, ...], float, str, float] | None = None

    @classmethod
    def _run_queued_order(cls, payload: dict[str, Any], *, stop_event: threading.Event,
                          on_progress: Callable[[dict], None], run_id: str) -> dict[str, Any]:
        return run_orders(
            payload,
            config_path=cls.config_path,
            default_impl=cls.default_impl,
            stop_event=stop_event,
            on_progress=on_progress,
            run_id=run_id,
        )

    @classmethod
    def _on_queue_run_start(cls, run_id: str, stop_event: threading.Event) -> None:
        cls.active_stop_event = stop_event
        cls.run_id = run_id
        cls.progress = None
        cls.result = None

    @classmethod
    def _on_queue_run_finish(cls, run_id: str, response: dict[str, Any]) -> None:
        if cls.run_id == run_id:
            cls.result = response
            cls.active_stop_event = None

    @classmethod
    def init_queue_manager(
        cls,
        *,
        db_path: str | Path | None = None,
        auto_start: bool = True,
    ) -> OrderQueueManager:
        with cls.control_lock:
            existing = cls.__dict__.get("queue_manager")
            if existing is not None:
                return existing
            target_db = db_path if db_path is not None else cls.orders_db_path
            qm = OrderQueueManager(
                db_path=target_db,
                config_loader=cls.config,
                order_runner=cls._run_queued_order,
                run_lock=cls.run_lock,
                control_lock=cls.control_lock,
                on_run_start=cls._on_queue_run_start,
                on_progress=cls.publish,
                on_run_finish=cls._on_queue_run_finish,
                auto_start=auto_start,
            )
            cls.queue_manager = qm
            return qm

    @classmethod
    def get_queue_manager(cls) -> OrderQueueManager:
        existing = cls.__dict__.get("queue_manager")
        if existing is not None:
            return existing
        return cls.init_queue_manager()

    @classmethod
    def shutdown_queue_manager(cls) -> None:
        with cls.control_lock:
            qm = cls.__dict__.get("queue_manager")
            if qm is not None:
                cls.queue_manager = None
        if qm is not None:
            qm.shutdown()

    @classmethod
    def run_status(cls, known_result: str | None = None) -> dict:
        """当前运行快照：在跑吗、停到哪一步、结果是什么。

        known_result 传入网页已知的 run_id，用来避免重复下发同一份结果。
        """
        with cls.control_lock:
            event = cls.active_stop_event
            snapshot = {"running": event is not None, "stopping": event is not None and event.is_set(),
                        "run_id": cls.run_id, "progress": cls.progress}
            if not known_result or known_result != cls.run_id:
                snapshot["result"] = cls.result
            qm = cls.__dict__.get("queue_manager")
        if qm is not None:
            snapshot["queue"] = qm.snapshot()
        return snapshot

    @classmethod
    def publish(cls, snapshot: dict) -> None:
        """engine 每推进一步就调这里，把进度存进共享状态供网页轮询。"""
        with cls.control_lock:
            cls.progress = snapshot

    @classmethod
    def config(cls) -> Config:
        """按启动参数读一份配置，用于 /api/meta、/api/health 和启动检查。"""
        return _run_config({}, cls.config_path, cls.default_impl)

    @classmethod
    def _nav_endpoint(cls) -> tuple[str, float]:
        """解析导航服务地址；任意无关 YAML 损坏时回落至环境变量/默认值，确保急停永不失效。"""
        try:
            cfg = cls.config()
            return cfg.endpoints.nav.rstrip("/"), cfg.timeout_s
        except Exception:
            try:
                settings = load_settings(cls.config_path or os.environ.get("COFFEE_CONFIG"))
                services = settings.get("services") if isinstance(settings, dict) else None
                return Endpoints.from_env(services).nav.rstrip("/"), 2.0
            except Exception:
                return Endpoints.from_env().nav.rstrip("/"), 2.0

    @classmethod
    def _camera_endpoint(cls) -> tuple[str, float]:
        """短时缓存相机地址，避免 30fps 画面代理每帧重读并解析全部 YAML。"""
        key = (
            cls.config_path,
            cls.default_impl,
            os.environ.get("COFFEE_CONFIG"),
            os.environ.get("COFFEE_CAMERA_URL"),
            os.environ.get("COFFEE_TIMEOUT_S"),
        )
        now = time.monotonic()
        cached = cls._camera_cfg_cache
        if cached and cached[0] == key and now - cached[1] < 5.0:
            return cached[2], cached[3]
        cfg = cls.config()
        endpoint = cfg.endpoints.camera.rstrip("/")
        timeout_s = min(cfg.timeout_s, 3.0)
        cls._camera_cfg_cache = (key, now, endpoint, timeout_s)
        return endpoint, timeout_s

    def _json(self, status: int, value: Any) -> None:
        """统一的 JSON 应答；带 no-store，避免浏览器缓存状态接口。"""
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            pass

    def do_GET(self) -> None:  # noqa: N802
        """只读接口：状态、元数据、健康检查、导航状态/场景、相机转发与控制台页。"""
        url = urlsplit(self.path)
        path = url.path
        if path == "/api/status":
            known = parse_qs(url.query).get("known_result", [None])[0]
            self._json(200, {"ok": True, **self.run_status(known)})
            return
        if path == "/api/queue":
            self._json(200, {"ok": True, **self.get_queue_manager().snapshot()})
            return
        if path == "/api/queue/resume_preview":
            qs = parse_qs(url.query)
            order_id = qs.get("order_id", [None])[0]
            mode = qs.get("mode", [None])[0]
            raw_step = qs.get("start_step_index", [None])[0]
            try:
                step_idx = int(raw_step) if raw_step not in (None, "") else None
                preview = self.get_queue_manager().resume_preview(
                    order_id=order_id, mode=mode, start_step_index=step_idx,
                )
            except KeyError as exc:
                self._json(404, {"ok": False, "error": str(exc.args[0] if exc.args else exc)})
                return
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
                return
            self._json(200, preview)
            return
        if path == "/api/meta":
            cfg = self.config()
            steps = set(cfg.workflow or (() if cfg.drinks else SKILLS))
            orders = set(cfg.recipes) if not cfg.drinks else set()
            drinks = []
            for drink_id, drink in cfg.drinks.items():
                drink_name = str(drink.get("name", drink_id))
                orders.add(drink_name)
                drinks.append({
                    "id": drink_id,
                    "name": drink_name,
                    "options": drink.get("options", {}),
                    "defaults": drink.get("defaults", {}),
                    "labels": drink.get("labels", {}),
                    "steps": [
                        {
                            "id": str(step.get("id", "")),
                            "station": str(step.get("station", "")),
                            "when": dict(step.get("when", {})) if isinstance(step.get("when"), dict) else {},
                            "instruction": str(step.get("instruction", "")),
                        }
                        for step in drink.get("steps", [])
                    ],
                })
                steps.update(str(step.get("id")) for step in drink.get("steps", []))
            self._json(200, {
                "steps": sorted(steps),
                "orders": sorted(x for x in orders if x),
                "drinks": drinks,
                "stations": cfg.stations,
                "runtime": {
                    "navigation_enabled": cfg.navigation_enabled,
                    "step_timeout_s": cfg.step_timeout_s,
                    "max_visual_polls_per_step": cfg.max_visual_polls_per_step,
                    "nav_timeout_s": cfg.nav_timeout_s,
                    "step_timeouts": cfg.step_timeouts,
                    "nav_timeouts": cfg.nav_timeouts,
                    "recovery_enabled": cfg.recovery_enabled,
                    "failure_detection_mode": cfg.failure_detection_mode,
                    "anomaly_llm_provider": cfg.anomaly_llm_provider or "auto",
                    "anomaly_llm_model": cfg.effective_anomaly_llm_model,
                    "anomaly_llm_image_mode": cfg.effective_anomaly_llm_image_mode,
                },
            })
            return
        if path == "/api/health":
            cfg = self.config()
            self._json(200, {
                "ok": True,
                "mode": cfg.impl,
                "implementations": {port: cfg.impl_for(port) for port in ("nav", "vla", "camera", "llm")},
                "navigation_enabled": cfg.navigation_enabled,
            })
            return
        if path == "/api/nav/status":
            nav_url, nav_timeout = self._nav_endpoint()
            nav = clients.NavRemote(nav_url, nav_timeout)
            timeout_s = min(nav_timeout, 2.0)
            st = nav.status(timeout_s=timeout_s)
            status_pose = st.meta.get("pose") if isinstance(st.meta.get("pose"), list) else []
            # 8002 /status 已携带实时位姿与站点；仅当兼容后端未返回位姿时才回退调用 /location，
            # 避免 4 Hz 轮询时多打一趟 SSH get_pose() 与 30 Hz 导航控制循环争抢锁。
            loc = (
                nav.current_location(timeout_s=timeout_s)
                if st.state != "error" and len(status_pose) < 3
                else None
            )
            ok = st.state != "error" and (loc is None or loc.ok)
            pose = list(loc.pose) if loc and loc.pose else list(status_pose)
            self._json(200, {
                "ok": ok,
                "url": nav_url,
                "state": st.state,
                "station": (loc.station if loc and loc.station else st.location),
                "pose": pose,
                "request_id": st.request_id,
                "dry_run": bool(st.meta.get("dry_run", False)),
                "origin_calibrated": bool(st.meta.get("origin_calibrated", False)),
                "speed": st.meta.get("speed") or {},
                "capabilities": list(st.meta.get("capabilities", [])),
                "error": st.error or (loc.error if loc and not loc.ok else None),
            })
            return
        if path == "/api/nav/scene":
            code, data = self._nav_proxy("GET", "/scene", timeout_s=2.0)
            self._json(code, data)
            return
        if path == "/api/camera/image.jpg":
            view = (parse_qs(url.query).get("camera", ["head"])[0] or "head").strip()
            if view not in {"head", "torso"}:
                self._json(400, {"ok": False, "error": "仅支持 head 或 torso 视角"})
                return
            camera_base, camera_timeout = self._camera_endpoint()
            upstream = f"{camera_base}/image.jpg?camera={view}"
            try:
                with clients.open_robot_url(upstream, timeout=camera_timeout) as resp:
                    raw = resp.read()
                    ctype = resp.headers.get("Content-Type", "image/jpeg")
                    frame_ts = resp.headers.get("X-Frame-Timestamp-Ms")
            except urllib.error.HTTPError as exc:
                try:
                    self._json(exc.code, {"ok": False, "camera": view, "error": f"camera_http_{exc.code}"})
                finally:
                    exc.close()
                return
            except (OSError, http.client.HTTPException, ValueError) as exc:
                self._json(503, {"ok": False, "camera": view, "error": f"相机暂不可用（{type(exc).__name__}）"})
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Camera-View", view)
                if frame_ts:
                    self.send_header("X-Frame-Timestamp-Ms", frame_ts)
                self.end_headers()
                self.wfile.write(raw)
            except ConnectionError:
                pass
            return
        if path in {"/", "/index.html"}:
            body = (WEB_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._json(404, {"error": "not_found"})

    def _nav_proxy(self, method: str, path: str, payload: dict[str, Any] | None = None,
                   *, timeout_s: float | None = None) -> tuple[int, dict[str, Any]]:
        """将网页导航控制请求薄转发至 services.nav.url，不泄露堆栈。"""
        nav_base, default_timeout = self._nav_endpoint()
        url = nav_base + path
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with clients.open_robot_url(req, timeout=timeout_s or default_timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8") or "{}")
                return resp.status, (parsed if isinstance(parsed, dict) else {"ok": True, "data": parsed})
        except urllib.error.HTTPError as exc:
            parsed = clients._read_http_error_json(exc)
            return exc.code, (parsed if parsed is not None else {"ok": False, "error": f"http_{exc.code}"})
        except (OSError, http.client.HTTPException, ValueError, TypeError) as exc:
            return 503, {"ok": False, "error": f"导航服务不可用（{type(exc).__name__}）"}

    @staticmethod
    def _nav_timeout(body: dict[str, Any], fallback_s: float) -> float:
        req_timeout = clients._finite_float(body.get("timeout_s"))
        return req_timeout if req_timeout is not None and req_timeout > 0 else fallback_s

    def _read_json(self, *, strict: bool = True) -> dict[str, Any]:
        """读取并解析 POST JSON 请求体；strict=False 时解析失败返回空字典。"""
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError) as exc:
            if not strict:
                return {}
            raise ValueError("Content-Length 无效") from exc
        if size < 0:
            if not strict:
                return {}
            raise ValueError("Content-Length 不能为负数")
        raw = self.rfile.read(size) if size > 0 else b""
        if not raw:
            return {}
        try:
            body = json.loads(raw)
        except ValueError:
            if not strict:
                return {}
            raise
        if not isinstance(body, dict):
            if not strict:
                return {}
            raise ValueError("请求体必须是 JSON 对象")
        return body

    @contextmanager
    def _locked_json(self, *, lock_error: str | None = None, strict: bool = True):
        """统一执行 run_lock 互斥与 JSON 解析；失败时自动写回 409/400 并产出 None。"""
        cls = type(self)
        locked = False
        if lock_error:
            locked = cls.run_lock.acquire(blocking=False)
            if not locked:
                self._json(409, {"ok": False, "error": lock_error})
                yield None
                return
        try:
            try:
                body = self._read_json(strict=strict)
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
                yield None
                return
            yield body
        finally:
            if locked:
                cls.run_lock.release()

    def _handle_nav_action(
        self,
        route_map: dict[str, str],
        *,
        default_action: str,
        strict: bool = True,
        empty_payload: bool = False,
        lock_error: str | None = None,
        timeout_s: float = 4.0,
    ) -> None:
        """统一处理 /api/nav/{origin,places,routes,zones} 的解析、锁互斥与薄转发。"""
        with self._locked_json(lock_error=lock_error, strict=strict) as body:
            if body is None:
                return
            action = str(body.get("action") or default_action).strip().lower()
            target = route_map.get(action)
            if not target:
                self._json(400, {"ok": False, "error": "不支持的 action"})
                return
            code, data = self._nav_proxy("POST", target, {} if empty_payload else body, timeout_s=timeout_s)
            self._json(code, data)

    def _handle_queue_post(self, path: str) -> None:
        """统一处理后台订单队列管理接口（入队、插队重排、补单置顶、清理、暂停与恢复）。"""
        qm = self.get_queue_manager()
        strict = path not in {"/api/queue/pause", "/api/queue/resume"}
        try:
            body = self._read_json(strict=strict)
        except ValueError as exc:
            self._json(400, {"ok": False, "error": str(exc)})
            return
        try:
            if path == "/api/queue/enqueue":
                est_raw = body.get("est_duration_s")
                est_s = int(est_raw) if est_raw is not None and not isinstance(est_raw, bool) else None
                created, snap = qm.enqueue(
                    order=str(body.get("order") or ""),
                    cups=body.get("cups", 1),
                    device_id=str(body.get("device_id") or ""),
                    source=str(body.get("source") or "admin"),
                    to_top=bool(body.get("to_top", False)),
                    split_cups=bool(body.get("split_cups", True)),
                    est_duration_s=est_s,
                    meta=body.get("meta") if isinstance(body.get("meta"), dict) else None,
                )
                self._json(202, {"ok": True, "created": created, "queue": snap})
                return
            if path == "/api/queue/reorder":
                if body.get("move_to_top"):
                    snap = qm.move_to_top(str(body["move_to_top"]))
                else:
                    snap = qm.reorder_pending(body.get("order_ids"))
                self._json(200, {"ok": True, "queue": snap})
                return
            if path == "/api/queue/requeue":
                oid = str(body.get("order_id") or "").strip()
                if not oid:
                    raise ValueError("缺少 order_id")
                to_top = bool(body.get("to_top", True))
                created, snap = qm.requeue_to_top(oid, to_top=to_top)
                self._json(200, {"ok": True, "created": created, "queue": snap})
                return
            if path == "/api/queue/cancel":
                clear_all = bool(body.get("clear_all", False))
                raw_ids = body.get("order_ids")
                if raw_ids is None and body.get("order_id"):
                    raw_ids = [body["order_id"]]
                if not clear_all and not isinstance(raw_ids, list):
                    raise ValueError("请指定要取消的 order_id / order_ids 或设置 clear_all=true")
                cancelled, snap = qm.cancel_pending(raw_ids if isinstance(raw_ids, list) else None, clear_all=clear_all)
                if cancelled > 0:
                    cls = type(self)
                    with cls.control_lock:
                        cur_run_id = cls.run_id if cls.active_stop_event is None else None
                    if cur_run_id:
                        run_order_id = str(cur_run_id).split(":", 1)[0]
                        order_row = qm.store.get_order(run_order_id)
                        if order_row is None or order_row.get("status") == "cancelled":
                            with cls.control_lock:
                                if cls.active_stop_event is None and cls.run_id == cur_run_id:
                                    cls.run_id = None
                                    cls.progress = None
                                    cls.result = None
                self._json(200, {"ok": True, "cancelled": cancelled, "queue": snap})
                return
            if path == "/api/queue/clear_history":
                clear_all = bool(body.get("clear_all", False))
                status_filter = body.get("status")
                raw_ids = body.get("order_ids")
                if raw_ids is None and body.get("order_id"):
                    raw_ids = [body["order_id"]]
                deleted, snap = qm.clear_history(
                    raw_ids if isinstance(raw_ids, list) else None,
                    status_filter=str(status_filter) if status_filter else None,
                    clear_all=clear_all,
                )
                # 清理历史若移除了当前点单页缓存的最近结束结果，同步清空 run_id/result 让点单页回到「等待订单」。
                if deleted > 0 or clear_all:
                    cls = type(self)
                    with cls.control_lock:
                        cur_run_id = cls.run_id if cls.active_stop_event is None else None
                    if cur_run_id:
                        run_order_id = str(cur_run_id).split(":", 1)[0]
                        if clear_all or qm.store.get_order(run_order_id) is None:
                            with cls.control_lock:
                                if cls.active_stop_event is None and cls.run_id == cur_run_id:
                                    cls.run_id = None
                                    cls.progress = None
                                    cls.result = None
                self._json(200, {"ok": True, "deleted": deleted, "queue": snap})
                return
            if path == "/api/queue/pause":
                snap = qm.pause(str(body.get("reason") or "manual_pause"))
                self._json(200, {"ok": True, "queue": snap})
                return
            if path == "/api/queue/resume":
                oid = str(body.get("order_id") or "").strip() or None
                mode = str(body.get("mode") or "").strip() or None
                raw_step = body.get("start_step_index")
                step_idx = int(raw_step) if raw_step not in (None, "") else None
                snap = qm.resume(order_id=oid, mode=mode, start_step_index=step_idx)
                self._json(200, {"ok": True, "queue": snap})
                return
            self._json(404, {"ok": False, "error": "not_found"})
        except KeyError as exc:
            self._json(404, {"ok": False, "error": str(exc.args[0] if exc.args else exc)})
        except (ValueError, TypeError) as exc:
            self._json(400, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        """/api/stop 请求停止，/api/nav/* 代理底盘控制与急停，/api/run 开始做单。"""
        cls = type(self)
        path = urlsplit(self.path).path
        if path == "/api/stop":
            # 兼容携带 {} 的客户端，消费请求体后再关闭 HTTP/1.0 连接。
            self._read_json(strict=False)
            with cls.control_lock:
                event = cls.active_stop_event
                if event is not None:
                    event.set()
                qm = cls.__dict__.get("queue_manager")
                status = {"ok": True, "running": event is not None,
                          "stopping": event is not None}
            if qm is not None:
                snap_now = qm.snapshot(history_limit=1)
                if event is not None or int(snap_now.get("total_active", 0)) > 0:
                    qm.pause("manual_stop")
                    status["paused"] = True
                else:
                    status["paused"] = bool(snap_now.get("paused", False))
            self._json(200, status)
            return
        if path.startswith("/api/queue/"):
            self._handle_queue_post(path)
            return
        if path == "/api/nav/cancel":
            # 急停通道永不等待 run_lock，也不受无关配置损坏影响，确保任何时刻第一时间刹停。
            body = self._read_json(strict=False)
            rid = str(body.get("request_id") or "")
            nav_url, nav_timeout = self._nav_endpoint()
            ok = clients.NavRemote(nav_url, nav_timeout).cancel(rid)
            self._json(200, {"ok": ok, "request_id": rid, "url": nav_url})
            return
        if path == "/api/nav/move_relative":
            with self._locked_json(lock_error="订单制作或底盘移动中，禁止同时操作", strict=True) as body:
                if body is None:
                    return
                try:
                    vals: dict[str, float] = {}
                    for key in ("forward_m", "left_m", "turn_deg"):
                        val = clients._finite_float(body.get(key, 0.0))
                        if val is None:
                            raise ValueError(f"{key} 必须是有效数字")
                        vals[key] = val
                    if not any(vals.values()):
                        raise ValueError("位移与转向不能全为 0")
                    cfg = self.config()
                    timeout_s = self._nav_timeout(body, max(cfg.nav_timeout_s, 30.0))
                except ValueError as exc:
                    self._json(400, {"ok": False, "error": str(exc)})
                    return
                res = clients.NavRemote(cfg.endpoints.nav, cfg.timeout_s).move_relative(NavRelativeMove(
                    step="web_manual",
                    forward_m=vals["forward_m"],
                    left_m=vals["left_m"],
                    turn_deg=vals["turn_deg"],
                    timeout_s=timeout_s,
                ))
                if res.ok:
                    code = 200
                elif res.meta.get("failure_case") == "service_busy":
                    code = 409
                elif (
                    str(res.error or "").startswith("transport:")
                    or int(res.meta.get("http_status") or 0) >= 500
                ):
                    code = 503
                else:
                    code = 400
                self._json(code, {
                    "ok": res.ok,
                    "request_id": res.request_id,
                    "station": res.station,
                    "pose": list(res.pose),
                    "delta": res.meta.get("delta", vals),
                    "latency_ms": round(res.latency_ms, 1),
                    "error": res.error,
                })
            return
        if path == "/api/nav/origin":
            self._handle_nav_action(
                {"set": "/origin/set", "reset": "/origin/reset"},
                default_action="set",
                strict=False,
                empty_payload=True,
                lock_error="订单制作中，禁止修改坐标系原点",
            )
            return
        if path == "/api/nav/speed":
            with self._locked_json(lock_error="订单制作中，禁止调节底盘速度", strict=True) as body:
                if body is None:
                    return
                code, data = self._nav_proxy("POST", "/speed", body, timeout_s=4.0)
                self._json(code, data)
            return
        if path == "/api/nav/places":
            self._handle_nav_action(
                {"save": "/places/save", "save_at": "/places/save-at", "rename": "/places/rename", "delete": "/places/delete"},
                default_action="save",
            )
            return
        if path == "/api/nav/routes":
            self._handle_nav_action({"save": "/routes/save", "delete": "/routes/delete"}, default_action="save")
            return
        if path == "/api/nav/zones":
            self._handle_nav_action({"save": "/zones/save", "delete": "/zones/delete"}, default_action="save")
            return
        if path == "/api/nav/go_to":
            with self._locked_json(lock_error="订单制作或底盘移动中，禁止同时移动底盘", strict=True) as body:
                if body is None:
                    return
                try:
                    default_nav_timeout = max(self.config().nav_timeout_s, 180.0)
                except Exception:
                    default_nav_timeout = 180.0
                timeout_s = self._nav_timeout(body, default_nav_timeout)
                req_id = str(body.get("request_id") or "").strip() or f"webnav-{uuid.uuid4().hex}"
                payload = {
                    **body,
                    "request_id": req_id,
                    "step": "web_manual",
                    "timeout_s": timeout_s,
                    "deadline_ms": 0,
                }
                code, data = self._nav_proxy("POST", "/go_to", payload, timeout_s=timeout_s + 5.0)
                if code == 503:
                    # 代理超时或连接中断时尽力向底盘补发取消，防止底盘在后台继续移动。
                    nav_url, _ = self._nav_endpoint()
                    clients.NavRemote(nav_url, 2.0).cancel(req_id)
                self._json(code, data)
            return
        if path != "/api/run":
            self._json(404, {"error": "not_found"})
            return
        # 同一 Agent 进程只接受一个运行请求，避免不同页面同时操作机器人。
        # 发布停止事件与占用运行锁同步，避免停止请求错过刚开始的运行。
        with cls.control_lock:
            accepted = cls.run_lock.acquire(blocking=False)
            if accepted:
                event = threading.Event()
                cls.active_stop_event = event
                cls.run_id = uuid.uuid4().hex
                cls.progress = cls.result = None
        if not accepted:
            self._json(409, {"ok": False, "error": "agent_busy"})
            return
        code, response = 400, {"ok": False, "error": "订单意外中断"}
        try:
            payload = self._read_json(strict=True)
            response = run_orders(
                payload, config_path=self.config_path, default_impl=self.default_impl,
                stop_event=event, on_progress=cls.publish, run_id=cls.run_id,
            )
            code = 200
        except Exception as exc:
            print(f"[agent] /api/run run_id={cls.run_id} {_exception_diagnostic(exc)}",
                  file=sys.stderr, flush=True)
            response["run_id"] = cls.run_id
            response["error"] = f"订单执行异常（{type(exc).__name__}），可凭运行编号 {cls.run_id} 查询服务日志。"
        finally:
            with cls.control_lock:
                cls.result = response
                cls.active_stop_event = None
                cls.run_lock.release()
        try:
            self._json(code, response)
        except ConnectionError:
            pass  # 运行中刷新会断开原请求，最终结果仍可从 /api/status 获取。

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """抑制 200 的高频相机画面轮询日志，避免刷满 agent.log。"""
        if str(self.path).startswith("/api/camera/image.jpg") and str(code) == "200":
            return
        super().log_request(code, size)

    def log_message(self, fmt: str, *args: object) -> None:
        """把访问日志前缀统一成 [agent]，方便和其它服务日志区分。"""
        print(f"[agent] {self.address_string()} - {fmt % args}")


def check_teleop(cfg: Config, *, prompt_key: bool = False) -> bool:
    """单桌遥操启动前只读检查，不发送订单或调用视觉模型。"""
    def read(base: str, path: str) -> dict:
        """读一个 JSON 接口；启动检查只读，不触发任何动作。"""
        with clients.open_robot_url(base.rstrip("/") + path, timeout=cfg.timeout_s) as response:
            return json.load(response)

    query_views = ",".join(cfg.camera_views or ("head",))
    frame_path = f"/frame?camera={query_views}"

    def head_frame() -> tuple[int, set[str]]:
        """取一帧相机图，校验 head 图像非空且格式正确；启用多视角时顺带汇报辅视角状态。"""
        body = read(cfg.endpoints.camera, frame_path)
        obs = body["observation"]
        images = obs["images"]
        if cfg.camera_views == ("head",) and set(images) != {"head"}:
            raise ValueError("没有收到单独的 head 帧")
        if "head" not in images:
            raise ValueError("没有收到 head 帧")
        header, encoded = images["head"].split(",", 1)
        if not header.startswith("data:image/") or not base64.b64decode(encoded, validate=True):
            raise ValueError("head 图像为空或格式无效")
        meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
        stamps = meta.get("timestamps_ms") if isinstance(meta.get("timestamps_ms"), dict) else {}
        head_ts = int(stamps.get("head") or obs["timestamp_ms"])
        return head_ts, set(images)

    problems = []
    if (any(cfg.impl_for(port) != "remote" for port in ("vla", "camera", "llm")) or
            "head" not in cfg.camera_views or not cfg.drinks):
        problems.append("请检查配置：VLA/相机/LLM 应为 remote、相机视图须包含 head，并有饮品配方。")
    if cfg.navigation_enabled and cfg.impl_for("nav") == "remote":
        try:
            nav_status = read(cfg.endpoints.nav, "/status")
            nav_state = str(nav_status.get("state", ""))
            if nav_state not in {"idle", "ready"}:
                problems.append(f"导航服务状态未就绪（{nav_state or 'unknown'}）；请确认底盘已停止。")
            else:
                print(f"导航服务: {nav_state}")
        except (OSError, ValueError, AttributeError) as exc:
            problems.append(f"导航 /status 不可用：{exc}")
    try:
        status = read(cfg.endpoints.vla, "/status")
        if status.get("state", status.get("status")) != "idle":
            problems.append("VLA stub 未报告 idle；请确认当前任务，不要重复下单。")
        else:
            print("VLA stub: idle")
    except (OSError, ValueError, AttributeError) as exc:
        problems.append(f"VLA /status 不可用：{exc}")
    try:
        first, _ = head_frame()
        time.sleep(0.5)
        second, seen_views = head_frame()
        if second <= first:
            problems.append("head 帧时间戳未更新；请检查相机数据流。")
        else:
            extra = [v for v in cfg.camera_views if v != "head"]
            if extra:
                ready_extra = [v for v in extra if v in seen_views]
                missing_extra = [v for v in extra if v not in seen_views]
                note = f"（辅视角就绪：{','.join(ready_extra) or '无'}" + (
                    f"，缺省将自动降级单 head：{','.join(missing_extra)}）" if missing_extra else "）"
                )
                print(f"相机: head 帧持续更新{note}")
            else:
                print("相机: head 帧持续更新")
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        problems.append(f"无法读取 head 帧 {cfg.endpoints.camera.rstrip('/')}{frame_path}：{exc}")

    key = cfg.llm_api_key.strip()
    if not key and prompt_key and not problems and sys.stdin.isatty():
        key = getpass.getpass("请输入视觉模型 API 密钥（仅本进程使用）：").strip()
        if key:
            os.environ["COFFEE_LLM_API_KEY"] = key
            cfg = replace(cfg, llm_api_key=key)
    if not key:
        problems.append("缺少视觉模型 API 密钥，请设置 COFFEE_LLM_API_KEY。")
    elif cfg.impl_for("llm") == "remote":
        try:
            clients.LlmRemote.from_config(cfg).close()
        except Exception as exc:
            problems.append(f"视觉模型客户端初始化或关闭失败：{_exception_diagnostic(exc)}")
        else:
            print(f"视觉模型 {cfg.llm_model} 客户端已初始化并关闭（启动检查未调用模型）")
    if cfg.failure_detection_mode != "off" and cfg.impl_for("llm") == "remote":
        anom_key = cfg.effective_anomaly_llm_api_key.strip()
        if not anom_key:
            problems.append("通道 2 异常检测已开启，但缺少 anomaly_llm.api_key（或 COFFEE_ANOMALY_LLM_API_KEY）。")
        else:
            try:
                anom_client = clients.AnomalyLlmRemote.from_config(cfg)
                anom_provider = anom_client.provider
                anom_model = anom_client.model
                anom_image_mode = anom_client.image_mode
                anom_client.close()
            except Exception as exc:
                problems.append(f"通道 2 异常模型客户端初始化或关闭失败：{_exception_diagnostic(exc)}")
            else:
                print(
                    f"通道 2 异常模型 {anom_provider}/{anom_model}（图模式：{anom_image_mode}）"
                    f"客户端已初始化并关闭（模式：{cfg.failure_detection_mode}）"
                )
    for problem in problems:
        print(problem, file=sys.stderr)
    return not problems


def _exit_if_idle(signum, frame) -> None:
    """收到 SIGUSR1 时优雅退出；仍有订单在跑就先不退出。

    用运行锁判断"是否空闲"，保证不会在一杯做到一半时把进程杀掉。
    """
    # 与 /api/run 共用锁。仍有订单时忽略停机请求，空闲时先封住入口再退出。
    if Handler.run_lock.acquire(blocking=False):
        raise SystemExit(0)


def main() -> None:
    """网页模式入口：可选先跑启动检查，再拉起 HTTP 服务。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m starbucks_agent.app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default=None, help="YAML 配置文件路径")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="检查单桌遥操配置、VLA、head 相机和本地视觉模型客户端")
    mode.add_argument("--teleop", action="store_true", help="通过单桌遥操检查后启动网页")
    ap.add_argument("--impl", choices=("mock", "remote"), default=None,
                    help="覆盖所有端口实现")
    args = ap.parse_args()
    Handler.config_path = args.config
    Handler.default_impl = args.impl
    if args.check or args.teleop:
        if not check_teleop(Handler.config(), prompt_key=args.teleop):
            raise SystemExit(1)
        if args.check:
            return
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    configure_vision_log()
    Handler.init_queue_manager()
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _exit_if_idle)
    print(f"Agent UI: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        Handler.shutdown_queue_manager()
        server.server_close()


def _print_cup(summary: dict) -> None:
    """把一杯的步骤账本打成人能看的表格。"""
    print(f"\n=== cup {summary['cup']}  ({summary['order']}) ===")
    print(f"{'step':<16} {'station':<16} {'verdict':<9} {'try':>4} {'ms':>9}  degraded")
    for s in summary["steps"]:
        deg = ",".join(s["degraded"]) or "-"
        print(f"{s['step']:<16} {s['station']:<16} {s['verdict']:<9} "
              f"{s['attempts']:>4} {s['elapsed_s'] * 1000:>9.0f}  {deg}")
    tail = "OK" if summary["ok"] else f"ABORT ({summary['abort_reason']})"
    calls = " ".join(f"{k}={v}" for k, v in summary["calls"].items())
    print(f"-- {tail}  total={summary['elapsed_s']:.2f}s  {calls}")


def cli_main(argv: list[str] | None = None) -> int:
    """命令行入口：跑完返回退出码，0 表示这一批全部成功。

    Ctrl+C 不直接中断执行，而是设置 stop_event，
    让 engine 有机会取消远端会话、写完账本再退出。
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(prog="starbucks_agent")
    ap.add_argument("--cups", type=int, default=1, help="连续做几杯，范围 1–20")
    ap.add_argument("--order", default="拿铁", help="订单文本，用于识别饮品和规格")
    ap.add_argument("--inject", action="append", default=[],
                    metavar="STEP:PORT:OUTCOME[:N]",
                    help="注入故障，如 prepare_cup:vla:fail:1")
    ap.add_argument("--impl", choices=("mock", "remote"), default=None,
                    help="mock | remote（默认读配置）")
    ap.add_argument("--nav-impl", choices=("mock", "remote"), default=None,
                    help="单独覆盖导航端口实现（mock | remote）")
    ap.add_argument("--config", default=None, help="YAML 配置文件路径")
    ap.add_argument("--latency", type=float, default=None, help="mock 模拟延迟 ms")
    ap.add_argument("--step-timeout", type=float, default=None, help="未配置单步等待时间时的兜底秒数")
    ap.add_argument("--nav-timeout", type=float, default=None, help="未配置单步导航时间时的兜底秒数")
    ap.add_argument("--memory", default="runs/memory.json", help="跨杯经验文件")
    ap.add_argument("--out", default="runs", help="账本输出目录")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args(argv)
    configure_vision_log()

    payload = {"order": args.order, "cups": args.cups, "inject": args.inject}
    for key, value in (("impl", args.impl), ("nav_impl", args.nav_impl),
                       ("latency_ms", args.latency),
                       ("step_timeout_s", args.step_timeout), ("nav_timeout_s", args.nav_timeout)):
        if value is not None:
            payload[key] = value
    stop_event = threading.Event()

    def request_stop(signum, frame) -> None:
        """Ctrl+C 只置停止标志，真正的清理交给 engine 做完当前会话。"""
        if not stop_event.is_set():
            print("\n正在停止 Agent 流程；遥操机器人的停止请在机器人侧操作。", file=sys.stderr)
        stop_event.set()

    # 由执行器完成当前会话清理与结果记录，不让 Ctrl+C 直接跳出执行循环。
    main_thread = threading.current_thread() is threading.main_thread()
    previous_handler = signal.signal(signal.SIGINT, request_stop) if main_thread else None
    try:
        result = run_orders(payload, config_path=args.config,
                            memory_path=args.memory, output_dir=args.out,
                            stop_event=stop_event)
    finally:
        if main_thread:
            signal.signal(signal.SIGINT, previous_handler)
    all_summaries = result["summaries"]
    if args.json:
        print(json.dumps(all_summaries, indent=2, ensure_ascii=False))
    else:
        for summary in all_summaries:
            _print_cup(summary)
        ok = sum(1 for s in all_summaries if s["ok"])
        print(f"\n{ok}/{len(all_summaries)} cups ok"
              + (f"  (fault injections left: {result['faults_remaining']})" if result["faults_remaining"] else ""))
    return 0 if result["ok"] else 1

if __name__ == "__main__":
    main()
