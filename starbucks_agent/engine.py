"""按计划执行步骤，处理导航、视觉验收、恢复和杯次记录。"""

from __future__ import annotations

import base64
import io
import json
import logging
import queue
import threading
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from dataclasses import asdict, replace
from typing import Any, Callable

from PIL import Image

from .anomaly import AnomalyDecision, FailureTracker, resolve_step_anomaly_cases
from .state import (
    MAX_AUXILIARY_FRAMES, Ctx, NavGoal, NavResult, Observation, Runtime,
    StepOutcome, StepRecord, TaskState, Verdict,
)
from .plan import SKILLS, Skill, resolve_recipe, render_instruction


_VISION_LOG = logging.getLogger("starbucks_agent.vision")
_VISION_RESULTS = {"completed": "完成", "candidate": "候选完成", "incomplete": "未完成",
                   "camera_unavailable": "相机无图", "verifier_error": "识别异常"}
_ANOMALY_STATES = {"watching": "正常", "suspect": "疑似防抖中", "confirmed": "确认失败",
                   "shadow_confirmed": "影子确认(未中断)", "error": "检测异常"}
MAX_HISTORY_BUFFER = 60


def _label_for_stamp(stamp: int, base_stamp: int) -> str:
    """用帧自身的时间戳算相对秒数，不依赖本机时钟，也便于测试。"""
    if not base_stamp:
        return "PAST 0s"
    return f"PAST {max(0, round((stamp - base_stamp) / 1000))}s"


def _shrink_history_image(data: str) -> str:
    """历史缓存帧在入队时预缩至 400x225 缩略图，避免长步骤占内存并加速后续拼图。"""
    if not isinstance(data, str) or len(data) <= 24_000 or not data.startswith("data:image/"):
        return data
    try:
        raw = base64.b64decode(data.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((400, 225))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=76)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return data


def _prepare_hires_history_image(data: str, max_w: int = 1200) -> str:
    """通道 2 独立高清多图模式的历史帧预处理：保留清晰度（最长宽 1200px），避免缩略图失真。"""
    if not isinstance(data, str) or not data.startswith("data:image/"):
        return data
    try:
        raw = base64.b64decode(data.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            if img.width <= max_w:
                return data
            rgb = img.convert("RGB")
            resized = rgb.resize((max_w, max(1, round(rgb.height * max_w / rgb.width))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=80)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return data


def _append_history(buffer: list[tuple[int, str]], stamp: int, image: str,
                    max_items: int = MAX_HISTORY_BUFFER, *, hires: bool = False) -> None:
    """追加历史帧并做有界抽稀，保证单步内存恒定且始终保留起点与最近状态。"""
    if not image:
        return
    if buffer and stamp and buffer[-1][0] >= stamp:
        return
    processed = _prepare_hires_history_image(image) if hires else _shrink_history_image(image)
    buffer.append((stamp, processed))
    if len(buffer) > max_items:
        # 始终保留首帧（PAST 0s）和尾帧（最新一帧），中间隔一抽一，覆盖全时间跨度。
        buffer[:] = [buffer[0], *buffer[1:-1:2], buffer[-1]]


def _wait_sample_offsets(grace: float, interval_s: float) -> list[float]:
    """计算预留等待期内本地抽帧的相对秒数列表。"""
    if grace <= 0:
        return []
    if interval_s <= 0 or grace <= 0.2:
        return [grace * 0.5, grace * 0.75]
    interval = max(0.5, interval_s)
    if grace / interval > 32:
        interval = grace / 32.0
    cutoff = grace - min(0.5, interval * 0.4)
    offsets: list[float] = []
    t = interval
    while t < cutoff:
        offsets.append(t)
        t += interval
    if len(offsets) < 2:
        return [grace * 0.5, grace * 0.75]
    return offsets


def select_history_frames(buffer: list[tuple[int, str]], slots: int,
                          base_stamp: int) -> list[tuple[str, str]]:
    """从整步缓存中动态挑选最多 slots 张历史帧：固定保首尾，中间按时间戳均匀覆盖。"""
    if slots <= 0 or not buffer:
        return []
    if len(buffer) <= slots:
        return [(_label_for_stamp(ts, base_stamp), img) for ts, img in buffer]
    if slots == 1:
        return [(_label_for_stamp(buffer[0][0], base_stamp), buffer[0][1])]

    chosen = {0, len(buffer) - 1}
    t0, t_last = buffer[0][0], buffer[-1][0]
    interior = list(range(1, len(buffer) - 1))
    for k in range(1, slots - 1):
        if t_last > t0:
            target = t0 + (t_last - t0) * k / (slots - 1)
            best = min(
                (idx for idx in interior if idx not in chosen),
                key=lambda idx: abs(buffer[idx][0] - target),
            )
        else:
            target_idx = (len(buffer) - 1) * k / (slots - 1)
            best = min(
                (idx for idx in interior if idx not in chosen),
                key=lambda idx: abs(idx - target_idx),
            )
        chosen.add(best)
    return [(_label_for_stamp(buffer[idx][0], base_stamp), buffer[idx][1]) for idx in sorted(chosen)]


def configure_vision_log(path: Path = Path("runs/services/vision.log")) -> None:
    """每轮验收写一行，保留当前文件及三份轮转日志。"""
    if _VISION_LOG.handlers:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    except OSError as exc:
        logging.getLogger(__name__).warning("无法写入视觉日志 %s：%s", path, exc)
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S%z"))
    _VISION_LOG.addHandler(handler)
    _VISION_LOG.setLevel(logging.INFO)
    _VISION_LOG.propagate = False


class Orchestrator:
    """把一份「步骤计划」推进成一整杯咖啡。

    它只依赖 state.py 里的端口接口（VLA / 相机 / 导航 / LLM），
    不知道对端是 mock 还是真服务——具体装配在 app.py 里完成。
    所以从遥操 stub 切到真 VLA 时，这个文件不需要改。
    """

    def __init__(self, rt: Runtime, on_progress: Callable[[dict], None] | None = None,
                 *, run_id: str | None = None) -> None:
        """rt 是运行期依赖集合；on_progress 用来把进度推给网页；run_id 用于日志串联。"""
        self.rt = rt
        self.on_progress = on_progress
        self.run_id = run_id or uuid.uuid4().hex

    def _cancel_request(self, port: str, request_id: str) -> bool:
        """尽力取消远端会话；服务不可用或没实现取消时返回 False，由调用方决定下一步。"""
        if not request_id:
            return False
        try:
            return bool(getattr(self.rt, port).cancel(request_id))
        except Exception:
            return False

    def _cancel_active(self, ctx: Ctx) -> bool:
        """取消 ctx 上登记的那个活动请求，并立即清空登记。

        先清空再取消是刻意的：即使取消失败，也不会让迟到响应被误认成当前步骤。
        """
        port, request_id = ctx.active_port, ctx.active_request_id
        ctx.active_request_id = ""
        ctx.active_port = ""
        return self._cancel_request(port, request_id)

    def _trigger_nav_estop(self, ctx: Ctx, *, reason: str = "") -> bool:
        """通道 2 确认严重异常时触发底盘导航急停（POST /cancel），尽力刹停且绝不抛异常。"""
        if not self.rt.cfg.navigation_enabled:
            return False
        nav_req_id = ctx.active_request_id if ctx.active_port == "nav" else ""
        try:
            ok = bool(self.rt.nav.cancel(nav_req_id))
        except Exception:
            ok = False
        _VISION_LOG.warning(
            "订单=%s 杯=%s 步骤=%s 已触发底盘导航急停 ok=%s 原因=%s",
            self.run_id, ctx.cup_id, ctx.current_step, ok, reason or "-",
        )
        return ok

    def _wait_for_call(self, call: Callable[[], Any], timeout_s: float) -> tuple[str, Any]:
        """限时等待一次服务调用；超时线程的迟到结果不再读取。"""
        if self.rt.stop_event.is_set():
            return "stopped", None
        results: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
            """在后台线程里执行这次调用，结果或异常都塞进队列。"""
            try:
                results.put(("result", call()))
            except BaseException as exc:
                results.put(("error", exc))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        deadline = time.monotonic() + max(0.001, timeout_s)
        while thread.is_alive():
            if self.rt.stop_event.is_set():
                return "stopped", None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", None
            thread.join(timeout=min(0.05, remaining))
        return results.get_nowait()

    def _visual_frame(self, skill: Skill, after_ms: int = 0, *,
                      budget_s: float | None = None) -> Observation:
        """在一次取帧预算内等时间戳更新，冻结的画面按无图处理。"""
        budget = self.rt.cfg.timeout_s if budget_s is None else min(self.rt.cfg.timeout_s, max(0.001, budget_s))
        deadline = time.monotonic() + budget
        while not self.rt.stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                frame = self.rt.camera.frame(skill.name, timeout_s=remaining)
            except Exception:
                break
            if (not after_ms or not frame.timestamp_ms or frame.timestamp_ms > after_ms
                    or not any(frame.images.values())):
                return frame
            self.rt.stop_event.wait(min(0.1, max(0, deadline - time.monotonic())))
        return Observation(step=skill.name, source="unavailable")

    def _execute_skill_with_watchdog(self, skill: Skill, ctx: Ctx) -> StepOutcome:
        """限时等待 VLA 接收指令，超时取消当前请求。"""
        before = None
        if ctx.visual_history and self.rt.cfg.impl_for("vla") == "remote":
            before = self._visual_frame(skill)
        started = time.perf_counter()
        kind, value = self._wait_for_call(lambda: skill.execute(ctx, self.rt), self.rt.cfg.timeout_s)
        if kind == "result" and isinstance(value, StepOutcome):
            if before and before.images.get("head"):
                value.meta["_before"] = before
            value.meta.setdefault("elapsed_s", round(time.perf_counter() - started, 4))
            return value
        request_id = ctx.active_request_id
        self._cancel_active(ctx)
        error = ("manual_stop" if kind == "stopped" else "request_timeout"
                 if kind == "timeout" else f"skill_exception:{type(value).__name__}")
        return StepOutcome(
            ok=False, error=error, request_id=request_id, observation=ctx.observation,
            meta={"failure_case": "timeout" if kind == "timeout" else "default_failure",
                  "timeout_s": self.rt.cfg.timeout_s},
        )

    def _vla_preflight(self, skill: Skill, ctx: Ctx) -> StepOutcome | None:
        """检查 VLA 是否可接收当前 instruction。"""
        if skill.name == "accept_order":
            return None
        status = self.rt.vla.status(timeout_s=max(min(self.rt.cfg.timeout_s, 1.0), 0.001))
        if status.state in {"idle", "ready"}:
            return None
        return StepOutcome(
            ok=False,
            error=status.error or "vla_busy",
            observation=ctx.observation,
            request_id=status.request_id,
            meta={"failure_case": "service_busy"},
        )

    @staticmethod
    def _classify_error_case(error: str | None) -> str | None:
        """按错误文本归类已知故障类型；安全类冲突与取消绝不归为可自动重试的 timeout。"""
        err = str(error or "").lower()
        if "chassis_topic_conflict" in err:
            return "chassis_topic_conflict"
        if "tracking_error_exceeded" in err:
            return "tracking_error_exceeded"
        if "manual_stop" in err or "cancel" in err:
            return "cancelled"
        if "timeout" in err or "transport" in err:
            return "timeout"
        if "busy" in err or "not_ready" in err:
            return "service_busy"
        return None

    @classmethod
    def _nav_failure_case(cls, result: NavResult) -> str:
        """把导航失败归成几类，供恢复策略按 case 查候选动作。"""
        explicit = result.meta.get("failure_case")
        if explicit:
            return str(explicit)
        return cls._classify_error_case(result.error) or "nav_failure"

    def _refresh_diagnostic_observation(self, skill: Skill, ctx: Ctx, outcome: StepOutcome) -> None:
        """为异常诊断读取最新相机帧。"""
        if not self.rt.cfg.recovery_enabled:
            return
        try:
            fresh = self.rt.camera.frame(
                skill.name,
                timeout_s=max(min(ctx.step_timeout_s, 1.0), 0.001),
            )
        except Exception:
            return
        if fresh.source != "unavailable":
            ctx.observation = fresh
            outcome.observation = fresh

    def _needs_visual_monitor(self, skill: Skill, outcome: StepOutcome, verdict: Verdict) -> bool:
        """VLA 只负责执行、没有完成信号时，转入持续视觉验收。"""
        if skill.name == "accept_order" or not outcome.ok:
            return False
        # 远程执行始终由视觉 API 验收，与 VLA 自报状态、measure、响应 ID 无关。
        if self.rt.cfg.impl_for("vla") == "remote":
            return True
        # 离线故障注入可直接走恢复逻辑；remote 始终需要视觉确认。
        if self.rt.cfg.recovery_enabled:
            return False
        return verdict is Verdict.UNKNOWN or "measure" not in outcome.meta

    def _stop_step(self, ctx: Ctx, outcome: StepOutcome) -> Verdict:
        """人工停止的统一出口：取消会话、记账、让整杯中止。"""
        self._cancel_active(ctx)
        outcome.error = "manual_stop"
        self._abort(ctx, "manual_stop")
        return Verdict.UNKNOWN

    def _finish_vla_session(self, ctx: Ctx, outcome: StepOutcome) -> bool:
        """结束当前指令会话，取消暂时失败时重试，人工停止时返回 False。"""
        # 自定义计划中的零冰量步骤可能本地跳过，并未创建 VLA 会话。
        request_id = outcome.request_id or ctx.active_request_id
        if not request_id:
            return True
        retries = 0
        while not self.rt.stop_event.is_set():
            if self._cancel_request("vla", request_id):
                ctx.active_request_id = ""
                ctx.active_port = ""
                return True
            retries += 1
            if retries == 1:
                ctx.report("finishing")
            if retries == 1 or retries % 5 == 0:
                _VISION_LOG.warning(
                    "订单=%s 杯=%s 步骤=%s 结束VLA会话重试=%d request_id=%s",
                    self.run_id, ctx.cup_id, ctx.current_step, retries, request_id,
                )
            self.rt.stop_event.wait(0.2)  # 仅取消失败时退避，避免重复请求压垮服务。
        return False

    def _monitor_visual_completion(self, skill: Skill, ctx: Ctx,
                                   outcome: StepOutcome) -> Verdict:
        """预留时间结束后持续验收（通道 1），同时按配置运行独立失败检测（通道 2）。"""
        elapsed = float(outcome.meta.get("elapsed_s", 0.0) or 0.0)
        grace = max(0.0, ctx.step_timeout_s - elapsed)
        started_wait = time.monotonic()
        deadline = started_wait + grace
        cfg = self.rt.cfg
        ctx.report("waiting")
        _VISION_LOG.info(
            "订单=%s 杯=%s 步骤=%s 预留开始=%.1fs VLA耗时=%.3fs 首次验收将在预留结束后发起",
            self.run_id, ctx.cup_id, skill.name, grace, elapsed,
        )
        # 动态有界历史缓存：保留起点（PAST 0s）及整个执行过程，每次送审按时间均匀抽取最多 6 帧。
        history_buffer: list[tuple[int, str]] = []
        anom_history_buffer: list[tuple[int, str]] = []
        before = outcome.meta.get("_before")
        last_stamp = before.timestamp_ms if before else 0
        base_stamp = last_stamp

        # 通道 2（独立异常检测 + 防抖器）：仅桌面操作步且启用 shadow/active 模式时激活。
        anom_mode = cfg.failure_detection_mode if skill.name not in {"accept_order", "navigate_to"} else "off"
        tracker: FailureTracker | None = None
        anom_cases_prompt: dict[str, str] = {}
        anom_use_hires = False
        if anom_mode in {"shadow", "active"} and self.rt.anomaly_llm is not None:
            step_spec_cfg = {"failure_cases": ctx.failure_cases} if ctx.failure_cases is not None else {}
            resolved_cases = resolve_step_anomaly_cases(
                step_spec_cfg, cfg.recovery, default_cases=cfg.default_failure_cases,
            )
            if resolved_cases:
                tracker = FailureTracker(resolved_cases)
                anom_cases_prompt = {cid: spec.detect_hint for cid, spec in resolved_cases.items()}
                anom_image_mode = str(getattr(self.rt.anomaly_llm, "image_mode", "montage") or "montage")
                anom_model_name = str(getattr(self.rt.anomaly_llm, "model", "") or cfg.effective_anomaly_llm_model)
                anom_use_hires = anom_image_mode == "separate"
                _VISION_LOG.info(
                    "订单=%s 杯=%s 步骤=%s 通道2异常检测已启用 模式=%s 模型=%s 图模式=%s 监控项=%s 巡检间隔=%.1fs",
                    self.run_id, ctx.cup_id, skill.name, anom_mode,
                    anom_model_name, anom_image_mode,
                    ",".join(resolved_cases), cfg.anomaly_poll_interval_s,
                )

        def _record_history(stamp: int, head_img: str) -> None:
            _append_history(history_buffer, stamp, head_img)
            if anom_use_hires:
                _append_history(anom_history_buffer, stamp, head_img, hires=True)

        poll_index = 0
        max_polls = cfg.max_visual_polls_per_step
        last_poll = None
        completed_streak = 0
        last_completed_stamp = 0
        history_slots = MAX_AUXILIARY_FRAMES - (1 if ctx.success_example else 0)
        llm_budget = max(cfg.effective_llm_timeout_s + 2.0, 5.0)
        anom_budget = max(cfg.effective_anomaly_llm_timeout_s + 2.0, 5.0)
        anom_polls = 0
        last_anom_check_t = 0.0
        last_anom_state = ""
        last_anom_case = ""
        last_anom_streak = 0
        last_anom_required = 0
        last_anom_reason = ""
        last_anom_ms: float | None = None
        suspect_history_snapshot: list[tuple[str, str]] | None = None
        last_anom_history: list[tuple[str, str]] = []

        def _report(phase: str) -> None:
            lat_list = outcome.meta.get("completion_latency_ms") or []
            ctx.report(
                phase, poll_index, last_poll,
                confirm_streak=completed_streak,
                confirm_required=ctx.completion_confirmations,
                last_vision_ms=(lat_list[-1] if lat_list else None),
                vision_reason=str(outcome.meta.get("vision_reason") or ""),
                anomaly_state=last_anom_state,
                anomaly_case=last_anom_case,
                anomaly_streak=last_anom_streak,
                anomaly_required=last_anom_required,
                anomaly_reason=last_anom_reason,
                anomaly_ms=last_anom_ms,
                anomaly_polls=anom_polls,
            )

        def _build_observation_dict(frame_obj: Observation) -> dict[str, Any]:
            obs_dict = asdict(frame_obj)
            if ctx.visual_history:
                head_img = frame_obj.images.get("head")
                if head_img:
                    extra_views = {k: v for k, v in frame_obj.images.items() if k != "head" and v}
                    obs_dict["images"] = {"head": head_img, **extra_views}
                else:
                    obs_dict["images"] = {}
            return obs_dict

        def _build_anomaly_payload(frame_obj: Observation, next_anom_poll: int) -> dict[str, Any]:
            nonlocal last_anom_history
            if not ctx.visual_history:
                anom_history: list[tuple[str, str]] = []
            elif suspect_history_snapshot is not None:
                # 疑似防抖复核期间锁定触发第 1 次异常时的 PAST 对照帧，
                # 避免掉出桌面后的空手帧把“手握杯子/桌上原本有杯”的证据帧挤出拼图。
                anom_history = list(suspect_history_snapshot)
            else:
                source_buf = anom_history_buffer if anom_use_hires else history_buffer
                anom_history = select_history_frames(source_buf, 3, base_stamp)
            last_anom_history = anom_history
            return {
                "run_id": self.run_id,
                "cup": ctx.cup_id,
                "step": skill.name,
                "instruction": ctx.current_instruction or skill.name,
                "poll_index": next_anom_poll,
                "elapsed_s": max(0.0, time.monotonic() - started_wait + elapsed),
                "cases": dict(anom_cases_prompt),
                "observation": _build_observation_dict(frame_obj),
                "history": anom_history,
            }

        def _apply_anomaly_result(
            frame_obj: Observation,
            call_kind: str,
            call_val: Any,
            elapsed_ms: float,
            phase_for_report: str,
        ) -> AnomalyDecision | None:
            nonlocal last_anom_state, last_anom_case, last_anom_streak, last_anom_required
            nonlocal last_anom_reason, last_anom_ms, suspect_history_snapshot
            if tracker is None:
                return None
            if call_kind == "stopped":
                return None
            if call_kind == "timeout":
                raw = {"anomaly": "none", "error": True, "reason": "anomaly_error:TimeoutError"}
            elif call_kind == "error":
                raw = {"anomaly": "none", "error": True, "reason": f"anomaly_error:{type(call_val).__name__}"}
            else:
                raw = dict(call_val or {})

            is_err = bool(raw.get("error"))
            raw_anom = str(raw.get("anomaly") or "none").strip()
            raw_reason = str(raw.get("reason") or "").strip()
            step_elapsed_s = max(0.0, time.monotonic() - started_wait + elapsed)
            decision = tracker.observe(
                raw_anom,
                reason=raw_reason,
                timestamp_ms=frame_obj.timestamp_ms,
                elapsed_s=step_elapsed_s,
                is_error=is_err,
            )
            last_anom_ms = elapsed_ms
            outcome.meta["anomaly_polls"] = anom_polls
            outcome.meta.setdefault("anomaly_latency_ms", []).append(round(elapsed_ms, 3))
            if is_err:
                last_anom_state = "error"
                last_anom_reason = raw_reason
            elif decision.confirmed:
                suspect_history_snapshot = None
                last_anom_state = "confirmed" if anom_mode == "active" else "shadow_confirmed"
                last_anom_case = decision.case_id
                last_anom_streak = decision.streak
                last_anom_required = decision.required
                last_anom_reason = decision.reason
            elif decision.suspect:
                if suspect_history_snapshot is None and last_anom_history:
                    suspect_history_snapshot = list(last_anom_history)
                last_anom_state = "suspect"
                last_anom_case = decision.case_id
                last_anom_streak = decision.streak
                last_anom_required = decision.required
                last_anom_reason = decision.reason
            else:
                suspect_history_snapshot = None
                last_anom_state = "watching"
                last_anom_case = ""
                last_anom_streak = 0
                last_anom_required = 0
                last_anom_reason = decision.reason

            outcome.meta["anomaly_state"] = last_anom_state
            outcome.meta["anomaly_case"] = last_anom_case
            outcome.meta["anomaly_streak"] = last_anom_streak
            outcome.meta["anomaly_required"] = last_anom_required
            outcome.meta["anomaly_reason"] = last_anom_reason

            _VISION_LOG.info(
                "订单=%s 杯=%s 步骤=%s 通道2异常检测 轮次=%d 模式=%s 原始=%s 防抖=%d/%d 状态=%s 耗时=%.0fms%s",
                self.run_id, ctx.cup_id, skill.name, anom_polls, anom_mode,
                decision.raw_anomaly, decision.streak, decision.required,
                _ANOMALY_STATES.get(last_anom_state, last_anom_state),
                elapsed_ms,
                f" 原因={decision.reason}" if decision.reason else "",
            )
            _report(phase_for_report)
            return decision

        def _check_anomaly_sync(frame_obj: Observation, phase_for_report: str) -> AnomalyDecision | None:
            nonlocal anom_polls, last_anom_check_t
            if tracker is None or self.rt.anomaly_llm is None:
                return None
            anom_polls += 1
            last_anom_check_t = time.monotonic()
            anom_payload = _build_anomaly_payload(frame_obj, anom_polls)
            t_start = time.perf_counter()
            call_kind, call_val = self._wait_for_call(
                lambda p=anom_payload: self.rt.anomaly_llm.detect_anomaly(p), anom_budget,
            )
            return _apply_anomaly_result(
                frame_obj, call_kind, call_val,
                (time.perf_counter() - t_start) * 1000.0,
                phase_for_report,
            )

        def _handle_confirmed_anomaly(decision: AnomalyDecision) -> Verdict:
            """通道 2 确认严重异常：立刻停止成功验收、取消 VLA 会话、触发导航急停，交由 recovery.yaml 处理。"""
            if not self._finish_vla_session(ctx, outcome) or self.rt.stop_event.is_set():
                return self._stop_step(ctx, outcome)
            spec = tracker.cases.get(decision.case_id) if tracker else None
            estop_ok = False
            if spec is None or spec.estop_nav:
                estop_ok = self._trigger_nav_estop(ctx, reason=f"visual_anomaly:{decision.case_id}")
            outcome.meta["failure_case"] = decision.case_id
            outcome.meta["anomaly_confirmed"] = True
            outcome.meta["anomaly_reason"] = decision.reason
            outcome.meta["anomaly_human_hint"] = decision.human_hint
            outcome.meta["anomaly_hits"] = decision.streak
            outcome.meta["anomaly_required"] = decision.required
            outcome.meta["estop_triggered"] = estop_ok
            detail = f"异常确认={decision.case_id}({decision.streak}/{decision.required})"
            if decision.reason:
                detail += f" 原因={decision.reason}"
            outcome.meta["vision_reason"] = detail
            outcome.error = f"visual_anomaly:{decision.case_id}"
            _VISION_LOG.warning(
                "订单=%s 杯=%s 步骤=%s 通道2确认严重异常=%s(%d/%d) 导航急停=%s 停止成功验收并交由recovery处理",
                self.run_id, ctx.cup_id, skill.name, decision.case_id,
                decision.streak, decision.required, estop_ok,
            )
            return Verdict.FAIL

        if before and before.images.get("head"):
            _record_history(before.timestamp_ms, before.images["head"])
        if ctx.visual_history:
            # 预留时间内在本地按间隔缓存低分辨率历史帧，不提前请求通道 1 成功验收；
            # 若开启了通道 2 预留期异常巡检，则在抽帧同时低频检测掉杯/翻倒，疑似后加速连续确认。
            for offset in _wait_sample_offsets(grace, cfg.history_sample_interval_s):
                if self.rt.stop_event.wait(max(0.0, started_wait + offset - time.monotonic())):
                    return self._stop_step(ctx, outcome)
                if time.monotonic() >= deadline:
                    break
                sample = self._visual_frame(skill, budget_s=max(0.05, deadline - time.monotonic()))
                sample_head = sample.images.get("head")
                if sample_head and (not last_stamp or sample.timestamp_ms > last_stamp):
                    if not base_stamp:
                        base_stamp = sample.timestamp_ms
                    if (
                        tracker is not None
                        and cfg.anomaly_watch_during_wait
                        and (last_anom_check_t == 0.0 or time.monotonic() - last_anom_check_t >= cfg.anomaly_poll_interval_s)
                    ):
                        decision = _check_anomaly_sync(sample, "waiting")
                        if self.rt.stop_event.is_set():
                            return self._stop_step(ctx, outcome)
                        _record_history(sample.timestamp_ms, sample_head)
                        last_stamp = sample.timestamp_ms
                        if decision and decision.confirmed and anom_mode == "active":
                            return _handle_confirmed_anomaly(decision)
                        # 疑似命中（如 1/3）：不干等下一个 2.5s 采样点，立即按 confirm_interval_s 连续复核！
                        while decision and decision.suspect and not self.rt.stop_event.is_set():
                            if self.rt.stop_event.wait(decision.confirm_interval_s):
                                return self._stop_step(ctx, outcome)
                            if time.monotonic() >= deadline:
                                break
                            recheck = self._visual_frame(
                                skill,
                                after_ms=last_stamp,
                                budget_s=max(0.1, min(cfg.timeout_s, max(0.2, deadline - time.monotonic()))),
                            )
                            recheck_head = recheck.images.get("head")
                            if not recheck_head or (last_stamp and recheck.timestamp_ms and recheck.timestamp_ms <= last_stamp):
                                continue
                            decision = _check_anomaly_sync(recheck, "waiting")
                            if self.rt.stop_event.is_set():
                                return self._stop_step(ctx, outcome)
                            _record_history(recheck.timestamp_ms, recheck_head)
                            if recheck.timestamp_ms:
                                last_stamp = recheck.timestamp_ms
                            if decision and decision.confirmed and anom_mode == "active":
                                return _handle_confirmed_anomaly(decision)
                            if decision and decision.confirmed and anom_mode == "shadow":
                                break
                    else:
                        _record_history(sample.timestamp_ms, sample_head)
                        last_stamp = sample.timestamp_ms
        if self.rt.stop_event.wait(max(0.0, deadline - time.monotonic())):
            return self._stop_step(ctx, outcome)

        _VISION_LOG.info(
            "订单=%s 杯=%s 步骤=%s 预留结束 缓存历史帧=%d 开始首次验收",
            self.run_id, ctx.cup_id, skill.name, len(history_buffer),
        )

        while not self.rt.stop_event.is_set():
            cycle_started = time.perf_counter()
            _report("waiting_frame")
            frame = self._visual_frame(skill, after_ms=last_stamp)
            head = frame.images.get("head")
            has_image = bool(head) if ctx.visual_history else any(frame.images.values())
            if has_image and frame.timestamp_ms:
                last_stamp = frame.timestamp_ms
            if ctx.visual_history and head and not history_buffer:
                # 相机晚于预留期就绪时，先保留一张对照帧，等下一张新帧再拼图。
                if not base_stamp:
                    base_stamp = frame.timestamp_ms
                _record_history(frame.timestamp_ms, head)
                continue
            poll_index += 1
            _report("verifying")
            outcome.meta.setdefault("frame_latency_ms", []).append(
                round((time.perf_counter() - cycle_started) * 1000.0, 3)
            )
            if frame.source != "unavailable":
                ctx.observation = frame
                outcome.observation = frame
            if self.rt.stop_event.is_set():
                break
            observation = _build_observation_dict(frame)
            payload = {
                "run_id": self.run_id,
                "cup": ctx.cup_id,
                "step": skill.name,
                "instruction": ctx.current_instruction or skill.name,
                "completion_check": ctx.completion_check,
                "completion_criteria": dict(ctx.completion_criteria),
                "poll_index": poll_index,
                "observation": observation,
                "history": select_history_frames(history_buffer, history_slots, base_stamp)
                if ctx.visual_history else [],
                "success_example": ctx.success_example,
            }

            # 通道 2 与通道 1 并发执行：常规按 anomaly_poll_interval_s 节流，疑似时每帧立即复核。
            should_run_anom = (
                tracker is not None
                and self.rt.anomaly_llm is not None
                and has_image
                and (tracker.is_suspect or last_anom_check_t == 0.0
                     or (time.monotonic() - last_anom_check_t) >= cfg.anomaly_poll_interval_s)
            )
            anom_queue: queue.Queue[tuple[str, Any, float]] | None = None
            anom_thread: threading.Thread | None = None
            if should_run_anom:
                anom_polls += 1
                last_anom_check_t = time.monotonic()
                anom_payload = _build_anomaly_payload(frame, anom_polls)
                anom_queue = queue.Queue(maxsize=1)

                def _anom_worker(p=anom_payload, q=anom_queue) -> None:
                    t0 = time.perf_counter()
                    try:
                        val = self.rt.anomaly_llm.detect_anomaly(p)
                        q.put(("result", val, (time.perf_counter() - t0) * 1000.0))
                    except BaseException as exc:
                        q.put(("error", exc, (time.perf_counter() - t0) * 1000.0))

                anom_thread = threading.Thread(target=_anom_worker, daemon=True)
                anom_thread.start()

            verify_started = time.perf_counter()
            if has_image:
                call_kind, call_val = self._wait_for_call(
                    lambda p=payload: self.rt.llm.verify_completion(p), llm_budget
                )
                if call_kind == "stopped":
                    break
                if call_kind == "timeout":
                    result = {"completed": False, "reason": "verifier_error:TimeoutError"}
                elif call_kind == "error":
                    result = {"completed": False, "reason": f"verifier_error:{type(call_val).__name__}"}
                else:
                    result = dict(call_val or {})
            else:
                result = {"completed": False, "reason": "camera_image_unavailable"}

            # 回收并行通道 2 结果；若通道 2 确认严重异常，立即抢占并停止成功判定！
            anom_decision: AnomalyDecision | None = None
            if anom_thread is not None and anom_queue is not None:
                anom_deadline = last_anom_check_t + anom_budget
                while anom_thread.is_alive():
                    if self.rt.stop_event.is_set():
                        break
                    rem = anom_deadline - time.monotonic()
                    if rem <= 0:
                        break
                    anom_thread.join(timeout=min(0.05, rem))
                if self.rt.stop_event.is_set():
                    break
                if not anom_queue.empty():
                    akind, aval, ams = anom_queue.get_nowait()
                    anom_decision = _apply_anomaly_result(frame, akind, aval, ams, "verifying")
                else:
                    anom_decision = _apply_anomaly_result(
                        frame, "timeout", None, (time.monotonic() - last_anom_check_t) * 1000.0, "verifying",
                    )
                if anom_decision and anom_decision.confirmed and anom_mode == "active":
                    return _handle_confirmed_anomaly(anom_decision)

            outcome.meta.setdefault("completion_latency_ms", []).append(
                round((time.perf_counter() - verify_started) * 1000.0, 3)
            )
            outcome.meta.setdefault("vision_cycle_latency_ms", []).append(
                round((time.perf_counter() - cycle_started) * 1000.0, 3)
            )
            outcome.meta["completion_polls"] = poll_index
            reason = str(result.get("reason", "") or "")
            checks = result.get("checks") if isinstance(result.get("checks"), dict) else {}
            failed_checks = [str(k) for k, v in checks.items() if v is not True]
            # 只接受 JSON 布尔 true 作为完成判定。
            if result.get("completed") is True:
                if ctx.completion_confirmations <= 1:
                    last_poll = "completed"
                else:
                    if not frame.timestamp_ms or frame.timestamp_ms != last_completed_stamp:
                        completed_streak += 1
                        last_completed_stamp = frame.timestamp_ms
                    if completed_streak >= ctx.completion_confirmations:
                        last_poll = "completed"
                    else:
                        last_poll = "candidate"
            elif reason == "camera_image_unavailable":
                completed_streak = 0
                last_poll = "camera_unavailable"
            elif (result.get("completed") is False
                  and reason not in {"llm_unavailable", "invalid_completion_schema"}
                  and not reason.startswith("verifier_error:")):
                completed_streak = 0
                last_poll = "incomplete"
            else:
                completed_streak = 0
                last_poll = "verifier_error"

            # 安全互锁：若通道 2 正在疑似异常防抖（如 1/3、2/3），暂缓放行完成，等下一帧复核消疑或确认急停。
            if last_poll == "completed" and tracker is not None and anom_mode == "active" and tracker.is_suspect:
                last_poll = "candidate"

            detail_parts = []
            if last_poll == "candidate":
                if tracker is not None and anom_mode == "active" and tracker.is_suspect:
                    detail_parts.append(f"异常复核中={tracker.last_decision.streak}/{tracker.last_decision.required}")
                else:
                    detail_parts.append(f"连续确认={completed_streak}/{ctx.completion_confirmations}")
            if failed_checks:
                detail_parts.append("未通过项=" + ",".join(failed_checks))
            if reason:
                detail_parts.append("原因=" + reason)
            detail_text = (" " + " ".join(detail_parts)) if detail_parts else ""
            outcome.meta["vision_reason"] = " ".join(detail_parts)
            _VISION_LOG.info(
                "订单=%s 杯=%s 步骤=%s 轮次=%d 结果=%s 取帧=%.0fms 验收=%.0fms%s 指令=%s",
                self.run_id, ctx.cup_id, skill.name, poll_index, _VISION_RESULTS[last_poll],
                outcome.meta["frame_latency_ms"][-1], outcome.meta["completion_latency_ms"][-1],
                detail_text, json.dumps(payload["instruction"], ensure_ascii=False),
            )
            _report("verifying")
            if self.rt.stop_event.is_set():
                break
            limit_reached = max_polls > 0 and poll_index >= max_polls
            if last_poll == "completed" or limit_reached:
                if not self._finish_vla_session(ctx, outcome) or self.rt.stop_event.is_set():
                    break
                if last_poll == "completed":
                    return Verdict.PASS
                outcome.error = "visual_poll_limit_reached"
                self._abort(ctx, f"{outcome.error}:{skill.name}")
                return Verdict.UNKNOWN
            if ctx.visual_history and head:
                _record_history(frame.timestamp_ms, head)
            if last_poll == "camera_unavailable":
                self.rt.stop_event.wait(0.1)
            elif last_poll == "verifier_error":
                backoff = min(cfg.visual_error_backoff_s, cfg.timeout_s)
                if backoff > 0:
                    self.rt.stop_event.wait(backoff)
            elif tracker is not None and tracker.is_suspect:
                self.rt.stop_event.wait(tracker.last_decision.confirm_interval_s)
            elif ctx.stillness_interval_s > 0:
                self.rt.stop_event.wait(ctx.stillness_interval_s)

        return self._stop_step(ctx, outcome)

    def run_cup(
        self,
        order_text: str,
        cup_id: str,
        *,
        start_step_index: int = 0,
        prior_steps: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """做一杯咖啡：解析订单 → 生成计划 → 逐步派发并验收 → 返回账本。

        六个阶段：
            1. 解析订单，拿到配方和 plan_steps
            2. 预检所有步骤的指令和示例图（任何一步有问题，整单不下发）
            3. 逐步骤：导航（可选）→ 下发指令 → 视觉验收
            4. 验收通过就取消会话进入下一步；失败/停止则中止
            5. 收尾：把状态置为 DONE 或 ABORTED
            6. 汇总步骤账本、跨杯统计和调用次数

        返回的 summary 会落成 runs/<cup>.json，网页和 CLI 都读它。
        """
        cfg = self.rt.cfg
        self.rt.reset_episode()
        ctx = Ctx(cup_id=cup_id, on_progress=self.on_progress)
        ctx.started = time.perf_counter()
        ctx.transition(TaskState.RECEIVING, reason="order_received")
        parsed_recipe = self.rt.llm.parse_recipe(order_text) or {}
        ctx.recipe = resolve_recipe(order_text, parsed_recipe, self.rt.cfg.recipes, self.rt.cfg.drinks) or {}
        summary: dict[str, Any] = {"cup": cup_id, "order": order_text, "ok": False}

        if not ctx.recipe.get("name"):
            self._abort(ctx, "recipe_not_found")
            plan: list[dict[str, Any]] = []
        else:
            ctx.transition(TaskState.PLANNING, reason="recipe_resolved")
            plan = ctx.recipe.get("plan_steps") or list(cfg.workflow)
            if not plan:
                self._abort(ctx, "plan_missing")
        ctx.plan = [dict(step) if isinstance(step, dict) else {"id": str(step)} for step in plan]
        # 派发任何动作之前，先把所有步骤的指令和示例图校验一遍。
        # 这样「做到第三步才发现图片路径写错」会提前变成整单不启动。
        try:
            for step in ctx.plan:
                name = step["id"]
                if name not in SKILLS:
                    raise ValueError(f"unknown_skill:{name}")
                step["instruction"] = render_instruction(
                    name, cfg, ctx.recipe, step.get("instruction", ""),
                    station=str(step.get("station") or ""),
                )
                if step.get("success_example"):
                    # 在派发动作前验证示例图片。
                    try:
                        with Image.open(Path(step["success_example"])) as image:
                            image.verify()
                    except (OSError, SyntaxError, ValueError) as exc:
                        raise ValueError(f"invalid_success_example:{name}") from exc
        except (KeyError, ValueError, TypeError) as exc:
            self._abort(ctx, f"plan_invalid:{exc}")
        summary["recipe"] = dict(ctx.recipe)
        summary["plan"] = list(ctx.plan)
        summary["plan_source"] = "drink_yaml" if ctx.recipe.get("drink_id") else "configured_workflow"

        resume_from = max(0, int(start_step_index or 0))
        if not ctx.abort and 0 < resume_from < len(ctx.plan):
            prior_list = prior_steps if isinstance(prior_steps, list) else []
            for i in range(resume_from):
                step_item = ctx.plan[i]
                prior = prior_list[i] if i < len(prior_list) and isinstance(prior_list[i], dict) else {}
                ctx.records.append(StepRecord(
                    step=str(step_item["id"]),
                    station=str(step_item.get("station") or prior.get("station") or ""),
                    verdict=Verdict.PASS.value,
                    instruction=str(step_item.get("instruction") or prior.get("instruction") or ""),
                    timeout_s=float(prior.get("timeout_s", 0.0) or 0.0),
                    nav_timeout_s=float(prior.get("nav_timeout_s", 0.0) or 0.0),
                    completion_polls=int(prior.get("completion_polls", 0) or 0),
                    attempts=max(1, int(prior.get("attempts", 1) or 1)),
                    degraded=list(prior.get("degraded") or []),
                    elapsed_s=float(prior.get("elapsed_s", 0.0) or 0.0),
                    error=None,
                    state="resumed_skip",
                    attempt_verdicts=[Verdict.PASS.value],
                    vision_reason=str(prior.get("vision_reason") or "已于中断前完成"),
                ))
            summary["resumed_from_step"] = resume_from
            ctx.transition(TaskState.PLANNING, reason=f"resumed_from_step:{resume_from}")
        else:
            resume_from = 0

        for index, step_cfg in enumerate(ctx.plan):
            if index < resume_from:
                continue
            if ctx.abort:
                break
            if self.rt.stop_event.is_set():
                self._abort(ctx, "manual_stop")
                break

            name = str(step_cfg["id"])
            ctx.step_index = index
            skill = SKILLS[name]
            recovery = step_cfg.get("recovery", {})
            policy = str(recovery.get("policy", skill.fallback))
            skill = replace(
                skill,
                station="" if name == "accept_order" else str(step_cfg.get("station") or ""),
                irreversible=bool(step_cfg.get("irreversible", skill.irreversible)),
            )
            max_retries = int(recovery.get("max_retries", cfg.degrade_retries))
            configured_step_timeout = cfg.step_timeouts.get(name, cfg.step_timeout_s)
            configured_nav_timeout = cfg.nav_timeouts.get(name, cfg.nav_timeout_s)
            step_timeout_s = float(step_cfg.get("timeout_s", configured_step_timeout))
            nav_timeout_s = float(step_cfg.get("nav_timeout_s", configured_nav_timeout))
            ctx.current_instruction = ""
            ctx.completion_check = str(step_cfg.get("completion_check", ""))
            raw_criteria = step_cfg.get("completion_criteria")
            ctx.completion_criteria = (
                {str(k): str(v) for k, v in raw_criteria.items()}
                if isinstance(raw_criteria, dict) else {}
            )
            ctx.visual_history = bool(step_cfg.get("visual_history", False))
            ctx.success_example = str(step_cfg.get("success_example", ""))
            ctx.instruction_override = str(step_cfg.get("instruction", ""))
            ctx.step_timeout_s = max(0.001, step_timeout_s)
            ctx.completion_confirmations = max(1, int(step_cfg.get("completion_confirmations", 1)))
            ctx.stillness_interval_s = max(0.0, float(step_cfg.get("stillness_interval_s", 0.0)))
            raw_fc = step_cfg.get("failure_cases")
            ctx.failure_cases = list(raw_fc) if isinstance(raw_fc, list) else None

            if name == "navigate_to":
                self._run_navigation_step(skill, step_cfg, ctx, step_timeout_s, nav_timeout_s)
                continue

            nav_degraded: list[str] = []
            # 单桌或 pose 为 null 的原地工位不触发前置底盘移动。
            if cfg.navigation_enabled and skill.station and self._station_is_navigable(skill.station):
                nav_degraded = self._ensure_station(skill, ctx, nav_timeout_s)
                if ctx.abort:
                    break
            if self.rt.stop_event.is_set():
                self._abort(ctx, "manual_stop")
                break

            t0 = time.perf_counter()
            outcome, verdict, attempts, degraded, attempt_verdicts = self._run_with_degrade(
                skill, ctx, max_retries=max_retries
            )
            degraded = nav_degraded + degraded
            elapsed = time.perf_counter() - t0
            needs_manual = (
                not ctx.abort
                and verdict in {Verdict.FAIL, Verdict.UNKNOWN}
                and (policy == "manual" or bool(outcome.meta.get("requires_manual")))
            )
            if needs_manual:
                degraded.append("manual_intervention_required")

            self._record_step(
                ctx, skill, verdict=verdict, timeout_s=step_timeout_s, nav_timeout_s=nav_timeout_s,
                attempts=attempts, degraded=degraded, elapsed_s=elapsed, error=outcome.error,
                attempt_verdicts=attempt_verdicts, outcome=outcome,
            )

            if ctx.abort:
                break
            if verdict in {Verdict.FAIL, Verdict.UNKNOWN}:
                self._cancel_active(ctx)
                if needs_manual:
                    if outcome.meta.get("anomaly_confirmed") and outcome.meta.get("failure_case"):
                        self._abort(ctx, f"manual_intervention_required:{name}:{outcome.meta['failure_case']}")
                    else:
                        self._abort(ctx, f"manual_intervention_required:{name}")
                else:
                    self._abort(ctx, f"step_{verdict.value}:{name}")
                break

        if self.rt.stop_event.is_set() and not ctx.abort:
            self._cancel_active(ctx)
            self._abort(ctx, "manual_stop")
        if not ctx.abort:
            ctx.transition(TaskState.DONE, reason="all_steps_passed")

        summary.update(
            ok=not ctx.abort,
            abort_reason=ctx.abort_reason,
            elapsed_s=round(time.perf_counter() - ctx.started, 3),
            steps=[asdict(r) for r in ctx.records],
            state=ctx.state.value,
            transitions=ctx.transitions,
            memory={
                step: {**self.rt.memory.stats(step),
                       "success_rate": self.rt.memory.success_rate(step)}
                for step in {record.step for record in ctx.records}
            },
            calls={
                "vla": getattr(self.rt.vla, "calls", 0),
                "nav": getattr(self.rt.nav, "calls", 0),
                "llm": getattr(self.rt.llm, "calls", 0),
                **({"anomaly_llm": getattr(self.rt.anomaly_llm, "calls", 0)} if self.rt.anomaly_llm is not None else {}),
            },
        )
        return summary

    def _verify_attempt(self, skill: Skill, ctx: Ctx, outcome: StepOutcome,
                        degraded: list[str], attempt_verdicts: list[str]) -> Verdict:
        """首次执行和重试共用相同的完成验收。"""
        if self.rt.stop_event.is_set():
            verdict = self._stop_step(ctx, outcome)
            attempt_verdicts.append(verdict.value)
            return verdict
        # 真正执行路径不读取 VLA 的完成测量；接收成功后只等视觉 API。
        # 也就是：stub/VLA 说什么都不算数，只有视觉验收说完成才算完成。
        remote_step = skill.name != "accept_order" and self.rt.cfg.impl_for("vla") == "remote"
        verdict = Verdict.UNKNOWN if remote_step and outcome.ok else self._judge(skill, outcome, ctx, degraded)
        if outcome.meta.get("failure_case") == "timeout" or "timeout" in str(outcome.error or ""):
            degraded.append("timeout")
        if self._needs_visual_monitor(skill, outcome, verdict):
            verdict = self._monitor_visual_completion(skill, ctx, outcome)
        elif verdict is Verdict.PASS:
            ctx.active_request_id = ""
            ctx.active_port = ""
        attempt_verdicts.append(verdict.value)
        return verdict

    def _run_with_degrade(self, skill: Skill, ctx: Ctx, *, max_retries: int):
        """执行、验收并按恢复策略处理调用失败，返回结果与尝试记录。"""
        degraded: list[str] = []
        attempt_verdicts: list[str] = []

        ctx.transition(TaskState.EXECUTING, reason="skill_execute", step=skill.name)
        outcome: StepOutcome | None = self._vla_preflight(skill, ctx)
        attempts = 0
        if outcome is not None:
            degraded.append("vla_not_ready")
        else:
            outcome = self._execute_skill_with_watchdog(skill, ctx)
            attempts = 1
        ctx.transition(TaskState.VERIFYING, reason="measure_check", step=skill.name)
        verdict = self._verify_attempt(skill, ctx, outcome, degraded, attempt_verdicts)
        retries_used = 0

        while (verdict is not Verdict.PASS and not ctx.abort and not self.rt.stop_event.is_set()
               and self.rt.cfg.recovery_enabled):
            # 优先查 config/recovery.yaml：decision_mode=rule 的明确故障（如掉杯/翻倒）直接按确定规则执行，
            # 无需再额外调用一次诊断模型；其余模糊异常仍交由 _diagnose() 在白名单内择优。
            case_id = self._failure_case(outcome, verdict)
            case = self.rt.cfg.recovery.get(case_id, self.rt.cfg.recovery.get("default_failure", {}))
            if not isinstance(case, dict):
                case = {}
            if str(case.get("decision_mode") or "").strip().lower() == "rule":
                diagnosis = self._rule_diagnose(skill, case_id, case, outcome)
                degraded.append(f"recovery:{case_id}:{diagnosis['action']}")
            else:
                self._refresh_diagnostic_observation(skill, ctx, outcome)
                diagnosis = self._diagnose(skill, ctx, outcome, verdict)
            outcome.meta["diagnosis"] = diagnosis
            action = str(diagnosis.get("action", "manual"))
            if bool(case.get("estop_nav", False)) and not outcome.meta.get("estop_triggered"):
                outcome.meta["estop_triggered"] = self._trigger_nav_estop(ctx, reason=f"recovery:{case_id}")
            case_retries = int(case.get("max_retries", max_retries)) if isinstance(case, dict) else max_retries
            allowed_retries = max(0, min(max_retries, case_retries))

            if action in {"pass", "accept", "success"}:
                verdict = Verdict.PASS
                attempt_verdicts.append(Verdict.PASS.value)
                break

            if action in {"reobserve", "retry"} and retries_used < allowed_retries:
                if action == "reobserve":
                    # 重新观察只验收已接收的当前任务；未接收的请求不能凭图放行。
                    if not outcome.ok or not outcome.request_id:
                        outcome.meta["requires_manual"] = True
                        break
                    ctx.transition(TaskState.VERIFYING, reason="reobserve", step=skill.name)
                    degraded.append("reobserve")
                    verdict = self._monitor_visual_completion(skill, ctx, outcome)
                    attempt_verdicts[-1] = verdict.value
                    break
                if ctx.active_request_id and not self._cancel_request(ctx.active_port, ctx.active_request_id):
                    outcome.meta["requires_manual"] = True
                    break
                ctx.active_request_id = ""
                ctx.active_port = ""
                retries_used += 1
                ctx.transition(TaskState.RECOVERING, reason=f"{action}:{skill.name}", step=skill.name)
                degraded.append(f"{action}#{retries_used}")
                ctx.transition(TaskState.EXECUTING, reason="recovery_execute", step=skill.name)
                outcome = self._vla_preflight(skill, ctx)
                if outcome is None:
                    outcome = self._execute_skill_with_watchdog(skill, ctx)
                attempts += 1
                ctx.transition(TaskState.VERIFYING, reason="recovery_measure_check", step=skill.name)
                verdict = self._verify_attempt(skill, ctx, outcome, degraded, attempt_verdicts)
                continue

            # 没有剩余恢复预算，或者 GPT 选择人工/终止；保留原始三态结果给上层。
            if action in {"manual", "abort", "stop"} or retries_used >= allowed_retries:
                outcome.meta["requires_manual"] = action == "manual" or retries_used >= allowed_retries
            break

        return outcome, verdict, attempts, degraded, attempt_verdicts

    @classmethod
    def _failure_case(cls, outcome, verdict: Verdict) -> str:
        """把这一步的失败归成一类，用来在 recovery.yaml 里查候选动作。"""
        if outcome.meta.get("failure_case"):
            return str(outcome.meta["failure_case"])
        classified = cls._classify_error_case(outcome.error)
        if classified:
            return classified
        if verdict is Verdict.UNKNOWN:
            return "no_measure" if "measure" not in outcome.meta else "unknown_result"
        return "measure_mismatch" if "measure" in outcome.meta else "default_failure"

    def _rule_diagnose(self, skill: Skill, case_id: str, case: dict[str, Any],
                       outcome: StepOutcome) -> dict[str, Any]:
        """确定性规则恢复：直接按 recovery.yaml 白名单与不可逆安全锁生成诊断结果。"""
        allowed = set(case.get("actions", [])) or {"manual", "abort"}
        default_action = str(case.get("default_action", "manual"))
        action = default_action if default_action in allowed else "manual"
        if skill.irreversible and bool(case.get("respect_irreversible", True)) and action == "retry":
            action = "manual"
        reason = str(
            outcome.meta.get("anomaly_reason")
            or case.get("description")
            or outcome.error
            or case_id
        )
        diag: dict[str, Any] = {
            "case_id": case_id,
            "action": action,
            "reason": reason,
            "source": "recovery_rule",
        }
        human_hint = str(outcome.meta.get("anomaly_human_hint") or case.get("human_hint") or "").strip()
        if human_hint:
            diag["human_hint"] = human_hint
        return diag

    def _diagnose(self, skill: Skill, ctx: Ctx, outcome, verdict: Verdict) -> dict[str, Any]:
        """FAIL/UNKNOWN 都交给 GPT，从恢复策略目录中选择动作。"""
        if not self.rt.cfg.recovery_enabled:
            return {"action": "manual", "reason": "recovery_disabled"}
        case_id = self._failure_case(outcome, verdict)
        case = self.rt.cfg.recovery.get(case_id, self.rt.cfg.recovery.get("default_failure", {}))
        if not isinstance(case, dict):
            case = {}
        payload = {
            "cup": ctx.cup_id,
            "step": skill.name,
            "verdict": verdict.value,
            "case_id": case_id,
            "allowed_actions": case.get("actions", ["retry", "manual", "abort"]),
            "error": outcome.error,
            "timeout_s": ctx.step_timeout_s,
            "task_status": outcome.meta.get("task_status", outcome.meta.get("vla_status", "")),
            "measure": outcome.meta.get("measure", {}),
            "observation": asdict(outcome.observation) if outcome.observation else {},
            "instruction": ctx.current_instruction or skill.name,
        }
        try:
            diagnosis = dict(self.rt.llm.diagnose(payload) or {})
        except Exception as exc:  # 诊断失败也不能绕过安全恢复
            diagnosis = {"action": case.get("default_action", "manual"),
                         "reason": f"diagnose_error:{type(exc).__name__}"}
        diagnosis.setdefault("case_id", case_id)
        allowed = set(case.get("actions", [])) or {"retry", "reobserve", "manual", "abort"}
        accept_allowed = bool(case.get("allow_accept", False)) and self.rt.cfg.impl_for("vla") == "mock"
        default_action = str(case.get("default_action", "manual"))
        candidate = str(diagnosis.get("action", default_action))

        def _permitted(act: str) -> bool:
            if act in {"pass", "accept", "success"}:
                return accept_allowed
            return act in allowed

        # 模型输出与配置默认动作必须经过同一安全白名单，防止绕过视觉验收。
        action = candidate if _permitted(candidate) else (default_action if _permitted(default_action) else "manual")
        diagnosis["action"] = action
        return diagnosis

    def _station_is_navigable(self, station_id: str) -> bool:
        """判断工位是否可导航；显式配置 pose: null 的原地桌面不触发前置底盘移动。"""
        station_cfg = self.rt.cfg.stations.get(station_id)
        if isinstance(station_cfg, dict) and "pose" in station_cfg and station_cfg["pose"] is None:
            return False
        return True

    def _record_step(
        self,
        ctx: Ctx,
        skill: Skill,
        *,
        verdict: Verdict,
        timeout_s: float,
        nav_timeout_s: float,
        attempts: int,
        degraded: list[str],
        elapsed_s: float,
        error: str | None,
        attempt_verdicts: list[str],
        outcome: StepOutcome | None = None,
        diagnosis: dict[str, Any] | None = None,
    ) -> None:
        """统一写入 StepRecord 并累加跨杯内存统计。"""
        meta = outcome.meta if outcome is not None else {}
        ctx.record(StepRecord(
            step=skill.name,
            station=skill.station,
            verdict=verdict.value,
            instruction=ctx.current_instruction,
            timeout_s=timeout_s,
            nav_timeout_s=nav_timeout_s,
            completion_polls=int(meta.get("completion_polls", 0)),
            completion_latency_ms=list(meta.get("completion_latency_ms", [])),
            frame_latency_ms=list(meta.get("frame_latency_ms", [])),
            vision_cycle_latency_ms=list(meta.get("vision_cycle_latency_ms", [])),
            attempts=attempts,
            degraded=list(degraded),
            elapsed_s=elapsed_s,
            error=error,
            state=ctx.state.value,
            diagnosis=dict(diagnosis if diagnosis is not None else meta.get("diagnosis", {})),
            attempt_verdicts=list(attempt_verdicts),
            vision_reason=str(meta.get("vision_reason", "") or ""),
        ))
        for attempt_verdict in attempt_verdicts:
            self.rt.memory.bump(skill.name, attempt_verdict)

    def _run_navigation_step(self, skill: Skill, step_cfg: dict[str, Any], ctx: Ctx,
                             step_timeout_s: float, nav_timeout_s: float) -> None:
        """独立纯导航步骤：先校验导航开关与站点，再连续视觉确认静止，最后调用底盘导航（不下发 VLA）。"""
        t0 = time.perf_counter()
        ctx.current_instruction = str(step_cfg.get("instruction") or "")
        outcome = StepOutcome(ok=True)
        cfg = self.rt.cfg

        if not cfg.navigation_enabled:
            self._abort_nav_step(ctx, skill, nav_timeout_s, 0, [], "navigation_disabled",
                                 verdict=Verdict.FAIL, reason=f"navigation_disabled:{skill.name}",
                                 elapsed_s=time.perf_counter() - t0, outcome=outcome)
            return
        if not skill.station:
            self._abort_nav_step(ctx, skill, nav_timeout_s, 0, [], "station_missing",
                                 verdict=Verdict.FAIL, reason=f"station_missing:{skill.name}",
                                 elapsed_s=time.perf_counter() - t0, outcome=outcome)
            return

        pre_wait_s = max(0.0, float(step_cfg.get("pre_wait_s", 0.0) or 0.0))
        if pre_wait_s > 0.0:
            wait_s = (
                pre_wait_s if cfg.impl_for("nav") == "remote"
                else min(pre_wait_s, max(0.0, cfg.mock_latency_ms / 1000.0))
            )
            ctx.transition(TaskState.NAVIGATING, reason=f"nav_pre_wait:{pre_wait_s:g}s", step=skill.name)
            ctx.report("waiting")
            if wait_s > 0.0 and self.rt.stop_event.wait(wait_s):
                self._abort_nav_step(ctx, skill, nav_timeout_s, 0, [], "manual_stop",
                                     verdict=Verdict.UNKNOWN, reason="manual_stop",
                                     elapsed_s=time.perf_counter() - t0, outcome=outcome)
                return

        needs_stillness = (
            bool(step_cfg.get("stillness_check", False))
            and bool(ctx.completion_check or ctx.completion_criteria)
            and any(cfg.impl_for(port) == "remote" for port in ("llm", "vla", "camera"))
        )
        if needs_stillness:
            if ctx.visual_history:
                before = self._visual_frame(skill)
                if before and before.images.get("head"):
                    outcome.meta["_before"] = before
            ctx.transition(TaskState.VERIFYING, reason="stillness_check", step=skill.name)
            verdict = self._monitor_visual_completion(skill, ctx, outcome)
            if self.rt.stop_event.is_set():
                verdict = Verdict.UNKNOWN
            if verdict is not Verdict.PASS or ctx.abort or self.rt.stop_event.is_set():
                if not ctx.abort:
                    reason = "manual_stop" if self.rt.stop_event.is_set() else f"step_{verdict.value}:{skill.name}"
                    self._abort(ctx, reason)
                self._record_step(
                    ctx, skill, verdict=verdict, timeout_s=step_timeout_s, nav_timeout_s=nav_timeout_s,
                    attempts=1, degraded=[], elapsed_s=time.perf_counter() - t0,
                    error=outcome.error or ("manual_stop" if self.rt.stop_event.is_set() else "stillness_unconfirmed"),
                    attempt_verdicts=[verdict.value], outcome=outcome,
                )
                return

        nav_degraded = self._ensure_station(skill, ctx, nav_timeout_s, started_at=t0, vision_outcome=outcome)
        if ctx.abort:
            return

        self._record_step(
            ctx, skill, verdict=Verdict.PASS, timeout_s=step_timeout_s, nav_timeout_s=nav_timeout_s,
            attempts=1, degraded=nav_degraded, elapsed_s=time.perf_counter() - t0,
            error=None, attempt_verdicts=[Verdict.PASS.value], outcome=outcome,
        )

    def _abort_nav_step(self, ctx: Ctx, skill: Skill, timeout_s: float, attempts: int,
                        events: list[str], error: str | None, *, verdict: Verdict,
                        reason: str, diagnosis: dict[str, Any] | None = None,
                        elapsed_s: float = 0.0, outcome: StepOutcome | None = None) -> None:
        """统一记录导航阶段的步骤失败并中止整杯。"""
        self._record_step(
            ctx, skill, verdict=verdict, timeout_s=ctx.step_timeout_s, nav_timeout_s=timeout_s,
            attempts=attempts, degraded=events, elapsed_s=elapsed_s, error=error,
            attempt_verdicts=[verdict.value], outcome=outcome, diagnosis=diagnosis,
        )
        self._abort(ctx, reason)

    def _ensure_station(self, skill: Skill, ctx: Ctx, timeout_s: float, *,
                        started_at: float | None = None,
                        vision_outcome: StepOutcome | None = None) -> list[str]:
        """检查当前位置，必要时导航；最终失败不下发 VLA 指令。"""
        events: list[str] = []
        attempts = 0
        retries_used = 0

        def _elapsed() -> float:
            return 0.0 if started_at is None else time.perf_counter() - started_at

        location = self._refresh_location(ctx, timeout_s)
        if self.rt.stop_event.is_set():
            self._abort_nav_step(ctx, skill, timeout_s, attempts, events, "manual_stop",
                                 verdict=Verdict.UNKNOWN, reason="manual_stop",
                                 elapsed_s=_elapsed(), outcome=vision_outcome)
            return events
        if not location.ok:
            ctx.station = ""
            result = location
            error = location.error or "location_unavailable"
        elif ctx.station == skill.station:
            return events
        else:
            attempts = 1
            result = self._navigate(skill, ctx, timeout_s)
            error = result.error

        while not result.ok:
            if self.rt.stop_event.is_set() or error == "manual_stop":
                self._abort_nav_step(ctx, skill, timeout_s, attempts, events, "manual_stop",
                                     verdict=Verdict.UNKNOWN, reason="manual_stop",
                                     elapsed_s=_elapsed(), outcome=vision_outcome)
                return events
            failure_case = self._nav_failure_case(result)
            if not self.rt.cfg.recovery_enabled:
                if attempts and failure_case == "timeout":
                    events.append("timeout")
                reason = (f"nav_location_failed:{skill.station}:{error}"
                          if attempts == 0 else f"nav_failed:{skill.station}:{error}")
                self._abort_nav_step(ctx, skill, timeout_s, attempts, events, error,
                                     verdict=Verdict.FAIL, reason=reason,
                                     elapsed_s=_elapsed(), outcome=vision_outcome)
                return events
            outcome = StepOutcome(ok=False, error=error, request_id=result.request_id,
                                  observation=ctx.observation,
                                  meta={"failure_case": failure_case,
                                        "measure": {"station": result.station}})
            self._refresh_diagnostic_observation(skill, ctx, outcome)
            diagnosis = self._diagnose(skill, ctx, outcome, Verdict.FAIL)
            action = diagnosis.get("action", "manual")
            events.append(("location:gpt:" if attempts == 0 else "gpt:") + action)
            if attempts and failure_case == "timeout":
                events.append("timeout")
            case = self.rt.cfg.recovery.get(str(diagnosis.get("case_id", "")), {})
            case_retries = int(case.get("max_retries", self.rt.cfg.degrade_retries)) if isinstance(case, dict) else self.rt.cfg.degrade_retries
            allowed_retries = max(0, min(self.rt.cfg.degrade_retries, case_retries))
            if action in {"retry", "reobserve"} and retries_used < allowed_retries:
                if self.rt.stop_event.is_set():
                    self._abort_nav_step(ctx, skill, timeout_s, attempts, events, "manual_stop",
                                         verdict=Verdict.UNKNOWN, reason="manual_stop",
                                         elapsed_s=_elapsed(), outcome=vision_outcome)
                    return events
                retries_used += 1
                if attempts == 0 and action == "reobserve":
                    result = self._refresh_location(ctx, timeout_s)
                    error = result.error
                    if self.rt.stop_event.is_set() or error == "manual_stop":
                        continue
                    if result.ok and ctx.station == skill.station:
                        return events
                    if result.ok:
                        attempts = 1
                        result = self._navigate(skill, ctx, timeout_s)
                        error = result.error
                        continue
                else:
                    attempts += 1
                    result = self._navigate(skill, ctx, timeout_s)
                    error = result.error
                    if self.rt.stop_event.is_set() or error == "manual_stop" or result.ok or retries_used < allowed_retries:
                        continue
            reason = (f"manual_intervention_required:{skill.name}"
                      if attempts == 0 or action in {"manual", "abort", "stop"}
                      else f"nav_failed:{skill.station}:{error}")
            self._abort_nav_step(ctx, skill, timeout_s, attempts, events, error,
                                 verdict=Verdict.FAIL, reason=reason, diagnosis=diagnosis,
                                 elapsed_s=_elapsed(), outcome=vision_outcome)
            return events
        ctx.station = result.station
        return events

    def _navigate_once(self, skill: Skill, ctx: Ctx, station_cfg: dict[str, Any], timeout_s: float) -> NavResult:
        """带本地 watchdog 的单次导航调用。"""
        request_id = f"nav-{uuid.uuid4().hex}"
        deadline_ms = int(time.time() * 1000 + max(0.001, timeout_s) * 1000)
        goal = NavGoal(
            step=skill.name,
            station=skill.station,
            timeout_s=max(0.001, timeout_s),
            request_id=request_id,
            deadline_ms=deadline_ms,
            metadata={**station_cfg, "station_name": station_cfg.get("name", skill.station)},
        )
        ctx.active_request_id = request_id
        ctx.active_port = "nav"
        kind, value = self._wait_for_call(lambda: self.rt.nav.go_to(goal), timeout_s)
        cancelled = False
        if kind in {"timeout", "stopped"}:
            cancelled = self._cancel_active(ctx)
        else:
            ctx.active_request_id = ""
            ctx.active_port = ""
        if kind == "result" and isinstance(value, NavResult):
            return value
        if kind == "stopped":
            return NavResult(
                ok=False, request_id=request_id, station="",
                error="manual_stop",
                meta={"failure_case": "cancelled", "cancelled": cancelled},
            )
        return NavResult(
            ok=False, request_id=request_id, station="",
            error="nav_timeout" if kind == "timeout" else f"nav_exception:{type(value).__name__}",
            meta={"failure_case": "timeout" if kind == "timeout" else "default_failure",
                  "timeout_s": timeout_s, "cancelled": cancelled},
        )

    def _navigate(self, skill: Skill, ctx: Ctx, timeout_s: float):
        """单次导航和到位校验；失败后的重试由恢复策略决定。"""
        station_cfg = self.rt.cfg.stations.get(skill.station, {})
        ctx.transition(TaskState.NAVIGATING, reason="go_to", step=skill.name)
        status = self.rt.nav.status(timeout_s=max(min(timeout_s, 1.0), 0.001))
        if status.state not in {"idle", "ready"}:
            return NavResult(ok=False, request_id=status.request_id, station="",
                             error=status.error or "nav_busy",
                             meta={"failure_case": "service_busy"})
        nav = self._navigate_once(skill, ctx, station_cfg, timeout_s)
        expected = {skill.station, str(station_cfg.get("name", ""))}
        if nav.ok and nav.station and str(nav.station) in expected:
            ctx.observation = replace(
                ctx.observation, step=skill.name, source="navigation",
                measurements={**ctx.observation.measurements, "station": skill.station},
                eef={**ctx.observation.eef, "pose": list(nav.pose)},
            )
            return replace(nav, station=skill.station)
        if nav.ok:
            nav = replace(nav, ok=False,
                          error="nav_wrong_station" if nav.station else "nav_missing_station",
                          meta={**nav.meta, "failure_case": "nav_failure"})
        failure_case = self._nav_failure_case(nav)
        # 8002 已在门禁前拒单（冲突/忙/400 参数错）或已完成刹停（跟踪偏差/已取消）时，
        # 不再向底盘补发 /cancel，避免把刹停帧注入到正在控制底盘的外部发布者话题上。
        skip_cancel = (
            bool(nav.meta.get("cancelled"))
            or nav.meta.get("http_status") == 400
            or failure_case in {"service_busy", "chassis_topic_conflict", "tracking_error_exceeded", "cancelled"}
        )
        if not skip_cancel:
            self._cancel_request("nav", nav.request_id)
        return nav

    def _refresh_location(self, ctx: Ctx, timeout_s: float):
        """读取当前位置并统一站点标识；ok=True 但 station 为空表示未落点，可直接发起导航。"""
        location = self.rt.nav.current_location(
            timeout_s=max(min(timeout_s, 1.0), 0.001)
        )
        if location.ok and location.station:
            station = str(location.station)
            for key, cfg in self.rt.cfg.stations.items():
                if station == key or station == str(cfg.get("name", "")):
                    station = key
                    break
            ctx.station = station
            ctx.observation = replace(
                ctx.observation, source="navigation",
                measurements={**ctx.observation.measurements, "station": station},
                eef={**ctx.observation.eef, "pose": list(location.pose)},
            )
        elif location.ok and not location.station:
            ctx.station = ""
            if location.pose:
                ctx.observation = replace(
                    ctx.observation, source="navigation",
                    eef={**ctx.observation.eef, "pose": list(location.pose)},
                )
        return location

    @staticmethod
    def _judge(skill: Skill, outcome, ctx: Ctx, degraded: list[str]) -> Verdict:
        """按 measure 判一步的成/败/未知，并记录判定理由。

        服务自报 task_status 优先于 measure；measure 解析失败也归为未知。
        不可逆步骤判不了时会额外记一条 unknown_on_irreversible。
        """
        service_status = str(
            outcome.meta.get("task_status", outcome.meta.get("vla_status", ""))
        ).lower()
        if service_status in {"failed", "failure", "error"}:
            return Verdict.FAIL
        if service_status in {"running", "inferencing", "unknown"}:
            degraded.append(f"service_status:{service_status}")
            if skill.irreversible:
                degraded.append("unknown_on_irreversible")
            return Verdict.UNKNOWN
        try:
            verdict = skill.oracle(outcome, ctx)
        except (TypeError, ValueError, KeyError):
            degraded.append("invalid_measure")
            verdict = Verdict.UNKNOWN
        if verdict is Verdict.UNKNOWN and skill.irreversible:
            degraded.append("unknown_on_irreversible")
        return verdict

    def _abort(self, ctx: Ctx, reason: str) -> None:
        """中止整杯，并把原因写进状态机和账本。"""
        ctx.abort = True
        ctx.abort_reason = reason
        ctx.transition(TaskState.ABORTED, reason=reason)
