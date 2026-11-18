"""按计划执行步骤，处理导航、视觉验收、恢复和杯次记录。"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from pathlib import Path
from dataclasses import asdict, replace
from typing import Any, Callable

from .state import Ctx, Runtime, StepOutcome, StepRecord, NavGoal, NavResult, TaskState, Verdict
from .plan import SKILLS, Skill, resolve_recipe, render_instruction


class Orchestrator:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt

    def _cancel_request(self, port: str, request_id: str) -> bool:
        if not request_id:
            return False
        try:
            return bool(getattr(self.rt, port).cancel(request_id))
        except Exception:
            return False

    def _cancel_active(self, ctx: Ctx) -> None:
        self._cancel_request(ctx.active_port, ctx.active_request_id)
        ctx.active_request_id = ""
        ctx.active_port = ""

    def _wait_for_call(self, call: Callable[[], Any], timeout_s: float) -> tuple[str, Any]:
        """限时等待一次服务调用；超时线程的迟到结果不再读取。"""
        results: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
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

    def _execute_skill_with_watchdog(self, skill: Skill, ctx: Ctx) -> StepOutcome:
        """限时等待 VLA 接收指令，超时取消当前请求。"""
        before = None
        if ctx.visual_history and self.rt.cfg.impl_for("vla") == "remote":
            before = self.rt.camera.frame(skill.name, timeout_s=self.rt.cfg.timeout_s)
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
    def _nav_failure_case(result: NavResult) -> str:
        explicit = result.meta.get("failure_case")
        if explicit:
            return str(explicit)
        error = str(result.error or "").lower()
        if "timeout" in error or "transport" in error or "cancel" in error:
            return "timeout"
        if "busy" in error or "not_ready" in error:
            return "service_busy"
        return "nav_failure"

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
            outcome.meta["diagnostic_observation"] = True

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
        self._cancel_active(ctx)
        outcome.error = "manual_stop"
        self._abort(ctx, "manual_stop")
        return Verdict.UNKNOWN

    def _finish_vla_session(self, ctx: Ctx, outcome: StepOutcome) -> Verdict:
        """视觉通过后结束当前指令会话；取消暂时失败只重试取消，不重做动作。"""
        # 自定义计划中的零冰量步骤可能本地跳过，并未创建 VLA 会话。
        if not outcome.request_id and not ctx.active_request_id:
            return Verdict.PASS
        while not self.rt.stop_event.is_set():
            if self._cancel_request("vla", outcome.request_id):
                ctx.active_request_id = ""
                ctx.active_port = ""
                outcome.meta["cancel_confirmed"] = True
                return Verdict.PASS
            self.rt.stop_event.wait(0.2)  # 仅取消失败时退避，避免重复请求压垮服务。
        return self._stop_step(ctx, outcome)

    def _monitor_visual_completion(self, skill: Skill, ctx: Ctx,
                                   outcome: StepOutcome) -> Verdict:
        """预留时间结束后持续视觉识别，直到成功或人工停止。"""
        elapsed = float(outcome.meta.get("elapsed_s", 0.0) or 0.0)
        grace = max(0.0, ctx.step_timeout_s - elapsed)
        deadline = time.monotonic() + grace
        history = []
        before = outcome.meta.get("_before")
        last_stamp = before.timestamp_ms if before else 0
        if before:
            history.append(("BEFORE", before.images["head"]))
        if ctx.visual_history:
            # 预留时间内只在本地缓存三个时刻，不提前请求视觉 API。
            for fraction in (0.25, 0.5, 0.75):
                if self.rt.stop_event.wait(max(0, deadline - grace * (1 - fraction) - time.monotonic())):
                    return self._stop_step(ctx, outcome)
                if time.monotonic() >= deadline:
                    break
                sample = self.rt.camera.frame(skill.name, timeout_s=self.rt.cfg.timeout_s)
                if sample.images.get("head") and sample.timestamp_ms > last_stamp:
                    history.append((f"DURING {len(history) + 1}", sample.images["head"]))
                    last_stamp = sample.timestamp_ms
        if self.rt.stop_event.wait(max(0, deadline - time.monotonic())):
            return self._stop_step(ctx, outcome)

        poll_index = 0
        recent = []
        while not self.rt.stop_event.is_set():
            cycle_started = time.perf_counter()
            frame = self.rt.camera.frame(
                skill.name,
                timeout_s=self.rt.cfg.timeout_s,
            )
            if frame.timestamp_ms and frame.timestamp_ms <= last_stamp:
                self.rt.stop_event.wait(0.1)  # 桥接仍是同一帧，避免重复付费。
                continue
            last_stamp = frame.timestamp_ms or last_stamp
            poll_index += 1
            outcome.meta.setdefault("frame_latency_ms", []).append(
                round((time.perf_counter() - cycle_started) * 1000.0, 3)
            )
            if frame.source != "unavailable":
                ctx.observation = frame
                outcome.observation = frame
            if self.rt.stop_event.is_set():
                break
            payload = {
                "mode": "completion_check",
                "cup": ctx.cup_id,
                "step": skill.name,
                "instruction": ctx.current_instruction or skill.name,
                "completion_check": ctx.completion_check,
                "poll_index": poll_index,
                "observation": asdict(frame),
                "history": history + recent,
                "success_example": ctx.success_example,
            }
            verify_started = time.perf_counter()
            try:
                result = dict(self.rt.llm.verify_completion(payload) or {})
            except Exception as exc:  # 识别失败时继续轮询，不把“未识别”当成动作失败
                result = {"completed": False, "reason": f"verifier_error:{type(exc).__name__}"}
            outcome.meta.setdefault("completion_latency_ms", []).append(
                round((time.perf_counter() - verify_started) * 1000.0, 3)
            )
            outcome.meta.setdefault("vision_cycle_latency_ms", []).append(
                round((time.perf_counter() - cycle_started) * 1000.0, 3)
            )
            outcome.meta["completion_polls"] = poll_index
            outcome.meta["completion_last"] = result
            if self.rt.stop_event.is_set():
                break
            # 只接受 JSON 布尔 true；字符串 "false"/"true" 都不是可靠的完成判定。
            if result.get("completed") is True:
                outcome.meta["visual_completed"] = True
                outcome.meta["task_status"] = "completed"
                return self._finish_vla_session(ctx, outcome)
            if ctx.visual_history and frame.images.get("head"):
                recent = (recent + [(f"POLL {poll_index}", frame.images["head"])])[-2:]

        return self._stop_step(ctx, outcome)

    def run_cup(self, order_text: str, cup_id: str) -> dict[str, Any]:
        cfg = self.rt.cfg
        self.rt.reset_episode()
        ctx = Ctx(cup_id=cup_id)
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
        try:
            for step in ctx.plan:
                name = step["id"]
                if name not in SKILLS:
                    raise ValueError(f"unknown_skill:{name}")
                step["instruction"] = render_instruction(name, cfg, ctx.recipe, step.get("instruction", ""))
                if step.get("success_example"):
                    # 在派发任何动作前验证示例，避免因图片路径写错而无限轮询。
                    from PIL import Image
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

        for step_cfg in ctx.plan:
            if ctx.abort:
                break
            if self.rt.stop_event.is_set():
                self._abort(ctx, "manual_stop")
                break

            name = str(step_cfg["id"])
            skill = SKILLS[name]
            recovery = step_cfg.get("recovery", {})
            policy = str(recovery.get("policy", skill.fallback))
            skill = replace(
                skill,
                station="" if name == "accept_order" else str(step_cfg.get("station") or ""),
                fallback="retry" if policy == "retry" else "none",
                irreversible=bool(step_cfg.get("irreversible", skill.irreversible)),
            )
            max_retries = int(recovery.get("max_retries", cfg.degrade_retries))
            configured_step_timeout = cfg.step_timeouts.get(name, cfg.step_timeout_s)
            configured_nav_timeout = cfg.nav_timeouts.get(name, cfg.nav_timeout_s)
            step_timeout_s = float(step_cfg.get("timeout_s", configured_step_timeout))
            nav_timeout_s = float(step_cfg.get("nav_timeout_s", configured_nav_timeout))
            ctx.current_instruction = ""
            ctx.completion_check = str(step_cfg.get("completion_check", ""))
            ctx.visual_history = bool(step_cfg.get("visual_history", False))
            ctx.success_example = str(step_cfg.get("success_example", ""))
            ctx.instruction_override = str(step_cfg.get("instruction", ""))
            ctx.step_timeout_s = max(0.001, step_timeout_s)

            nav_degraded = []
            if cfg.navigation_enabled and skill.station:
                nav_degraded = self._ensure_station(skill, ctx, nav_timeout_s)
                if ctx.abort:
                    break

            t0 = time.perf_counter()
            outcome, verdict, attempts, degraded, attempt_verdicts = self._run_with_degrade(
                skill, ctx, max_retries=max_retries
            )
            degraded = nav_degraded + degraded
            elapsed = time.perf_counter() - t0

            ctx.record(StepRecord(
                step=name, station=skill.station, verdict=verdict.value,
                instruction=ctx.current_instruction, timeout_s=step_timeout_s,
                nav_timeout_s=nav_timeout_s,
                completion_polls=int(outcome.meta.get("completion_polls", 0)),
                completion_latency_ms=list(outcome.meta.get("completion_latency_ms", [])),
                frame_latency_ms=list(outcome.meta.get("frame_latency_ms", [])),
                vision_cycle_latency_ms=list(outcome.meta.get("vision_cycle_latency_ms", [])),
                attempts=attempts, degraded=degraded, elapsed_s=elapsed,
                error=outcome.error,
                state=ctx.state.value,
                diagnosis=dict(outcome.meta.get("diagnosis", {})),
                attempt_verdicts=attempt_verdicts,
            ))
            for attempt_verdict in attempt_verdicts or [verdict.value]:
                self.rt.memory.bump(name, attempt_verdict)

            if ctx.abort:
                break
            if verdict in {Verdict.FAIL, Verdict.UNKNOWN}:
                self._cancel_active(ctx)
                if policy == "manual" or outcome.meta.get("requires_manual"):
                    degraded.append("manual_intervention_required")
                    ctx.records[-1].degraded = degraded
                    self._abort(ctx, f"manual_intervention_required:{name}")
                else:
                    self._abort(ctx, f"step_{verdict.value}:{name}")
                break

        if self.rt.stop_event.is_set() and not ctx.abort:
            self._cancel_active(ctx)
            self._abort(ctx, "manual_stop")
        if ctx.abort:
            if ctx.state is not TaskState.ABORTED:
                ctx.transition(TaskState.ABORTED, reason=ctx.abort_reason or "aborted")
        else:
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
        remote_step = skill.name != "accept_order" and self.rt.cfg.impl_for("vla") == "remote"
        verdict = Verdict.UNKNOWN if remote_step and outcome.ok else self._judge(skill, outcome, ctx, degraded)
        if outcome.meta.get("failure_case") == "timeout" or "timeout" in str(outcome.error or ""):
            degraded.append("timeout")
        if self._needs_visual_monitor(skill, outcome, verdict):
            verdict = self._monitor_visual_completion(skill, ctx, outcome)
            if verdict is not Verdict.PASS:
                outcome.meta["requires_manual"] = True
                outcome.meta["recovery_exhausted"] = True
        elif verdict is Verdict.PASS:
            ctx.active_request_id = ""
            ctx.active_port = ""
        attempt_verdicts.append(verdict.value)
        return verdict

    def _run_with_degrade(self, skill: Skill, ctx: Ctx, *, max_retries: int | None = None):
        """执行、验收并按恢复策略处理调用失败，返回结果与尝试记录。"""
        max_retries = self.rt.cfg.degrade_retries if max_retries is None else max_retries
        degraded: list[str] = []
        attempt_verdicts: list[str] = []

        ctx.transition(TaskState.EXECUTING, reason="skill_execute", step=skill.name)
        outcome: StepOutcome | None = self._vla_preflight(skill, ctx)
        attempts = 0
        if outcome is not None:
            degraded.append("vla_not_ready")
        if outcome is None:
            outcome = self._execute_skill_with_watchdog(skill, ctx)
            attempts = 1
        ctx.transition(TaskState.VERIFYING, reason="measure_check", step=skill.name)
        verdict = self._verify_attempt(skill, ctx, outcome, degraded, attempt_verdicts)

        while True:
            if verdict is Verdict.PASS:
                break
            if ctx.abort or self.rt.stop_event.is_set():
                break
            if not self.rt.cfg.recovery_enabled:
                break

            # FAIL 和 UNKNOWN 统一交给 GPT；GPT 只能从 recovery.yaml 的候选动作中选择。
            self._refresh_diagnostic_observation(skill, ctx, outcome)
            diagnosis = self._diagnose(skill, ctx, outcome, verdict)
            outcome.meta["diagnosis"] = diagnosis
            action = str(diagnosis.get("action", "manual"))
            case = self.rt.cfg.recovery.get(str(diagnosis.get("case_id", "")), {})
            case_retries = int(case.get("max_retries", max_retries)) if isinstance(case, dict) else max_retries
            allowed_retries = min(max_retries, case_retries)

            if action in {"pass", "accept", "success"}:
                outcome.meta["gpt_override"] = True
                verdict = Verdict.PASS
                attempt_verdicts.append(Verdict.PASS.value)
                break

            if action in {"reobserve", "retry"} and attempts <= allowed_retries:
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
                ctx.transition(TaskState.RECOVERING, reason=f"{action}:{skill.name}", step=skill.name)
                degraded.append(f"{action}#{attempts}")
                ctx.transition(TaskState.EXECUTING, reason="recovery_execute", step=skill.name)
                outcome = self._vla_preflight(skill, ctx)
                if outcome is None:
                    outcome = self._execute_skill_with_watchdog(skill, ctx)
                attempts += 1
                ctx.transition(TaskState.VERIFYING, reason="recovery_measure_check", step=skill.name)
                verdict = self._verify_attempt(skill, ctx, outcome, degraded, attempt_verdicts)
                continue

            # 没有剩余恢复预算，或者 GPT 选择人工/终止；保留原始三态结果给上层。
            if action in {"manual", "abort", "stop"} or attempts > allowed_retries:
                outcome.meta["requires_manual"] = action == "manual" or attempts > allowed_retries
                outcome.meta["recovery_exhausted"] = attempts > allowed_retries
            break

        return outcome, verdict, attempts, degraded, attempt_verdicts

    @staticmethod
    def _failure_case(outcome, verdict: Verdict) -> str:
        if outcome.meta.get("failure_case"):
            return str(outcome.meta["failure_case"])
        error = str(outcome.error or "").lower()
        if "timeout" in error or "transport" in error or "cancel" in error:
            return "timeout"
        if "busy" in error or "not_ready" in error:
            return "service_busy"
        if verdict is Verdict.UNKNOWN:
            return "no_measure" if "measure" not in outcome.meta else "unknown_result"
        return "measure_mismatch" if "measure" in outcome.meta else "default_failure"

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
        allowed = set(case.get("actions", []))
        if not allowed:
            allowed = {"retry", "reobserve", "manual", "abort"}
        action = str(diagnosis.get("action", case.get("default_action", "manual")))
        accept_allowed = bool(case.get("allow_accept", False)) and self.rt.cfg.impl_for("vla") == "mock"
        if action in {"pass", "accept", "success"} and not accept_allowed:
            action = str(case.get("default_action", "manual"))
        if action not in allowed and not (accept_allowed and action in {"pass", "accept", "success"}):
            action = str(case.get("default_action", "manual"))
        # 配置的默认动作也必须过同一约束，不能通过 fallback 绕开视觉验收。
        if action in {"pass", "accept", "success"}:
            if not accept_allowed:
                action = "manual"
        elif action not in allowed:
            action = "manual"
        diagnosis["action"] = action
        return diagnosis

    def _ensure_station(self, skill: Skill, ctx: Ctx, timeout_s: float) -> list[str]:
        """检查当前位置，必要时导航；最终失败不下发 VLA 指令。"""
        events = []
        attempts = 0
        location = self._refresh_location(ctx, timeout_s)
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
            outcome = StepOutcome(ok=False, error=error, request_id=result.request_id,
                                  observation=ctx.observation,
                                  meta={"failure_case": self._nav_failure_case(result),
                                        "measure": {"station": result.station}})
            self._refresh_diagnostic_observation(skill, ctx, outcome)
            diagnosis = self._diagnose(skill, ctx, outcome, Verdict.FAIL)
            action = diagnosis.get("action", "manual")
            events.append(("location:gpt:" if attempts == 0 else "gpt:") + action)
            if attempts and outcome.meta["failure_case"] == "timeout":
                events.append("timeout")
            if action in {"retry", "reobserve"} and attempts < 2:
                attempts += 1
                result = self._navigate(skill, ctx, timeout_s)
                error = result.error
                if attempts == 1 or result.ok:
                    continue
            reason = (f"manual_intervention_required:{skill.name}"
                      if attempts == 0 or action in {"manual", "abort", "stop"}
                      else f"nav_failed:{skill.station}:{error}")
            ctx.record(StepRecord(step=skill.name, station=skill.station, verdict=Verdict.FAIL.value,
                                  timeout_s=ctx.step_timeout_s, nav_timeout_s=timeout_s, attempts=attempts,
                                  degraded=events, error=error, state=ctx.state.value, diagnosis=diagnosis,
                                  attempt_verdicts=[Verdict.FAIL.value]))
            self.rt.memory.bump(skill.name, Verdict.FAIL.value)
            self._abort(ctx, reason)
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
        if kind in {"timeout", "stopped"}:
            self._cancel_active(ctx)
        else:
            ctx.active_request_id = ""
            ctx.active_port = ""
        if kind == "result" and isinstance(value, NavResult):
            return value
        return NavResult(
            ok=False, request_id=request_id, station=skill.station,
            error="nav_timeout" if kind == "timeout" else f"nav_exception:{type(value).__name__}",
            meta={"failure_case": "timeout" if kind == "timeout" else "default_failure",
                  "timeout_s": timeout_s},
        )

    def _navigate(self, skill: Skill, ctx: Ctx, timeout_s: float):
        """单次导航和到位校验；失败后的重试由恢复策略决定。"""
        station_cfg = self.rt.cfg.stations.get(skill.station, {})
        ctx.transition(TaskState.NAVIGATING, reason="go_to", step=skill.name)
        status = self.rt.nav.status(timeout_s=max(min(timeout_s, 1.0), 0.001))
        if status.state not in {"idle", "ready"}:
            return NavResult(ok=False, request_id=status.request_id, station=skill.station,
                             error=status.error or "nav_busy")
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
        self._cancel_request("nav", nav.request_id)
        return nav

    def _refresh_location(self, ctx: Ctx, timeout_s: float):
        """读取当前位置并统一站点标识。"""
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
            return replace(
                location,
                ok=False,
                error="location_missing_station",
                meta={**location.meta, "failure_case": "default_failure"},
            )
        return location

    @staticmethod
    def _judge(skill: Skill, outcome, ctx: Ctx, degraded: list[str]) -> Verdict:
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
        ctx.abort = True
        ctx.abort_reason = reason
        ctx.transition(TaskState.ABORTED, reason=reason)
