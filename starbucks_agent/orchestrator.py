"""编排层：状态机 + 降级 + 记账。

这是整个系统的核心，也是最不该让 LLM 碰的部分。

循环形状（每一步都一样）：
    前置检查 → 执行 → 三态判定 → 路由
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import asdict, replace
from typing import Any

from .contracts import NavGoal, NavResult, Observation, TaskState, Verdict
from .recipes import resolve_recipe
from .runtime import Ctx, Runtime, StepOutcome, StepRecord
from .skills import ORDER, SKILLS, Skill


class Orchestrator:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt

    @staticmethod
    def _set_step_deadline(ctx: Ctx, timeout_s: float) -> None:
        """为当前一次尝试设置单调时钟预算和远端绝对截止时间。"""
        timeout_s = max(0.001, float(timeout_s))
        ctx.step_timeout_s = timeout_s
        ctx.step_deadline_ms = int(time.time() * 1000 + timeout_s * 1000)

    def _cancel_active(self, ctx: Ctx) -> None:
        request_id = ctx.active_request_id
        port = ctx.active_port
        if not request_id:
            return
        try:
            if port == "vla":
                self.rt.vla.cancel(request_id)
            elif port == "nav":
                self.rt.nav.cancel(request_id)
        except Exception:
            # 取消失败仍然要把当前结果判为 timeout；远端服务必须自行保证 deadline。
            pass

    def _execute_skill_with_watchdog(self, skill: Skill, ctx: Ctx) -> StepOutcome:
        """执行一个 VLA chunk，并在本地预算耗尽时取消远端请求。

        HTTP adapter 自己也会发送 deadline_ms；这里再加一层本地 watchdog，
        防止服务不返回时 Agent 线程永久卡住。工作线程设为 daemon，迟到结果
        会在 _vla_step 中被 request_id 检查丢弃。
        """
        result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                result_queue.put(("result", skill.execute(ctx, self.rt)))
            except BaseException as exc:  # noqa: BLE001 - 转成步骤失败，不让主循环崩溃
                result_queue.put(("error", exc))

        worker_thread = threading.Thread(target=worker, name=f"skill-{skill.name}", daemon=True)
        started = time.perf_counter()
        worker_thread.start()
        worker_thread.join(timeout=max(0.001, ctx.step_timeout_s))
        if worker_thread.is_alive():
            request_id = ctx.active_request_id
            self._cancel_active(ctx)
            ctx.active_request_id = ""
            ctx.active_port = ""
            return StepOutcome(
                ok=False,
                meta={"failure_case": "timeout", "timeout_s": ctx.step_timeout_s},
                error="step_timeout",
                observation=ctx.observation,
                request_id=request_id,
            )

        try:
            kind, value = result_queue.get_nowait()
        except queue.Empty:
            ctx.active_request_id = ""
            ctx.active_port = ""
            return StepOutcome(
                ok=False,
                meta={"failure_case": "default_failure"},
                error="skill_no_result",
                observation=ctx.observation,
            )
        if kind == "error":
            self._cancel_active(ctx)
            ctx.active_request_id = ""
            ctx.active_port = ""
            return StepOutcome(
                ok=False,
                meta={"failure_case": "default_failure"},
                error=f"skill_exception:{type(value).__name__}",
                observation=ctx.observation,
            )
        if not isinstance(value, StepOutcome):
            ctx.active_request_id = ""
            ctx.active_port = ""
            return StepOutcome(
                ok=False,
                meta={"failure_case": "default_failure"},
                error="skill_invalid_result",
                observation=ctx.observation,
            )
        value.meta.setdefault("elapsed_s", round(time.perf_counter() - started, 4))
        return value

    def _vla_preflight(self, skill: Skill, ctx: Ctx) -> StepOutcome | None:
        """检查 VLA 是否可接收当前 instruction；状态异常也进入统一诊断。"""
        if skill.name == "accept_order":
            return None
        status = self.rt.vla.status(timeout_s=max(min(ctx.step_timeout_s, 1.0), 0.001))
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
        """异常路径尽量读取一帧新图，再交给 GPT；正常 PASS 不调用。"""
        try:
            fresh = self.rt.vla.observe(
                skill.name,
                timeout_s=max(min(ctx.step_timeout_s, 1.0), 0.001),
            )
        except Exception:
            return
        if fresh.source != "unavailable":
            ctx.observation = fresh
            outcome.observation = fresh
            outcome.meta["diagnostic_observation"] = True

    # ------------------------------------------------------------------ 主流程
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
            plan = ctx.recipe.get("plan_steps") or [
                {"id": name} for name in (cfg.workflow or ORDER)
            ]
        ctx.plan = [dict(step) if isinstance(step, dict) else {"id": str(step)} for step in plan]
        summary["recipe"] = dict(ctx.recipe)
        summary["plan"] = list(ctx.plan)
        summary["plan_source"] = "drink_yaml" if ctx.recipe.get("drink_id") else "configured_workflow"

        for step_cfg in plan:
            if ctx.abort:
                break
            if time.perf_counter() - ctx.started > cfg.cup_budget_s:
                self._abort(ctx, "cup_budget_exceeded")
                break

            name = step_cfg if isinstance(step_cfg, str) else str(step_cfg.get("id", ""))
            base_skill = SKILLS.get(name)
            skill = base_skill
            if skill is None:
                self._abort(ctx, f"unknown_skill:{name}")
                break

            recovery = step_cfg.get("recovery", {}) if isinstance(step_cfg, dict) else {}
            policy = str(recovery.get("policy", skill.fallback))
            skill = replace(
                skill,
                station=str(step_cfg.get("station", skill.station)) if isinstance(step_cfg, dict) else skill.station,
                fallback="retry" if policy == "retry" else "none",
                irreversible=bool(step_cfg.get("irreversible", skill.irreversible)) if isinstance(step_cfg, dict) else skill.irreversible,
            )
            max_retries = int(recovery.get("max_retries", cfg.degrade_retries))
            configured_step_timeout = cfg.step_timeouts.get(name, cfg.step_timeout_s)
            configured_nav_timeout = cfg.nav_timeouts.get(name, cfg.nav_timeout_s)
            step_timeout_s = float(
                step_cfg.get("timeout_s", configured_step_timeout)
                if isinstance(step_cfg, dict) else configured_step_timeout
            )
            nav_timeout_s = float(
                step_cfg.get("nav_timeout_s", configured_nav_timeout)
                if isinstance(step_cfg, dict) else configured_nav_timeout
            )
            ctx.current_instruction = ""
            ctx.instruction_override = str(step_cfg.get("instruction", "")) if isinstance(step_cfg, dict) else ""
            ctx.step_timeout_s = max(0.001, step_timeout_s)

            # 导航是横切的，放在编排层，不塞进 skill 里
            nav_degraded: list[str] = []
            location = self._refresh_location(ctx, nav_timeout_s)
            if not location.ok:
                # 位置查询失败也是本步骤的 FAIL，必须经过同一套 GPT 恢复策略。
                ctx.station = ""
                location_outcome = StepOutcome(
                    ok=False,
                    meta={"failure_case": self._nav_failure_case(location)},
                    error=location.error or "location_unavailable",
                    observation=ctx.observation,
                    request_id=location.request_id,
                )
                self._refresh_diagnostic_observation(skill, ctx, location_outcome)
                location_diagnosis = self._diagnose(skill, ctx, location_outcome, Verdict.FAIL)
                nav_degraded.append(f"location:gpt:{location_diagnosis.get('action', 'manual')}")
                if location_diagnosis.get("action") not in {"retry", "reobserve"}:
                    ctx.record(StepRecord(
                        step=name, station=skill.station, verdict=Verdict.FAIL.value,
                        instruction=ctx.current_instruction, timeout_s=step_timeout_s,
                        nav_timeout_s=nav_timeout_s,
                        attempts=0, degraded=nav_degraded,
                        error=location_outcome.error, state=ctx.state.value,
                        diagnosis=location_diagnosis,
                        attempt_verdicts=[Verdict.FAIL.value],
                    ))
                    self.rt.memory.bump(name, Verdict.FAIL.value)
                    self._abort(ctx, f"manual_intervention_required:{name}")
                    break

            if ctx.station != skill.station:
                nav, nav_attempts, nav_degraded = self._navigate_with_recovery(
                    # 导航失败先交给 GPT 和 recovery.yaml，不在编排器里盲目重试。
                    skill, ctx, max_retries=0, timeout_s=nav_timeout_s
                )
                if not nav.ok:
                    nav_outcome = StepOutcome(
                        ok=False,
                        meta={"failure_case": self._nav_failure_case(nav),
                              "measure": {"station": nav.station}},
                        error=nav.error,
                        observation=ctx.observation,
                        request_id=nav.request_id,
                    )
                    self._refresh_diagnostic_observation(skill, ctx, nav_outcome)
                    nav_diagnosis = self._diagnose(skill, ctx, nav_outcome, Verdict.FAIL)
                    nav_degraded.append(f"gpt:{nav_diagnosis.get('action', 'manual')}")
                    if nav.meta.get("failure_case") == "timeout" or "timeout" in str(nav.error or ""):
                        nav_degraded.append("timeout")
                    if nav_diagnosis.get("action") in {"retry", "reobserve"}:
                        extra_nav, extra_attempts, extra_degraded = self._navigate_with_recovery(
                            skill, ctx, max_retries=0, timeout_s=nav_timeout_s
                        )
                        nav = extra_nav
                        nav_attempts += extra_attempts
                        nav_degraded.extend(extra_degraded)
                    if nav.ok:
                        ctx.station = nav.station
                    else:
                        final_reason = (
                            f"manual_intervention_required:{name}"
                            if nav_diagnosis.get("action") in {"manual", "abort", "stop"}
                            else f"nav_failed:{skill.station}:{nav.error}"
                        )
                        ctx.record(StepRecord(
                            step=name, station=skill.station, verdict=Verdict.FAIL.value,
                            instruction=ctx.current_instruction, timeout_s=step_timeout_s,
                            nav_timeout_s=nav_timeout_s,
                            attempts=nav_attempts, degraded=nav_degraded,
                            error=nav.error, state=ctx.state.value,
                            diagnosis=nav_diagnosis,
                            attempt_verdicts=[Verdict.FAIL.value],
                        ))
                        self.rt.memory.bump(name, Verdict.FAIL.value)
                        self._abort(ctx, final_reason)
                        break
                else:
                    ctx.station = nav.station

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
                attempts=attempts, degraded=degraded, elapsed_s=elapsed,
                error=outcome.error,
                state=ctx.state.value,
                diagnosis=dict(outcome.meta.get("diagnosis", {})),
                attempt_verdicts=attempt_verdicts,
            ))
            for attempt_verdict in attempt_verdicts or [verdict.value]:
                self.rt.memory.bump(name, attempt_verdict)

            if verdict in {Verdict.FAIL, Verdict.UNKNOWN}:
                if policy == "manual" or outcome.meta.get("requires_manual"):
                    degraded.append("manual_intervention_required")
                    ctx.records[-1].degraded = degraded
                    self._abort(ctx, f"manual_intervention_required:{name}")
                else:
                    self._abort(ctx, f"step_{verdict.value}:{name}")
                break

        # UNKNOWN 不会被放进后置队列：第一版必须在当前步骤内诊断或暂停。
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

    # -------------------------------------------------------------- 降级链
    def _run_with_degrade(self, skill: Skill, ctx: Ctx, *, max_retries: int | None = None):
        """返回 (outcome, verdict, attempts, degraded, attempt_verdicts)。

        对外只有 PASS/FAIL/UNKNOWN 三态；FAIL 和 UNKNOWN 都必须先经过
        recovery.yaml + GPT 选择，不能仅因为 VLA 返回了 ok 就直接跳步。
        """
        max_retries = self.rt.cfg.degrade_retries if max_retries is None else max_retries
        degraded: list[str] = []
        attempt_verdicts: list[str] = []

        ctx.transition(TaskState.EXECUTING, reason="skill_execute", step=skill.name)
        outcome: StepOutcome | None = self._vla_preflight(skill, ctx)
        attempts = 0
        if outcome is not None:
            degraded.append("vla_not_ready")
        if outcome is None:
            self._set_step_deadline(ctx, ctx.step_timeout_s)
            outcome = self._execute_skill_with_watchdog(skill, ctx)
            attempts = 1
        ctx.transition(TaskState.VERIFYING, reason="measure_check", step=skill.name)
        verdict = self._judge(skill, outcome, ctx, degraded)
        if outcome.meta.get("failure_case") == "timeout" or "timeout" in str(outcome.error or ""):
            degraded.append("timeout")
        attempt_verdicts.append(verdict.value)

        while True:
            if verdict is Verdict.PASS:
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
                    try:
                        refreshed = self.rt.vla.observe(
                            skill.name,
                            timeout_s=max(min(ctx.step_timeout_s, 1.0), 0.001),
                        )
                        if refreshed.source != "unavailable":
                            ctx.observation = refreshed
                    except Exception:
                        degraded.append("reobserve_unavailable")
                ctx.transition(TaskState.RECOVERING, reason=f"{action}:{skill.name}", step=skill.name)
                degraded.append(f"{action}#{attempts}")
                ctx.transition(TaskState.EXECUTING, reason="recovery_execute", step=skill.name)
                self._set_step_deadline(ctx, ctx.step_timeout_s)
                outcome = self._vla_preflight(skill, ctx)
                if outcome is None:
                    outcome = self._execute_skill_with_watchdog(skill, ctx)
                attempts += 1
                ctx.transition(TaskState.VERIFYING, reason="recovery_measure_check", step=skill.name)
                verdict = self._judge(skill, outcome, ctx, degraded)
                if outcome.meta.get("failure_case") == "timeout" or "timeout" in str(outcome.error or ""):
                    degraded.append("timeout")
                attempt_verdicts.append(verdict.value)
                continue

            # 没有剩余恢复预算，或者 GPT 选择人工/终止；保留原始三态结果给上层。
            if action in {"manual", "abort", "stop"} or attempts > allowed_retries:
                outcome.meta["requires_manual"] = action == "manual" or attempts > allowed_retries
                outcome.meta["recovery_exhausted"] = attempts > allowed_retries
            break

        return outcome, verdict, attempts, degraded, attempt_verdicts

    def _failure_case(self, skill: Skill, outcome, verdict: Verdict) -> str:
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
        case_id = self._failure_case(skill, outcome, verdict)
        case = self.rt.cfg.recovery.get(case_id, self.rt.cfg.recovery.get("default_failure", {}))
        if not isinstance(case, dict):
            case = {}
        payload = {
            "cup": ctx.cup_id,
            "step": skill.name,
            "verdict": verdict.value,
            "case_id": case_id,
            "case": case,
            "recovery_catalog": self.rt.cfg.recovery,
            "allowed_actions": case.get("actions", ["retry", "manual", "abort"]),
            "recipe": ctx.recipe,
            "plan": ctx.plan,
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
        accept_allowed = bool(case.get("allow_accept", False))
        if action in {"pass", "accept", "success"} and not accept_allowed:
            action = str(case.get("default_action", "manual"))
        if action not in allowed and not (accept_allowed and action in {"pass", "accept", "success"}):
            action = str(case.get("default_action", "manual"))
        diagnosis["action"] = action
        return diagnosis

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
        result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                result_queue.put(("result", self.rt.nav.go_to(goal)))
            except BaseException as exc:  # noqa: BLE001
                result_queue.put(("error", exc))

        worker_thread = threading.Thread(target=worker, name=f"nav-{skill.name}", daemon=True)
        worker_thread.start()
        worker_thread.join(timeout=max(0.001, timeout_s))
        if worker_thread.is_alive():
            self._cancel_active(ctx)
            ctx.active_request_id = ""
            ctx.active_port = ""
            return NavResult(ok=False, request_id=request_id, station=skill.station,
                             error="nav_timeout", meta={"failure_case": "timeout",
                                                          "timeout_s": timeout_s})

        ctx.active_request_id = ""
        ctx.active_port = ""
        try:
            kind, value = result_queue.get_nowait()
        except queue.Empty:
            return NavResult(ok=False, request_id=request_id, station=skill.station,
                             error="nav_no_result", meta={"failure_case": "default_failure"})
        if kind == "error" or not isinstance(value, NavResult):
            return NavResult(ok=False, request_id=request_id, station=skill.station,
                             error=f"nav_exception:{type(value).__name__}",
                             meta={"failure_case": "default_failure"})
        return value

    def _navigate_with_recovery(self, skill: Skill, ctx: Ctx, *, max_retries: int,
                                timeout_s: float):
        station_cfg = self.rt.cfg.stations.get(skill.station, {})
        attempts = 0
        degraded: list[str] = []
        while True:
            attempts += 1
            ctx.transition(TaskState.NAVIGATING, reason="go_to", step=skill.name)
            status = self.rt.nav.status(timeout_s=max(min(timeout_s, 1.0), 0.001))
            if status.state not in {"idle", "ready"}:
                nav = NavResult(ok=False, request_id=status.request_id,
                                station=skill.station,
                                error=status.error or "nav_busy")
                if attempts > max_retries:
                    return nav, attempts, degraded
                degraded.append(f"nav_not_ready#{attempts}")
                ctx.transition(TaskState.RECOVERING, reason="navigation_not_ready", step=skill.name)
                continue
            nav = self._navigate_once(skill, ctx, station_cfg, timeout_s)
            expected_station_names = {
                skill.station,
                str(station_cfg.get("name", "")),
            }
            if nav.ok and nav.station and str(nav.station) in expected_station_names:
                measurements = dict(ctx.observation.measurements)
                measurements["station"] = nav.station
                eef = dict(ctx.observation.eef)
                eef["pose"] = list(nav.pose)
                ctx.observation = Observation(
                    images=dict(ctx.observation.images),
                    joints=list(ctx.observation.joints),
                    measurements=measurements,
                    eef=eef,
                    step=skill.name,
                    source="navigation",
                )
                return replace(nav, station=skill.station), attempts, degraded
            if nav.ok:
                nav = replace(
                    nav,
                    ok=False,
                    error="nav_wrong_station" if nav.station else "nav_missing_station",
                    meta={**nav.meta, "failure_case": "nav_failure"},
                )
            try:
                self.rt.nav.cancel(nav.request_id)
            except Exception:
                pass
            if attempts > max_retries:
                return nav, attempts, degraded
            degraded.append(f"nav_retry#{attempts}")
            ctx.transition(TaskState.RECOVERING, reason="navigation_retry", step=skill.name)

    def _refresh_location(self, ctx: Ctx, timeout_s: float | None = None):
        """每杯开始和每个步骤前读取一次真实当前位置。"""
        budget = ctx.step_timeout_s if timeout_s is None else timeout_s
        location = self.rt.nav.current_location(
            timeout_s=max(min(float(budget), 1.0), 0.001)
        )
        if location.ok and location.station:
            station = str(location.station)
            for key, cfg in self.rt.cfg.stations.items():
                if station == key or station == str(cfg.get("name", "")):
                    station = key
                    break
            ctx.station = station
            ctx.observation = Observation(
                images=dict(ctx.observation.images),
                joints=list(ctx.observation.joints),
                measurements={**ctx.observation.measurements, "station": station},
                eef={**ctx.observation.eef, "pose": list(location.pose)},
                step=ctx.observation.step,
                source="navigation",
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
        # 不可逆步骤判不了必须升级给 GPT；GPT 只能选择重试/人工介入，不能静默放行。
        if verdict is Verdict.UNKNOWN and skill.irreversible:
            degraded.append("unknown_on_irreversible")
        return verdict

    # ------------------------------------------------------------------ 中止
    def _abort(self, ctx: Ctx, reason: str) -> None:
        ctx.abort = True
        ctx.abort_reason = reason
        ctx.last_error = reason
        ctx.transition(TaskState.ABORTED, reason=reason)

