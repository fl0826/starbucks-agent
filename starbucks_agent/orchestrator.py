"""编排层：状态机 + 降级 + 记账。

这是整个系统的核心，也是最不该让 LLM 碰的部分。

循环形状（每一步都一样）：
    前置检查 → 执行 → 三态判定 → 路由
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from typing import Any

from .contracts import NavGoal, Observation, TaskState, Verdict
from .runtime import Ctx, Runtime, StepRecord
from .skills import ORDER, SKILLS, Skill


class Orchestrator:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt

    # ------------------------------------------------------------------ 主流程
    def run_cup(self, order_text: str, cup_id: str) -> dict[str, Any]:
        cfg = self.rt.cfg
        self.rt.reset_episode()
        ctx = Ctx(cup_id=cup_id)
        ctx.started = time.perf_counter()
        ctx.transition(TaskState.RECEIVING, reason="order_received")
        try:
            ctx.observation = self.rt.vla.observe("order_start")
        except Exception:
            # 老的 VLA adapter 没有独立 observation endpoint 时仍可运行；
            # 第一次 infer 负责建立观测。
            ctx.observation = Observation(step="order_start", source="unavailable")
        ctx.recipe = self.rt.llm.parse_recipe(order_text) or {}
        summary: dict[str, Any] = {"cup": cup_id, "order": order_text, "ok": False}

        if not ctx.recipe.get("name"):
            self._abort(ctx, "recipe_not_found")

        ctx.transition(TaskState.PLANNING, reason="recipe_resolved")
        plan = ctx.recipe.get("plan_steps") or [
            {"id": name} for name in (cfg.workflow or ORDER)
        ]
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
                need_review=bool(step_cfg.get("need_review", skill.need_review)) if isinstance(step_cfg, dict) else skill.need_review,
            )
            max_retries = int(recovery.get("max_retries", cfg.degrade_retries))

            # 导航是横切的，放在编排层，不塞进 skill 里
            nav_degraded: list[str] = []
            if ctx.station != skill.station:
                nav, nav_attempts, nav_degraded = self._navigate_with_recovery(
                    skill, ctx, max_retries=int(getattr(cfg, "nav_retries", 1))
                )
                if not nav.ok:
                    ctx.record(StepRecord(
                        step=name, station=skill.station, verdict=Verdict.FAIL.value,
                        attempts=nav_attempts, degraded=nav_degraded,
                        error=nav.error, state=ctx.state.value,
                    ))
                    self._abort(ctx, f"nav_failed:{skill.station}:{nav.error}")
                    break
                ctx.station = nav.station

            t0 = time.perf_counter()
            outcome, verdict, attempts, degraded = self._run_with_degrade(
                skill, ctx, max_retries=max_retries
            )
            degraded = nav_degraded + degraded
            elapsed = time.perf_counter() - t0

            # 只有显式标记 need_review 的步骤才进入 GPT 复核队列。
            # 关键步骤的 UNKNOWN 已在 _judge 中转为 FAIL。
            if verdict is Verdict.UNKNOWN:
                if skill.need_review:
                    self.rt.reviews.put({
                        "cup": cup_id, "step": name,
                        "measure": outcome.meta.get("measure", {}),
                        "why": "oracle_could_not_decide",
                    })

            ctx.record(StepRecord(
                step=name, station=skill.station, verdict=verdict.value,
                attempts=attempts, degraded=degraded, elapsed_s=elapsed,
                error=outcome.error,
                state=ctx.state.value,
                diagnosis=dict(outcome.meta.get("diagnosis", {})),
            ))
            self.rt.memory.bump(name, verdict.value)

            if verdict is Verdict.FAIL:
                if policy == "manual":
                    degraded.append("manual_intervention_required")
                    ctx.records[-1].degraded = degraded
                    self._abort(ctx, f"manual_intervention_required:{name}")
                else:
                    self._abort(ctx, f"step_failed:{name}")
                break

        # 一杯结束：消化复核队列（不阻塞已经做完的这杯）
        reviews = self.rt.reviews.drain(self.rt.llm)
        if ctx.abort:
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
            reviews=reviews,
            calls={
                "vla": getattr(self.rt.vla, "calls", 0),
                "nav": getattr(self.rt.nav, "calls", 0),
                "llm": getattr(self.rt.llm, "calls", 0),
            },
        )
        return summary

    # -------------------------------------------------------------- 降级链
    def _run_with_degrade(self, skill: Skill, ctx: Ctx, *, max_retries: int | None = None):
        """返回 (outcome, verdict, attempts, degraded)。降级必须显式、有界。"""
        max_retries = self.rt.cfg.degrade_retries if max_retries is None else max_retries
        degraded: list[str] = []

        ctx.transition(TaskState.EXECUTING, reason="skill_execute", step=skill.name)
        outcome = skill.execute(ctx, self.rt)
        attempts = 1
        diagnosis: dict[str, Any] = {}
        ctx.transition(TaskState.OBSERVING, reason="action_observation_received", step=skill.name)
        ctx.transition(TaskState.VERIFYING, reason="measure_check", step=skill.name)
        verdict = self._judge(skill, outcome, ctx, degraded)

        # VLA 无法确认时由大脑诊断；明确 ok=false 则不重复问大脑，直接进入恢复。
        if verdict is Verdict.UNKNOWN:
            diagnosis = self._diagnose(skill, ctx, outcome)
            action = str(diagnosis.get("action", "retry"))
            outcome.meta["diagnosis"] = diagnosis
            if action in {"pass", "accept", "success"}:
                verdict = Verdict.PASS
            elif action in {"review", "defer"}:
                verdict = Verdict.UNKNOWN
            elif action in {"abort", "stop", "manual"}:
                verdict = Verdict.FAIL
            else:
                verdict = Verdict.FAIL
        elif verdict is Verdict.PASS and getattr(skill, "audit", False) and self.rt.memory.should_audit(skill.name, attempts):
            audit = self.rt.llm.review({
                "cup": ctx.cup_id, "step": skill.name,
                "measure": outcome.meta.get("measure", {}),
                "observation": asdict(outcome.observation) if outcome.observation else {},
                "reason": "periodic_success_audit",
            })
            outcome.meta["audit"] = audit
            if isinstance(audit, dict) and str(audit.get("verdict", "pass")) == "fail":
                verdict = Verdict.FAIL

        while verdict is Verdict.FAIL and skill.fallback == "retry" and attempts <= max_retries:
            ctx.transition(TaskState.RECOVERING, reason=f"retry:{skill.name}", step=skill.name)
            degraded.append(f"retry#{attempts}")
            ctx.transition(TaskState.EXECUTING, reason="retry_execute", step=skill.name)
            outcome = skill.execute(ctx, self.rt)
            attempts += 1
            ctx.transition(TaskState.OBSERVING, reason="retry_observation_received", step=skill.name)
            ctx.transition(TaskState.VERIFYING, reason="retry_measure_check", step=skill.name)
            verdict = self._judge(skill, outcome, ctx, degraded)
            if verdict is Verdict.UNKNOWN:
                diagnosis = self._diagnose(skill, ctx, outcome)
                outcome.meta["diagnosis"] = diagnosis
                action = str(diagnosis.get("action", "retry"))
                if action in {"pass", "accept", "success"}:
                    verdict = Verdict.PASS
                elif action not in {"review", "defer"}:
                    verdict = Verdict.FAIL

        return outcome, verdict, attempts, degraded

    def _diagnose(self, skill: Skill, ctx: Ctx, outcome) -> dict[str, Any]:
        """异常或无测量信号时才调用 GPT-6-Astra。"""
        try:
            return dict(self.rt.llm.diagnose({
                "cup": ctx.cup_id,
                "step": skill.name,
                "recipe": ctx.recipe,
                "error": outcome.error,
                "measure": outcome.meta.get("measure", {}),
                "observation": asdict(outcome.observation) if outcome.observation else {},
                "instruction": skill.name,
            }) or {})
        except Exception as exc:  # 诊断失败也不能绕过安全恢复
            return {"action": "retry", "reason": f"diagnose_error:{type(exc).__name__}"}

    def _navigate_with_recovery(self, skill: Skill, ctx: Ctx, *, max_retries: int):
        station_cfg = self.rt.cfg.stations.get(skill.station, {})
        station_name = str(station_cfg.get("name", skill.station))
        attempts = 0
        degraded: list[str] = []
        while True:
            attempts += 1
            ctx.transition(TaskState.NAVIGATING, reason="go_to", step=skill.name)
            nav = self.rt.nav.go_to(
                NavGoal(step=skill.name, station=station_name, metadata=station_cfg)
            )
            if nav.ok:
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
                return nav, attempts, degraded
            try:
                self.rt.nav.cancel(nav.request_id)
            except Exception:
                pass
            if attempts > max_retries:
                return nav, attempts, degraded
            degraded.append(f"nav_retry#{attempts}")
            ctx.transition(TaskState.RECOVERING, reason="navigation_retry", step=skill.name)

    @staticmethod
    def _judge(skill: Skill, outcome, ctx: Ctx, degraded: list[str]) -> Verdict:
        verdict = skill.oracle(outcome, ctx)
        # 不可逆步骤判不了 => 按失败处理。宁可停下来，也不要把糖浆泵错。
        if verdict is Verdict.UNKNOWN and skill.irreversible:
            degraded.append("unknown_on_irreversible")
            return Verdict.FAIL
        return verdict

    # ------------------------------------------------------------------ 中止
    def _abort(self, ctx: Ctx, reason: str) -> None:
        ctx.abort = True
        ctx.abort_reason = reason
        ctx.last_error = reason
        ctx.transition(TaskState.ABORTED, reason=reason)

