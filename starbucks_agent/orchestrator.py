"""编排层：状态机 + 降级 + 记账。

这是整个系统的核心，也是最不该让 LLM 碰的部分。

循环形状（每一步都一样）：
    前置检查 → 执行 → 三态判定 → 路由
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from typing import Any

from .contracts import NavGoal, Verdict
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
        ctx.recipe = self.rt.llm.parse_recipe(order_text) or {}
        summary: dict[str, Any] = {"cup": cup_id, "order": order_text, "ok": False}

        if not ctx.recipe.get("name"):
            self._abort(ctx, "recipe_not_found")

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
            if ctx.station != skill.station:
                station_cfg = cfg.stations.get(skill.station, {})
                station_name = str(station_cfg.get("name", skill.station))
                nav = self.rt.nav.go_to(
                    NavGoal(step=name, station=station_name, metadata=station_cfg)
                )
                if not nav.ok:
                    self._abort(ctx, f"nav_failed:{station_name}:{nav.error}")
                    break
                ctx.station = nav.station

            t0 = time.perf_counter()
            outcome, verdict, attempts, degraded = self._run_with_degrade(
                skill, ctx, max_retries=max_retries
            )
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

        summary.update(
            ok=not ctx.abort,
            abort_reason=ctx.abort_reason,
            elapsed_s=round(time.perf_counter() - ctx.started, 3),
            steps=[asdict(r) for r in ctx.records],
            reviews=reviews,
            calls={
                "vla": getattr(self.rt.vla, "calls", 0),
                "nav": getattr(self.rt.nav, "calls", 0),
                "plc": getattr(self.rt.plc, "calls", 0),
                "llm": getattr(self.rt.llm, "calls", 0),
            },
        )
        return summary

    # -------------------------------------------------------------- 降级链
    def _run_with_degrade(self, skill: Skill, ctx: Ctx, *, max_retries: int | None = None):
        """返回 (outcome, verdict, attempts, degraded)。降级必须显式、有界。"""
        max_retries = self.rt.cfg.degrade_retries if max_retries is None else max_retries
        degraded: list[str] = []

        outcome = skill.execute(ctx, self.rt)
        attempts = 1
        verdict = self._judge(skill, outcome, ctx, degraded)

        while verdict is Verdict.FAIL and skill.fallback == "retry" and attempts <= max_retries:
            degraded.append(f"retry#{attempts}")
            outcome = skill.execute(ctx, self.rt)
            attempts += 1
            verdict = self._judge(skill, outcome, ctx, degraded)

        return outcome, verdict, attempts, degraded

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

