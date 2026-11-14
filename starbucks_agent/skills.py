"""Skill 层：当前咖啡流程的步骤定义，每步一个契约。

一个 Skill 只回答四个问题：
    precond  做之前，条件满足吗？（纯规则，0 延迟）
    execute  怎么执行？（VLA / 导航 / 纯软件）
    oracle   怎么判定成了？（硬信号优先，返回三态）
    fallback 失败了降级到哪？（显式、有界）

新增/删除/调整步骤 = 改 ORDER 和 SKILLS，编排层不动。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .contracts import Observation, TaskState, Verdict, VlaRequest
from .runtime import Ctx, Runtime, StepOutcome


@dataclass(frozen=True)
class Skill:
    name: str
    station: str
    execute: Callable[[Ctx, Runtime], StepOutcome]
    oracle: Callable[[StepOutcome, Ctx], Verdict]
    irreversible: bool = False      # True => UNKNOWN 按 FAIL 处理（保守）
    need_review: bool = False       # True => UNKNOWN 才异步送 VLM
    fallback: str = "retry"         # retry | none
    audit: bool = False              # 是否允许按历史成功率降低 LLM 审计频率


# ------------------------------------------------------------------ oracle 工具
def _flag(key: str, *, want: bool = True):
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        if not out.ok:
            return Verdict.FAIL
        if out.meta.get("uncertain"):
            return Verdict.UNKNOWN
        if "measure" not in out.meta:
            return Verdict.UNKNOWN
        m = out.meta.get("measure", {})
        return Verdict.PASS if bool(m.get(key)) is want else Verdict.FAIL

    return oracle


def _at_least(key: str, minimum: float):
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        if not out.ok:
            return Verdict.FAIL
        if out.meta.get("uncertain"):
            return Verdict.UNKNOWN
        if "measure" not in out.meta:
            return Verdict.UNKNOWN
        m = out.meta.get("measure", {})
        return Verdict.PASS if float(m.get(key, 0)) >= minimum else Verdict.FAIL

    return oracle


def _always_pass(out: StepOutcome, ctx: Ctx) -> Verdict:
    return Verdict.PASS if out.ok else Verdict.FAIL


# ------------------------------------------------------------------ 各步实现
def _accept_order(ctx: Ctx, rt: Runtime) -> StepOutcome:
    """纯软件：配方已经在 ctx.recipe 里，这一步只做校验。"""
    ok = bool(ctx.recipe.get("name"))
    return StepOutcome(ok=ok, meta={"measure": {"recipe_ok": ok}},
                       error=None if ok else "recipe_missing")


def _instruction(rt: Runtime, step: str, fallback: str, **values: object) -> str:
    template = rt.cfg.instructions.get(step, fallback)
    try:
        return template.format(**values)
    except (KeyError, IndexError, ValueError):
        return fallback.format(**values)


def _pick_cup(ctx: Ctx, rt: Runtime) -> StepOutcome:
    return _vla_step(ctx, rt, "pick_cup", _instruction(rt, "pick_cup", "从杯架取一只空杯"))


def _vla_step(ctx: Ctx, rt: Runtime, step: str, instruction: str) -> StepOutcome:
    ctx.transition(TaskState.INFERENCING, reason="request_vla", step=step)
    observation = Observation(
        images=dict(ctx.observation.images),
        joints=list(ctx.observation.joints),
        eef=dict(ctx.observation.eef),
        measurements=dict(ctx.observation.measurements),
        step=ctx.observation.step,
        source=ctx.observation.source,
    )
    request = VlaRequest(
        step=step,
        task_token=step,
        instruction=instruction,
        observation=observation,
        horizon=int(getattr(rt.cfg, "vla_horizon", 16)),
    )
    r = rt.vla.infer(request)
    observation = r.meta.get("observation")
    if isinstance(observation, dict):
        ctx.observation = Observation(
            images=dict(observation.get("images", {})),
            joints=list(observation.get("joints", [])),
            eef=dict(observation.get("eef", {})),
            measurements=dict(observation.get("measurements", observation.get("measure", {}))),
            step=step,
            source="vla",
        )
    return StepOutcome(ok=r.ok, meta=r.meta, error=r.error,
                       observation=ctx.observation, chunk=r.chunk,
                       request_id=r.request_id)


def _label_cup(ctx: Ctx, rt: Runtime) -> StepOutcome:
    return _vla_step(ctx, rt, "label_cup", _instruction(
        rt, "label_cup", "打印并贴好 {drink} 杯贴", drink=ctx.recipe.get("name", "coffee")))


def _add_syrup(ctx: Ctx, rt: Runtime) -> StepOutcome:
    pumps = int(ctx.recipe.get("pumps", 2))
    return _vla_step(ctx, rt, "add_syrup", _instruction(
        rt, "add_syrup", "按配方加入 {pumps} 泵糖浆", pumps=pumps))


def _brew(ctx: Ctx, rt: Runtime) -> StepOutcome:
    grams = float(ctx.recipe.get("grams", 18.0))
    return _vla_step(ctx, rt, "brew", _instruction(
        rt, "brew", "操作咖啡机萃取 {grams} g 咖啡", grams=f"{grams:g}"))


def _add_water(ctx: Ctx, rt: Runtime) -> StepOutcome:
    ml = int(ctx.recipe.get("water_ml", 240))
    return _vla_step(ctx, rt, "add_water", _instruction(
        rt, "add_water", "操作咖啡机加入 {ml} ml 水", ml=ml))


def _add_milk(ctx: Ctx, rt: Runtime) -> StepOutcome:
    ml = ctx.recipe.get("milk_ml", 30)
    return _vla_step(ctx, rt, "add_milk", _instruction(
        rt, "add_milk", "拧开奶瓶盖并倒入 {ml} ml 牛奶", ml=ml))


def _add_ice(ctx: Ctx, rt: Runtime) -> StepOutcome:
    cubes = int(ctx.recipe.get("cubes", 4))
    if cubes <= 0:
        return StepOutcome(ok=True, meta={"measure": {"ice_skipped": True, "ice_cubes": 0}})
    return _vla_step(ctx, rt, "add_ice", _instruction(
        rt, "add_ice", "用铲子加入 {cubes} 块冰", cubes=cubes))


def _ice_done(out: StepOutcome, ctx: Ctx) -> Verdict:
    if not out.ok:
        return Verdict.FAIL
    if out.meta.get("uncertain"):
        return Verdict.UNKNOWN
    if "measure" not in out.meta:
        return Verdict.UNKNOWN
    expected = int(ctx.recipe.get("cubes", 4))
    measure = out.meta.get("measure", {})
    if expected <= 0:
        return Verdict.PASS if measure.get("ice_skipped") else Verdict.FAIL
    return Verdict.PASS if float(measure.get("ice_cubes", 0)) >= expected else Verdict.FAIL


def _seal_lid(ctx: Ctx, rt: Runtime) -> StepOutcome:
    return _vla_step(ctx, rt, "seal_lid", _instruction(rt, "seal_lid", "取杯盖并沿杯口压紧"))


def _deliver(ctx: Ctx, rt: Runtime) -> StepOutcome:
    return _vla_step(ctx, rt, "deliver", _instruction(rt, "deliver", "把咖啡放到交付位"))


def _package(ctx: Ctx, rt: Runtime) -> StepOutcome:
    return _vla_step(ctx, rt, "package", _instruction(
        rt, "package", "把咖啡放进袋子，并放入吸管和纸巾"))


# ------------------------------------------------------------------ 流程定义
ORDER: tuple[str, ...] = (
    "accept_order",
    "pick_cup",
    "label_cup",
    "add_syrup",
    "brew",
    "add_milk",
    "add_ice",
    "seal_lid",
    "deliver",
    "package",
)

SKILLS: dict[str, Skill] = {
    "accept_order": Skill(
        name="accept_order", station="counter",
        execute=_accept_order, oracle=_always_pass,
    ),
    "pick_cup": Skill(
        name="pick_cup", station="cup_stack",
        execute=_pick_cup, oracle=_flag("cup_in_hand"),
        audit=True,
    ),
    "label_cup": Skill(
        name="label_cup", station="labeling",
        execute=_label_cup, oracle=_flag("label_ok"),
        irreversible=True,
        audit=True,
    ),
    "add_syrup": Skill(
        name="add_syrup", station="syrup",
        execute=_add_syrup,
        oracle=lambda out, ctx: _at_least(
            "syrup_pumps", int(ctx.recipe.get("pumps", 2)))(out, ctx),
        irreversible=True,
        audit=True,
    ),
    "brew": Skill(
        name="brew", station="brewer",
        execute=_brew, oracle=_at_least("coffee_g", 10.0),
        audit=True,
    ),
    "add_water": Skill(
        name="add_water", station="brewer",
        execute=_add_water,
        oracle=lambda out, ctx: _at_least(
            "water_ml", int(ctx.recipe.get("water_ml", 240)))(out, ctx),
        irreversible=True,
        audit=True,
    ),
    "add_milk": Skill(
        name="add_milk", station="milk",
        execute=_add_milk,
        oracle=lambda out, ctx: _at_least(
            "milk_ml", int(ctx.recipe.get("milk_ml", 30)))(out, ctx),
        need_review=True,
        audit=True,
    ),
    "add_ice": Skill(
        name="add_ice", station="ice",
        execute=_add_ice, oracle=_ice_done,
        audit=True,
    ),
    "seal_lid": Skill(
        name="seal_lid", station="sealer",
        execute=_seal_lid, oracle=_flag("lid_ok"),
        irreversible=True,
        audit=True,
    ),
    "deliver": Skill(
        name="deliver", station="handoff",
        execute=_deliver, oracle=_flag("delivered"),
        fallback="none",
        audit=True,
    ),
    "package": Skill(
        name="package", station="bagging",
        execute=_package, oracle=_flag("packaged"),
        fallback="none",
        audit=True,
    ),
}

