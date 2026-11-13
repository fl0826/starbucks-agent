"""Skill 层：当前咖啡流程的步骤定义，每步一个契约。

一个 Skill 只回答四个问题：
    precond  做之前，条件满足吗？（纯规则，0 延迟）
    execute  怎么执行？（VLA / PLC / 导航 / 纯软件）
    oracle   怎么判定成了？（硬信号优先，返回三态）
    fallback 失败了降级到哪？（显式、有界）

新增/删除/调整步骤 = 改 ORDER 和 SKILLS，编排层不动。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .contracts import NavGoal, PlcCommand, Verdict, VlaRequest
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


# ------------------------------------------------------------------ oracle 工具
def _flag(key: str, *, want: bool = True):
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        if not out.ok:
            return Verdict.FAIL
        if out.meta.get("uncertain"):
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


def _pick_cup(ctx: Ctx, rt: Runtime) -> StepOutcome:
    r = rt.vla.infer(VlaRequest(step="pick_cup", task_token="pick_cup",
                                instruction="从杯架取一只空杯"))
    return StepOutcome(ok=r.ok, meta=r.meta, error=r.error)


def _label_cup(ctx: Ctx, rt: Runtime) -> StepOutcome:
    p = rt.plc.run(PlcCommand(step="label_cup", device="printer", action="apply_label",
                              params={"text": ctx.recipe.get("name", "coffee")}))
    return StepOutcome(ok=p.ok, meta=p.meta, error=p.error)


def _add_syrup(ctx: Ctx, rt: Runtime) -> StepOutcome:
    pumps = int(ctx.recipe.get("pumps", 2))
    p = rt.plc.run(PlcCommand(step="add_syrup", device="pump", action="dispense",
                              params={"pumps": pumps}))
    return StepOutcome(ok=p.ok, meta=p.meta, error=p.error)


def _brew(ctx: Ctx, rt: Runtime) -> StepOutcome:
    grams = float(ctx.recipe.get("grams", 18.0))
    p = rt.plc.run(PlcCommand(step="brew", device="brewer", action="start",
                              params={"grams": grams}))
    return StepOutcome(ok=p.ok, meta=p.meta, error=p.error)


def _add_water(ctx: Ctx, rt: Runtime) -> StepOutcome:
    ml = int(ctx.recipe.get("water_ml", 240))
    p = rt.plc.run(PlcCommand(step="add_water", device="brewer", action="dispense_water",
                              params={"ml": ml}))
    return StepOutcome(ok=p.ok, meta=p.meta, error=p.error)


def _add_milk(ctx: Ctx, rt: Runtime) -> StepOutcome:
    r = rt.vla.infer(VlaRequest(step="add_milk", task_token="add_milk",
                                instruction=f"拧开奶瓶盖并倒入 {ctx.recipe.get('milk_ml', 30)} ml 牛奶"))
    return StepOutcome(ok=r.ok, meta=r.meta, error=r.error)


def _add_ice(ctx: Ctx, rt: Runtime) -> StepOutcome:
    cubes = int(ctx.recipe.get("cubes", 4))
    if cubes <= 0:
        return StepOutcome(ok=True, meta={"measure": {"ice_skipped": True, "ice_cubes": 0}})
    p = rt.plc.run(PlcCommand(step="add_ice", device="ice_dispenser", action="dispense",
                              params={"cubes": cubes}))
    return StepOutcome(ok=p.ok, meta=p.meta, error=p.error)


def _ice_done(out: StepOutcome, ctx: Ctx) -> Verdict:
    if not out.ok:
        return Verdict.FAIL
    if out.meta.get("uncertain"):
        return Verdict.UNKNOWN
    expected = int(ctx.recipe.get("cubes", 4))
    measure = out.meta.get("measure", {})
    if expected <= 0:
        return Verdict.PASS if measure.get("ice_skipped") else Verdict.FAIL
    return Verdict.PASS if float(measure.get("ice_cubes", 0)) >= expected else Verdict.FAIL


def _seal_lid(ctx: Ctx, rt: Runtime) -> StepOutcome:
    p = rt.plc.run(PlcCommand(step="seal_lid", device="sealer", action="press"))
    return StepOutcome(ok=p.ok, meta=p.meta, error=p.error)


def _deliver(ctx: Ctx, rt: Runtime) -> StepOutcome:
    r = rt.vla.infer(VlaRequest(step="deliver", task_token="deliver",
                                instruction="把咖啡放到交付位"))
    return StepOutcome(ok=r.ok, meta=r.meta, error=r.error)


def _package(ctx: Ctx, rt: Runtime) -> StepOutcome:
    r = rt.vla.infer(VlaRequest(step="package", task_token="package",
                                instruction="把咖啡放进袋子，并放入吸管和纸巾"))
    return StepOutcome(ok=r.ok, meta=r.meta, error=r.error)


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
    ),
    "label_cup": Skill(
        name="label_cup", station="labeling",
        execute=_label_cup, oracle=_flag("label_ok"),
        irreversible=True,
    ),
    "add_syrup": Skill(
        name="add_syrup", station="syrup",
        execute=_add_syrup,
        oracle=lambda out, ctx: _at_least(
            "syrup_pumps", int(ctx.recipe.get("pumps", 2)))(out, ctx),
        irreversible=True,
    ),
    "brew": Skill(
        name="brew", station="brewer",
        execute=_brew, oracle=_at_least("coffee_g", 10.0),
    ),
    "add_water": Skill(
        name="add_water", station="brewer",
        execute=_add_water,
        oracle=lambda out, ctx: _at_least(
            "water_ml", int(ctx.recipe.get("water_ml", 240)))(out, ctx),
        irreversible=True,
    ),
    "add_milk": Skill(
        name="add_milk", station="milk",
        execute=_add_milk,
        oracle=lambda out, ctx: _at_least(
            "milk_ml", int(ctx.recipe.get("milk_ml", 30)))(out, ctx),
        need_review=True,
    ),
    "add_ice": Skill(
        name="add_ice", station="ice",
        execute=_add_ice, oracle=_ice_done,
    ),
    "seal_lid": Skill(
        name="seal_lid", station="sealer",
        execute=_seal_lid, oracle=_flag("lid_ok"),
        irreversible=True,
    ),
    "deliver": Skill(
        name="deliver", station="handoff",
        execute=_deliver, oracle=_flag("delivered"),
        fallback="none",
    ),
    "package": Skill(
        name="package", station="bagging",
        execute=_package, oracle=_flag("packaged"),
        fallback="none",
    ),
}

