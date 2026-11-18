"""解析订单，生成饮品计划，渲染指令并定义步骤验收。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .state import Ctx, Observation, Runtime, StepOutcome, Verdict, VlaRequest

if TYPE_CHECKING:
    from .config import Config


def _find_drink(text: str, drinks: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    candidates: list[tuple[str, dict[str, Any], str]] = []
    for drink_id, drink in drinks.items():
        names = [str(drink.get("name", drink_id)), *map(str, drink.get("aliases", []))]
        for name in names:
            if name and name in text:
                candidates.append((drink_id, drink, name))
    if not candidates:
        return None
    drink_id, drink, _ = max(candidates, key=lambda item: len(item[2]))
    return drink_id, drink


def _option_from_text(text: str, key: str, drink: dict[str, Any]) -> str | None:
    labels = drink.get("labels", {}).get(key, {})
    aliases = {str(label): str(value) for value, label in labels.items()}
    extra = {"serving": {"不加冰": "none", "冰": "standard", "冷": "standard"},
             "sweetness": {"不加糖": "none", "少糖": "3"}}
    aliases.update(extra.get(key, {}))
    match = max((label for label in aliases if label in text), key=len, default=None)
    return aliases.get(match)


def _matches_when(condition: dict[str, Any], selected: dict[str, str]) -> bool:
    for key, expected in condition.items():
        actual = selected.get(key)
        if isinstance(expected, dict) and "not" in expected:
            if actual == str(expected["not"]):
                return False
        elif actual != str(expected):
            return False
    return True


def _mapped_value(mapping: dict[Any, Any], key: str, default: Any = 0) -> Any:
    """兼容 YAML 将纯数字键解析为 int 的情况。"""
    for mapping_key, value in mapping.items():
        if str(mapping_key) == str(key):
            return value
    return default


def _compose_drink_recipe(drink_id: str, drink: dict[str, Any], selected: dict[str, str]) -> dict[str, Any]:
    """只用 YAML 计算数量和步骤，LLM 只能提供选项，不直接改配方。"""
    defaults = {str(k): str(v) for k, v in drink.get("defaults", {}).items()}
    size = str(selected.get("size", defaults.get("size", "medium")))
    sweetness = str(selected.get("sweetness", defaults.get("sweetness", "standard")))
    serving = str(selected.get("serving", defaults.get("serving", "hot")))
    if serving not in {"hot", "none", "less", "standard", "extra"}:
        serving = defaults.get("serving", "hot")
    temperature = "hot" if serving == "hot" else "iced"
    ice = "none" if temperature == "hot" else serving
    normalized = {"size": size, "sweetness": sweetness, "temperature": temperature,
                  "ice": ice, "serving": serving}
    size_data = drink.get("sizes", {}).get(size, {})
    pumps = _mapped_value(drink.get("sweetness_pumps", {}), sweetness)
    cubes = _mapped_value(drink.get("ice_cubes", {}), ice)
    recipe: dict[str, Any] = {
        "name": str(drink.get("name", drink_id)),
        "drink_id": drink_id,
        **normalized,
        "pumps": int(pumps),
        "cubes": int(cubes),
        "grams": float(size_data.get("espresso_grams", 18.0)),
        "espresso_shots": int(size_data.get("espresso_shots", 2)),
        "water_ml": int(size_data.get("water_ml", 0)),
        "milk_ml": int(size_data.get("milk_ml", 0)),
    }
    recipe["plan_steps"] = [
        dict(step) for step in drink.get("steps", [])
        if _matches_when(step.get("when", {}), normalized)
    ]
    for step in recipe["plan_steps"]:
        if step["id"] == "accept_order":
            step["station"] = ""
        elif "station" in drink:
            step.setdefault("station", drink["station"])
    return recipe


def _build_drink_recipe(text: str, drinks: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    found = _find_drink(text, drinks)
    if not found:
        return None
    drink_id, drink = found
    selected = {key: value for key in ("size", "serving", "sweetness")
                if (value := _option_from_text(text, key, drink)) is not None}
    return _compose_drink_recipe(drink_id, drink, selected)


def _find_structured_drink(parsed: dict[str, Any], drinks: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    candidate = str(parsed.get("drink_id", parsed.get("drink", "")))
    if candidate in drinks:
        return candidate, drinks[candidate]
    name = str(parsed.get("name", candidate))
    return _find_drink(name, drinks)


def resolve_recipe(text: str, parsed: dict[str, Any] | None,
                   catalog: dict[str, dict[str, Any]] | None = None,
                   drinks: dict[str, dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """将 LLM 识别的饮品选项与 YAML 配方合并为执行计划。"""
    drinks = drinks or {}
    parsed = parsed or {}
    found = _find_structured_drink(parsed, drinks) if parsed else None
    if found:
        drink_id, drink = found
        selected = {
            key: next((str(code) for code, label in drink.get("labels", {}).get(key, {}).items()
                       if str(parsed[key]) == label), str(parsed[key]))
            for key in ("size", "sweetness", "serving")
            if parsed.get(key) is not None
        }
        return _compose_drink_recipe(drink_id, drink, selected)
    return parse_local_recipe(text, catalog, drinks)


def parse_local_recipe(text: str, catalog: dict[str, dict[str, Any]] | None = None,
                drinks: dict[str, dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """从订单文字或预设名称读取本地配方。"""
    dynamic = _build_drink_recipe(text, drinks or {})
    if dynamic:
        return dynamic
    catalog = catalog or {}
    entry = catalog.get(text.strip())
    return dict(entry) if entry is not None else None


def render_instruction(step: str, cfg: Config, recipe: dict[str, Any], override: str = "") -> str:
    """按饮品覆盖或全局模板渲染；缺失和无效模板在执行前报错。"""
    if step == "accept_order":
        return ""
    template = override or cfg.instructions.get(step, "")
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"missing_instruction:{step}")
    values = {
        **recipe,
        "drink": recipe.get("name", "coffee"),
        "pumps": int(recipe.get("pumps", 2)),
        "cubes": int(recipe.get("cubes", 4)),
        "grams": f"{float(recipe.get('grams', 18.0)):g}",
        "ml": recipe.get("water_ml", 240) if step == "add_water" else recipe.get("milk_ml", 30),
    }
    try:
        rendered = template.format(**values)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"invalid_instruction:{step}:{exc}") from exc
    if not rendered.strip():
        raise ValueError(f"empty_instruction:{step}")
    return rendered


def _measurement_status(out: StepOutcome) -> Verdict | None:
    if not out.ok:
        return Verdict.FAIL
    if out.meta.get("uncertain") or "measure" not in out.meta:
        return Verdict.UNKNOWN
    return None


def _flag(key: str):
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        status = _measurement_status(out)
        if status is not None:
            return status
        return Verdict.PASS if bool(out.meta["measure"].get(key)) else Verdict.FAIL
    return oracle


def _at_least(key: str, minimum: float):
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        status = _measurement_status(out)
        if status is not None:
            return status
        try:
            value = float(out.meta["measure"].get(key, 0))
        except (TypeError, ValueError):
            return Verdict.UNKNOWN
        return Verdict.PASS if value >= minimum else Verdict.FAIL
    return oracle


@dataclass(frozen=True)
class Skill:
    name: str
    measure: str = ""
    quantity_key: str = ""
    minimum: float = 0
    station: str = ""          # 位置由饮品或单步配置提供
    irreversible: bool = False
    fallback: str = "retry"

    def execute(self, ctx: Ctx, rt: Runtime) -> StepOutcome:
        if self.name == "accept_order":
            ok = bool(ctx.recipe.get("name"))
            return StepOutcome(ok=ok, meta={"measure": {"recipe_ok": ok}},
                               error=None if ok else "recipe_missing")
        if self.name == "add_ice" and int(ctx.recipe.get("cubes", self.minimum)) <= 0:
            return StepOutcome(ok=True, meta={"measure": {"ice_skipped": True, "ice_cubes": 0}})
        instruction = ctx.instruction_override or render_instruction(self.name, rt.cfg, ctx.recipe)
        return _vla_step(ctx, rt, self.name, instruction)

    def oracle(self, out: StepOutcome, ctx: Ctx) -> Verdict:
        if self.name == "accept_order":
            return Verdict.PASS if out.ok else Verdict.FAIL
        if self.name == "add_ice" and int(ctx.recipe.get("cubes", self.minimum)) <= 0:
            return _flag("ice_skipped")(out, ctx)
        if self.quantity_key or self.minimum:
            minimum = float(ctx.recipe.get(self.quantity_key, self.minimum))
            return _at_least(self.measure, minimum)(out, ctx)
        return _flag(self.measure)(out, ctx)


def _vla_step(ctx: Ctx, rt: Runtime, step: str, instruction: str) -> StepOutcome:
    request_id = f"vla-{uuid.uuid4().hex}"
    ctx.current_instruction = instruction
    ctx.active_request_id = request_id
    ctx.active_port = "vla"
    if rt.stop_event.is_set():
        return StepOutcome(ok=False, error="manual_stop", request_id=request_id)
    request = VlaRequest(
        step=step, instruction=instruction, request_id=request_id,
    )
    result = rt.vla.infer(request)
    # 超时取消后，迟到响应不能覆盖新步骤的上下文。
    if ctx.active_request_id != request_id:
        return StepOutcome(ok=False, meta={"failure_case": "timeout"},
                           error="late_result_ignored", observation=ctx.observation,
                           request_id=request_id)
    # 接收响应不等于任务结束；会话保留到视觉通过或人工停止。
    observation = result.meta.get("observation")
    if isinstance(observation, dict):
        ctx.observation = Observation(
            images=dict(observation.get("images", {})),
            joints=list(observation.get("joints", [])),
            eef=dict(observation.get("eef", {})),
            measurements=dict(observation.get("measurements", observation.get("measure", {}))),
            step=step, source="vla",
        )
    return StepOutcome(ok=result.ok, meta=result.meta, error=result.error,
                       observation=ctx.observation,
                       request_id=request_id)


SKILLS = {skill.name: skill for skill in (
    Skill("accept_order"),
    Skill("prepare_cup", "cup_ready", irreversible=True),
    Skill("add_syrup", "syrup_pumps", "pumps", 2, irreversible=True),
    Skill("brew", "coffee_g", minimum=10),
    Skill("add_water", "water_ml", "water_ml", 240, irreversible=True),
    Skill("add_milk", "milk_ml", "milk_ml", 30),
    Skill("pour_coffee", "coffee_poured", irreversible=True),
    Skill("add_ice", "ice_cubes", "cubes", 4),
    Skill("seal_lid", "lid_ok", irreversible=True),
    Skill("package", "packaged", fallback="none"),
    Skill("deliver", "delivered", fallback="none"),
)}
