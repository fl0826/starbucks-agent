"""解析订单，生成饮品计划，渲染指令并定义步骤验收。"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .state import Ctx, Observation, Runtime, StepOutcome, Verdict, VlaRequest

if TYPE_CHECKING:
    from .config import Config


def _find_drink(text: str, drinks: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """在订单文字里找饮品。多个命中时取名称最长的那个，避免「拿铁」被「铁」抢先匹配。"""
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
    """从订单文字里抽取杯型/糖度/冷热，返回选项代码（small、3、hot…）。

    没提到就返回 None，交给饮品 YAML 的 defaults 补默认值。
    labels 里的中文名反过来就是关键词表，所以新增选项只需改 YAML。
    """
    labels = drink.get("labels", {}).get(key, {})
    aliases = {str(label): str(value) for value, label in labels.items()}
    if key == "sweetness" and re.search(r"(?:不(?:用|要|必|需(?:要)?)?|无需|别)(?:给我)?(?:再|另(?:外)?|额外)*(?:加|放|添)糖", text):
        return "none"
    if key == "serving" and re.search(r"(?:不(?:用|要|必|需(?:要)?)?|无需|别)(?:给我)?(?:再|另(?:外)?|额外)*(?:加|放)?冰", text):
        return "none"
    extra = {"serving": {"去冰": "none", "不加冰": "none", "冰": "standard", "冷": "standard"},
             "sweetness": {"无糖": "none", "不要糖": "none", "不额外加糖": "none",
                           "三分糖": "3", "少糖": "3", "半糖": "5", "五分糖": "5",
                           "七分糖": "7", "加糖": "standard", "全糖": "full", "多糖": "full"}}
    aliases.update(extra.get(key, {}))
    match = max((label for label in aliases if label in text), key=len, default=None)
    return aliases.get(match)


def _matches_when(condition: dict[str, Any], selected: dict[str, str]) -> bool:
    """判断某一步的 when 条件是否成立。

    支持两种写法：
        when: {temperature: iced}           只有冰饮才走这一步
        when: {sweetness: {not: none}}      只要不是无糖就走这一步
    """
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
    default_size = defaults.get("size", "medium")
    size = str(selected.get("size", default_size))
    sizes = drink.get("sizes", {})
    if sizes and size not in sizes:
        size = default_size
    default_sweetness = defaults.get("sweetness", "none")
    sweetness = str(selected.get("sweetness", default_sweetness))
    if sweetness not in {str(code) for code in drink.get("sweetness_pumps", {})}:
        sweetness = default_sweetness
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
    """只靠订单文字和 YAML 拼配方。

    LLM 不可用、或者跑 mock 时走这条路：识别饮品 → 抽选项 → 算用量 → 过滤步骤。
    找到饮品返回完整配方，找不到返回 None（上层会中止整单）。
    """
    found = _find_drink(text, drinks)
    if not found:
        return None
    drink_id, drink = found
    selected = {key: value for key in ("size", "serving", "sweetness")
                if (value := _option_from_text(text, key, drink)) is not None}
    return _compose_drink_recipe(drink_id, drink, selected)


def _find_structured_drink(parsed: dict[str, Any], drinks: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """把 LLM 返回的结构化结果对到饮品目录里的某一项。

    先按 drink_id 精确匹配；匹配不上再拿名称走一遍文字匹配（LLM 偶尔返回中文名）。
    """
    raw_candidate = parsed.get("drink_id")
    if raw_candidate is None:
        raw_candidate = parsed.get("drink")
    candidate = "" if raw_candidate is None else str(raw_candidate).strip()
    if candidate in drinks:
        return candidate, drinks[candidate]
    raw_name = parsed.get("name")
    name = candidate if raw_name is None else str(raw_name).strip()
    return _find_drink(name, drinks) if name else None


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
        if text.strip():
            # 明确的菜单选项以订单原文为准，避免模型给普通订单补糖。
            explicit = _option_from_text(text, "sweetness", drink)
            if explicit is not None:
                selected["sweetness"] = explicit
            elif not any(word in text.casefold() for word in ("糖", "甜", "泵", "sugar", "sweet", "syrup")):
                selected.pop("sweetness", None)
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


def render_instruction(step: str, cfg: Config, recipe: dict[str, Any], override: str = "",
                       *, station: str = "") -> str:
    """按饮品覆盖或全局模板渲染；缺失和无效模板在执行前报错。"""
    if step == "accept_order":
        return ""
    template = override or cfg.instructions.get(step, "")
    if not isinstance(template, str) or not template.strip():
        raise ValueError(f"missing_instruction:{step}")
    station_cfg = cfg.stations.get(station, {}) if station else {}
    station_name = str(station_cfg.get("name", station)) if isinstance(station_cfg, dict) else station
    values = {
        **recipe,
        "drink": recipe.get("name", "coffee"),
        "station": station,
        "station_name": station_name or station or "目标",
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
    """先处理「调用失败」和「判不了」两种确定情况。

    返回 None 表示情况不明确，调用方可继续按 measure 里的数值判定。
    """
    if not out.ok:
        return Verdict.FAIL
    if out.meta.get("uncertain") or "measure" not in out.meta:
        return Verdict.UNKNOWN
    return None


def _flag(key: str):
    """布尔型判据：measure[key] 为真才算通过（如 cup_ready、lid_ok）。"""
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        """缺 measure 或服务声明不确定时先返回 UNKNOWN，交给上层决定。"""
        status = _measurement_status(out)
        if status is not None:
            return status
        return Verdict.PASS if bool(out.meta["measure"].get(key)) else Verdict.FAIL
    return oracle


def _at_least(key: str, minimum: float):
    """数值型判据：measure[key] 达到阈值才算通过（如糖浆泵数、奶量毫升）。"""
    def oracle(out: StepOutcome, ctx: Ctx) -> Verdict:
        """阈值判断；measure 里不是数字时按未知处理，不当成失败。"""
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
    """一个制作步骤的静态定义：怎么判、判什么、失败了能不能重来。

    注意：这里只描述「一步是什么」，不描述「怎么推进」。
    真正的派发、等待、视觉验收、取消都在 engine.py。
    """

    name: str
    measure: str = ""          # 从响应 measure 里读哪个键
    quantity_key: str = ""     # 需要按配方动态取阈值时，配方里的字段名
    minimum: float = 0         # 没有 quantity_key 时的固定阈值
    station: str = ""          # 位置由饮品或单步配置提供
    irreversible: bool = False # 不可逆步骤：判不了就按失败处理
    fallback: str = "retry"

    def execute(self, ctx: Ctx, rt: Runtime) -> StepOutcome:
        """真正下发这一步。

        accept_order 是纯本地校验；零冰量直接本地跳过；其余都走 VLA。
        """
        if self.name == "accept_order":
            ok = bool(ctx.recipe.get("name"))
            return StepOutcome(ok=ok, meta={"measure": {"recipe_ok": ok}},
                               error=None if ok else "recipe_missing")
        if self.name == "navigate_to":
            return StepOutcome(ok=True, meta={"measure": {"arrived": True}, "nav_only": True})
        if self.name == "add_ice" and int(ctx.recipe.get("cubes", self.minimum)) <= 0:
            return StepOutcome(ok=True, meta={"measure": {"ice_skipped": True, "ice_cubes": 0}})
        instruction = ctx.instruction_override or render_instruction(
            self.name, rt.cfg, ctx.recipe, station=self.station
        )
        return _vla_step(ctx, rt, self.name, instruction)

    def oracle(self, out: StepOutcome, ctx: Ctx) -> Verdict:
        """按 measure 判定这一步成没成。

        注意：远程 VLA 模式下 engine 会跳过这里，直接走视觉验收；
        这套判据只在 mock 和开启恢复策略时才生效。
        """
        if self.name == "accept_order":
            return Verdict.PASS if out.ok else Verdict.FAIL
        if self.name == "add_ice" and int(ctx.recipe.get("cubes", self.minimum)) <= 0:
            return _flag("ice_skipped")(out, ctx)
        if self.quantity_key or self.minimum:
            minimum = float(ctx.recipe.get(self.quantity_key, self.minimum))
            return _at_least(self.measure, minimum)(out, ctx)
        return _flag(self.measure)(out, ctx)


def _vla_step(ctx: Ctx, rt: Runtime, step: str, instruction: str) -> StepOutcome:
    """把一步指令递给 VLA，并把当前请求登记到 ctx 上。

    这里只负责「递到」和「收下响应」，不判断动作是否完成——
    完成与否由 engine 的视觉验收决定。
    active_request_id 用于识别迟到响应：超时取消后回来的结果不能覆盖新步骤。
    """
    request_id = f"vla-{uuid.uuid4().hex}"
    ctx.current_instruction = instruction
    if rt.stop_event.is_set():
        return StepOutcome(ok=False, error="manual_stop", request_id=request_id)
    ctx.active_request_id = request_id
    ctx.active_port = "vla"
    # 登记后再复检一次 stop_event，闭合「刚检查完 stop_event 就触发急停」的竞态窗口。
    if rt.stop_event.is_set():
        ctx.active_request_id = ""
        ctx.active_port = ""
        return StepOutcome(ok=False, error="manual_stop", request_id=request_id)
    request = VlaRequest(
        step=step, instruction=instruction, request_id=request_id,
    )
    if rt.cfg.impl_for("vla") == "mock":
        quantity = {"add_syrup": "pumps", "add_milk": "milk_ml", "add_water": "water_ml",
                    "add_ice": "cubes", "brew": "grams"}.get(step)
        if quantity is not None and quantity in ctx.recipe:
            param = "ml" if quantity in {"milk_ml", "water_ml"} else quantity
            request.quantities = {param: ctx.recipe[quantity]}
    result = rt.vla.infer(request)
    # 若在派发期间触发了急停且主线程尚未取消，补发一次 cancel，避免 8001 卡在 inferencing。
    if rt.stop_event.is_set():
        if ctx.active_request_id == request_id:
            ctx.active_request_id = ""
            ctx.active_port = ""
        if result.ok:
            try:
                rt.vla.cancel(request_id)
            except Exception:
                pass
        return StepOutcome(ok=False, error="manual_stop", request_id=request_id,
                           observation=ctx.observation)
    # 超时取消后，迟到响应不能覆盖新步骤的上下文。
    if ctx.active_request_id != request_id:
        return StepOutcome(ok=False, meta={"failure_case": "timeout"},
                           error="late_result_ignored", observation=ctx.observation,
                           request_id=request_id)
    # 接收响应不等于任务结束；会话保留到视觉通过或人工停止。
    observation = result.meta.get("observation")
    if isinstance(observation, dict):
        ctx.observation = Observation(
            images=dict(observation.get("images") or {}),
            joints=list(observation.get("joints") or []),
            eef=dict(observation.get("eef") or {}),
            measurements=dict(observation.get("measurements") or observation.get("measure") or {}),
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
    Skill("navigate_to", "arrived", fallback="none"),
    Skill("package", "packaged", fallback="none"),
    Skill("deliver", "delivered", fallback="none"),
)}
