"""饮品目录、订单选项解析和动态制作计划。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .settings import load_settings


def load_drinks(directory: str | Path) -> dict[str, dict[str, Any]]:
    """加载 config/drinks 下的饮品定义。"""
    path = Path(directory)
    drinks: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return drinks
    for file in sorted(path.glob("*.y*ml")):
        data = load_settings(file)
        drink_id = str(data.get("id", file.stem))
        if data:
            drinks[drink_id] = data
    return drinks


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


def _select_option(text: str, key: str, default: str) -> str:
    if key == "size":
        if "大杯" in text:
            return "large"
        if "小杯" in text:
            return "small"
        if "中杯" in text:
            return "medium"
    elif key == "temperature":
        if "冰" in text or "冷" in text:
            return "iced"
        if "热" in text:
            return "hot"
    elif key == "ice":
        if "去冰" in text or "不加冰" in text:
            return "none"
        if "少冰" in text:
            return "less"
        if "多冰" in text:
            return "extra"
        if "正常冰" in text:
            return "standard"
    elif key == "sweetness":
        if "无糖" in text or "不加糖" in text:
            return "none"
        for label, value in (("三分糖", "3"), ("五分糖", "5"), ("七分糖", "7"),
                             ("全糖", "full"), ("少糖", "3")):
            if label in text:
                return value
    return default


def _select_serving(text: str, default: str = "hot") -> str:
    """合并冷热和冰量：热饮只有 hot，其余值都表示冰饮冰量。"""
    if "热" in text:
        return "hot"
    if "去冰" in text or "不加冰" in text:
        return "none"
    if "少冰" in text:
        return "less"
    if "多冰" in text:
        return "extra"
    if "冰" in text or "冷" in text:
        return "standard"
    return default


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
    return recipe


def _build_drink_recipe(text: str, drinks: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    found = _find_drink(text, drinks)
    if not found:
        return None
    drink_id, drink = found
    defaults = {str(k): str(v) for k, v in drink.get("defaults", {}).items()}
    if "serving" in drink.get("options", {}) or "serving" in defaults:
        serving = _select_serving(text, defaults.get("serving", "hot"))
        temperature = "hot" if serving == "hot" else "iced"
        ice = "none" if serving == "hot" else serving
    else:
        # 兼容旧饮品配置：仍接受分开的 temperature / ice 字段。
        temperature = _select_option(text, "temperature", defaults.get("temperature", "hot"))
        ice = _select_option(text, "ice", defaults.get("ice", "standard"))
    selected = {
        key: _select_option(text, key, defaults.get(key, "standard"))
        for key in ("size", "sweetness")
    }
    selected.update(temperature=temperature, ice=ice,
                    serving=("hot" if temperature == "hot" else ice))
    return _compose_drink_recipe(drink_id, drink, selected)


def _find_structured_drink(parsed: dict[str, Any], drinks: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    candidate = str(parsed.get("drink_id", parsed.get("drink", "")))
    if candidate in drinks:
        return candidate, drinks[candidate]
    name = str(parsed.get("name", candidate))
    return _find_drink(name, drinks)


def _canonical_option(key: str, value: Any) -> str:
    value = str(value)
    aliases = {
        "size": {"小杯": "small", "中杯": "medium", "大杯": "large"},
        "sweetness": {"无糖": "none", "三分糖": "3", "五分糖": "5", "七分糖": "7", "全糖": "full"},
        "serving": {"热": "hot", "去冰": "none", "少冰": "less", "正常冰": "standard", "多冰": "extra"},
    }
    return aliases.get(key, {}).get(value, value)


def resolve_recipe(text: str, parsed: dict[str, Any] | None,
                   catalog: dict[str, dict[str, Any]] | None = None,
                   drinks: dict[str, dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """把 LLM 的识别结果和本地 YAML 合并成唯一、可执行的订单计划。

    LLM 可以识别 drink_id/size/sweetness/serving；数量、条件步骤和默认值始终由 YAML 计算。
    这样 remote LLM 的提示词改变时，不会直接改变机器人执行配方。
    """
    drinks = drinks or {}
    parsed = parsed or {}
    found = _find_structured_drink(parsed, drinks) if parsed else None
    if found:
        drink_id, drink = found
        selected = {
            key: _canonical_option(key, parsed[key])
            for key in ("size", "sweetness", "serving")
            if parsed.get(key) is not None
        }
        # 兼容 LLM 返回 temperature + ice，而不是 serving。
        if "serving" not in selected:
            if str(parsed.get("temperature", "")) == "hot":
                selected["serving"] = "hot"
            elif parsed.get("ice") is not None:
                selected["serving"] = _canonical_option("serving", parsed["ice"])
        return _compose_drink_recipe(drink_id, drink, selected)
    return mock_recipe(text, catalog, drinks)


def mock_recipe(text: str, catalog: dict[str, dict[str, Any]] | None = None,
                drinks: dict[str, dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """优先按饮品 YAML 解析，找不到时再查兼容用的旧平面目录。"""
    dynamic = _build_drink_recipe(text, drinks or {})
    if dynamic:
        return dynamic
    catalog = catalog or {}
    name = text.strip()
    if name in catalog:
        return dict(catalog[name])
    return None
