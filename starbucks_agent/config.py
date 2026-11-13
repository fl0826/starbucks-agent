"""配置：实现选择 + 端点 + 预算。

真服务上线那天，只需要改环境变量，代码一行不动：

    COFFEE_IMPL=remote              # 全局切到真服务
    COFFEE_VLA_IMPL=remote          # 也可以只切某一个端口
    COFFEE_LLM_IMPL=mock            # 联调导航/VLA 时让 LLM 留在本地
    COFFEE_VLA_URL=http://10.0.0.11:8001
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .recipes import load_drinks
from .settings import default_config_path, load_settings


VALID_IMPLS = frozenset({"mock", "remote"})


@dataclass(frozen=True)
class Endpoints:
    vla: str = "http://127.0.0.1:8001"
    nav: str = "http://127.0.0.1:8002"
    plc: str = "http://127.0.0.1:8003"
    llm: str = "http://127.0.0.1:8004"

    @classmethod
    def from_env(cls, services: dict[str, Any] | None = None) -> "Endpoints":
        d = cls()
        services = services or {}
        return cls(
            vla=os.environ.get("COFFEE_VLA_URL", services.get("vla", {}).get("url", d.vla)),
            nav=os.environ.get("COFFEE_NAV_URL", services.get("nav", {}).get("url", d.nav)),
            plc=os.environ.get("COFFEE_PLC_URL", services.get("plc", {}).get("url", d.plc)),
            llm=os.environ.get("COFFEE_LLM_URL", services.get("llm", {}).get("url", d.llm)),
        )


@dataclass(frozen=True)
class Config:
    impl: str = "mock"                       # mock | remote
    impl_overrides: dict[str, str] = field(default_factory=dict)
    request_impl_overrides: dict[str, str] = field(default_factory=dict)
    endpoints: Endpoints = field(default_factory=Endpoints)

    timeout_s: float = 5.0                   # 单次调用超时
    cup_budget_s: float = 120.0              # 一杯的总预算，超了就 abort

    mock_latency_ms: float = 50.0            # mock 的模拟延迟（很重要，见 README）
    degrade_retries: int = 1                 # 同一步重试次数
    workflow: tuple[str, ...] = ()           # 空值表示使用代码内置流程
    stations: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipes: dict[str, dict[str, Any]] = field(default_factory=dict)
    scene: dict[str, Any] = field(default_factory=dict)
    drinks: dict[str, dict[str, Any]] = field(default_factory=dict)
    llm_model: str = "gpt-6-astra"
    llm_api_key: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"

    def __post_init__(self) -> None:
        invalid = [
            self.impl,
            *self.impl_overrides.values(),
            *self.request_impl_overrides.values(),
        ]
        bad = [value for value in invalid if value not in VALID_IMPLS]
        if bad:
            raise ValueError(f"invalid implementation {bad[0]!r}; expected mock or remote")

    @classmethod
    def from_env(cls, config_path: str | None = None) -> "Config":
        selected_path = Path(config_path or os.environ.get("COFFEE_CONFIG") or default_config_path())
        settings = load_settings(selected_path)
        runtime = settings.get("runtime", {})
        llm = settings.get("services", {}).get("llm", {})
        impl_overrides = runtime.get("impl_overrides", {}) or {}
        scene_path = Path(settings.get("scene_file", "scene.yaml"))
        if not scene_path.is_absolute():
            scene_path = selected_path.parent / scene_path
        scene = load_settings(scene_path)
        drinks_path = Path(settings.get("drinks_dir", "drinks"))
        if not drinks_path.is_absolute():
            drinks_path = selected_path.parent / drinks_path
        drinks = load_drinks(drinks_path)
        api_key_env = os.environ.get("COFFEE_LLM_API_KEY_ENV", llm.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get("COFFEE_LLM_API_KEY")
        if api_key is None:
            api_key = llm.get("api_key") or os.environ.get(api_key_env, "")
        return cls(
            impl=os.environ.get("COFFEE_IMPL", runtime.get("impl", "mock")),
            impl_overrides=dict(impl_overrides),
            endpoints=Endpoints.from_env(settings.get("services", {})),
            timeout_s=float(os.environ.get("COFFEE_TIMEOUT_S", runtime.get("timeout_s", 5.0))),
            cup_budget_s=float(os.environ.get("COFFEE_CUP_BUDGET_S", runtime.get("cup_budget_s", 120.0))),
            mock_latency_ms=float(os.environ.get("COFFEE_MOCK_LATENCY_MS", runtime.get("mock_latency_ms", 50.0))),
            degrade_retries=int(os.environ.get("COFFEE_DEGRADE_RETRIES", runtime.get("degrade_retries", 1))),
            workflow=tuple(settings.get("workflow", {}).get("steps", ())),
            stations=scene.get("stations", settings.get("stations", {})),
            recipes=settings.get("recipes", {}),
            scene=scene,
            drinks=drinks,
            llm_model=os.environ.get("COFFEE_LLM_MODEL", llm.get("model", "gpt-6-astra")),
            llm_api_key=api_key,
            llm_api_key_env=api_key_env,
        )

    def impl_for(self, port: str) -> str:
        """按端口解析实现，支持单独覆盖。"""
        value = os.environ.get(
            f"COFFEE_{port.upper()}_IMPL",
            self.impl_overrides.get(port, self.impl),
        )
        value = self.request_impl_overrides.get(port, value)
        if value not in VALID_IMPLS:
            raise ValueError(f"invalid implementation {value!r}; expected mock or remote")
        return value

