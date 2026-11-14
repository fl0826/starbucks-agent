"""配置：实现选择 + 端点 + 预算。

真服务联调时优先修改 config/default.yaml；环境变量只用于临时覆盖：

    runtime:
      impl: remote
      # impl_overrides:
      #   nav: remote
      #   llm: mock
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
    llm: str = "http://127.0.0.1:8004"

    @classmethod
    def from_env(cls, services: dict[str, Any] | None = None) -> "Endpoints":
        d = cls()
        services = services or {}
        return cls(
            vla=os.environ.get("COFFEE_VLA_URL", services.get("vla", {}).get("url", d.vla)),
            nav=os.environ.get("COFFEE_NAV_URL", services.get("nav", {}).get("url", d.nav)),
            llm=os.environ.get("COFFEE_LLM_URL", services.get("llm", {}).get("url", d.llm)),
        )


@dataclass(frozen=True)
class Config:
    impl: str = "mock"                       # mock | remote
    impl_overrides: dict[str, str] = field(default_factory=dict)
    request_impl_overrides: dict[str, str] = field(default_factory=dict)
    endpoints: Endpoints = field(default_factory=Endpoints)

    timeout_s: float = 5.0                   # 单次调用超时
    step_timeout_s: float = 30.0             # 单个 VLA 步骤的 watchdog 预算
    nav_timeout_s: float = 30.0              # 单次导航的 watchdog 预算
    step_timeouts: dict[str, float] = field(default_factory=dict)  # 按步骤覆盖 VLA 预算
    nav_timeouts: dict[str, float] = field(default_factory=dict)    # 按步骤覆盖导航预算
    cup_budget_s: float = 120.0              # 一杯的总预算，超了就 abort
    vla_horizon: int = 8                     # 每次只执行短 chunk，执行后重新观测
    order_retries: int = 0                   # 整单失败后的自动重排队次数
    pause_on_order_failure: bool = True      # 失败订单暂停队列

    mock_latency_ms: float = 50.0            # mock 的模拟延迟（很重要，见 README）
    degrade_retries: int = 1                 # 同一步重试次数
    workflow: tuple[str, ...] = ()           # 空值表示使用代码内置流程
    stations: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipes: dict[str, dict[str, Any]] = field(default_factory=dict)
    scene: dict[str, Any] = field(default_factory=dict)
    drinks: dict[str, dict[str, Any]] = field(default_factory=dict)
    recovery: dict[str, dict[str, Any]] = field(default_factory=dict)
    vla_model: str = "single-vla-placeholder"
    llm_model: str = "gpt-6-astra"
    llm_api_key: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    instructions: dict[str, str] = field(default_factory=dict)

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
        vla = settings.get("services", {}).get("vla", {})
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
        recovery_path = Path(settings.get("recovery_file", "recovery.yaml"))
        if not recovery_path.is_absolute():
            recovery_path = selected_path.parent / recovery_path
        recovery_settings = load_settings(recovery_path)
        api_key_env = os.environ.get("COFFEE_LLM_API_KEY_ENV", llm.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get("COFFEE_LLM_API_KEY")
        if api_key is None:
            api_key = llm.get("api_key") or os.environ.get(api_key_env, "")
        return cls(
            impl=os.environ.get("COFFEE_IMPL", runtime.get("impl", "mock")),
            impl_overrides=dict(impl_overrides),
            endpoints=Endpoints.from_env(settings.get("services", {})),
            timeout_s=float(os.environ.get("COFFEE_TIMEOUT_S", runtime.get("timeout_s", 5.0))),
            step_timeout_s=float(os.environ.get("COFFEE_STEP_TIMEOUT_S", runtime.get("step_timeout_s", 30.0))),
            nav_timeout_s=float(os.environ.get("COFFEE_NAV_TIMEOUT_S", runtime.get("nav_timeout_s", 30.0))),
            step_timeouts={str(k): float(v) for k, v in (runtime.get("step_timeouts", {}) or {}).items()},
            nav_timeouts={str(k): float(v) for k, v in (runtime.get("nav_timeouts", {}) or {}).items()},
            cup_budget_s=float(os.environ.get("COFFEE_CUP_BUDGET_S", runtime.get("cup_budget_s", 120.0))),
            vla_horizon=int(os.environ.get("COFFEE_VLA_HORIZON", runtime.get("vla_horizon", 8))),
            order_retries=int(os.environ.get("COFFEE_ORDER_RETRIES", runtime.get("order_retries", 0))),
            pause_on_order_failure=str(os.environ.get("COFFEE_PAUSE_ON_ORDER_FAILURE", runtime.get("pause_on_order_failure", True))).lower() in {"1", "true", "yes", "on"},
            mock_latency_ms=float(os.environ.get("COFFEE_MOCK_LATENCY_MS", runtime.get("mock_latency_ms", 50.0))),
            degrade_retries=int(os.environ.get("COFFEE_DEGRADE_RETRIES", runtime.get("degrade_retries", 1))),
            workflow=tuple(settings.get("workflow", {}).get("steps", ())),
            stations=scene.get("stations", settings.get("stations", {})),
            recipes=settings.get("recipes", {}),
            scene=scene,
            drinks=drinks,
            recovery=dict(recovery_settings.get("cases", {}) or {}),
            vla_model=os.environ.get("COFFEE_VLA_MODEL", vla.get("model", "single-vla-placeholder")),
            llm_model=os.environ.get("COFFEE_LLM_MODEL", llm.get("model", "gpt-6-astra")),
            llm_api_key=api_key,
            llm_api_key_env=api_key_env,
            instructions=dict(settings.get("instructions", {}) or {}),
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

