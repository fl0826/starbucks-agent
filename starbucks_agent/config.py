"""读取全局、场景和饮品配置，并应用环境变量覆盖。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def default_config_path() -> Path:
    """默认配置位置：项目目录下的 config/default.yaml。"""
    return Path(__file__).resolve().parent.parent / "config" / "default.yaml"


def load_settings(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 映射；配置路径相对于调用方指定目录。"""
    config_path = Path(path) if path else default_config_path()
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_drinks(directory: str | Path) -> dict[str, dict[str, Any]]:
    """读取饮品目录，以 id 或文件名建立索引。"""
    drinks = {}
    for file in sorted(Path(directory).glob("*.y*ml")):
        data = load_settings(file)
        if data:
            for step in data.get("steps", []):
                if step.get("id") != "accept_order":
                    step.setdefault("visual_history", True)
                if step.get("success_example"):
                    example = (file.parent / step["success_example"]).resolve()
                    if not example.is_relative_to(file.parent.resolve()) or example.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        raise ValueError(f"{file.name}: success_example 须为饮品目录内的 JPG/PNG")
                    step["success_example"] = str(example)
            drinks[str(data.get("id", file.stem))] = data
    return drinks


VALID_IMPLS = frozenset({"mock", "remote"})


@dataclass(frozen=True)
class Endpoints:
    """四个服务的根地址；每一项都可以被同名环境变量单独覆盖。"""

    vla: str = "http://127.0.0.1:8001"
    nav: str = "http://127.0.0.1:8002"
    camera: str = "http://127.0.0.1:8003"
    llm: str = "http://127.0.0.1:8004"

    @classmethod
    def from_env(cls, services: dict[str, Any] | None = None) -> "Endpoints":
        """优先级：环境变量 > YAML services 段 > 代码默认值。"""
        d = cls()
        services = services or {}
        return cls(
            vla=os.environ.get("COFFEE_VLA_URL", services.get("vla", {}).get("url", d.vla)),
            nav=os.environ.get("COFFEE_NAV_URL", services.get("nav", {}).get("url", d.nav)),
            camera=os.environ.get("COFFEE_CAMERA_URL", services.get("camera", {}).get("url", d.camera)),
            llm=os.environ.get("COFFEE_LLM_URL", services.get("llm", {}).get("url", d.llm)),
        )


@dataclass(frozen=True)
class Config:
    """一次运行所需的全部配置；冻结是为了防止运行中被意外改写。"""

    impl: str = "mock"                       # mock | remote
    impl_overrides: dict[str, str] = field(default_factory=dict)
    request_impl_overrides: dict[str, str] = field(default_factory=dict)
    endpoints: Endpoints = field(default_factory=Endpoints)

    navigation_enabled: bool = True         # scene.yaml 控制是否调用导航端口
    timeout_s: float = 5.0                   # 局域网服务（VLA/相机/导航）单次调用超时
    llm_timeout_s: float = 0.0               # 视觉模型 API 超时（0 表示回落到 timeout_s）
    step_timeout_s: float = 30.0             # 视觉验收前的预留时间，不是动作截止时间
    nav_timeout_s: float = 30.0              # 单次导航的 watchdog 预算
    step_timeouts: dict[str, float] = field(default_factory=dict)  # 按步骤覆盖开始识别前的预留时间
    nav_timeouts: dict[str, float] = field(default_factory=dict)    # 按步骤覆盖导航预算
    history_sample_interval_s: float = 2.5   # 预留等待期内本地抽帧缓存间隔（秒）
    visual_error_backoff_s: float = 0.8      # 视觉识别异常时的退避间隔（秒）
    vision_archive_dir: str = ""             # 非空时保存每轮送审拼图和返回 JSON，便于现场复盘
    recovery_enabled: bool = False         # 恢复目录和自动诊断暂不启用
    order_retries: int = 0                   # 整单失败后的自动重排队次数
    pause_on_order_failure: bool = True      # 失败订单暂停队列

    mock_latency_ms: float = 50.0            # mock 模拟延迟
    degrade_retries: int = 1                 # 同一步重试次数
    workflow: tuple[str, ...] = ()           # 空值使用饮品 steps；非空为显式自定义流程
    stations: dict[str, dict[str, Any]] = field(default_factory=dict)
    recipes: dict[str, dict[str, Any]] = field(default_factory=dict)
    scene: dict[str, Any] = field(default_factory=dict)
    drinks: dict[str, dict[str, Any]] = field(default_factory=dict)
    recovery: dict[str, dict[str, Any]] = field(default_factory=dict)
    camera_views: tuple[str, ...] = ("head",)
    llm_model: str = "gpt-6-astra"
    llm_api_key: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    instructions: dict[str, str] = field(default_factory=dict)
    max_visual_polls_per_step: int = 0

    def __post_init__(self) -> None:
        """构造时就校验实现名，避免拼错后在运行中间才暴露成"连了真机"。"""
        invalid = [
            self.impl,
            *self.impl_overrides.values(),
            *self.request_impl_overrides.values(),
        ]
        bad = [value for value in invalid if value not in VALID_IMPLS]
        if bad:
            raise ValueError(f"invalid implementation {bad[0]!r}; expected mock or remote")
        if type(self.max_visual_polls_per_step) is not int or self.max_visual_polls_per_step < 0:
            raise ValueError("max_visual_polls_per_step must be a non-negative integer")
        if self.llm_timeout_s < 0:
            raise ValueError("llm_timeout_s must be non-negative")
        if self.history_sample_interval_s < 0:
            raise ValueError("history_sample_interval_s must be non-negative")
        if self.visual_error_backoff_s < 0:
            raise ValueError("visual_error_backoff_s must be non-negative")

    @property
    def effective_llm_timeout_s(self) -> float:
        """视觉模型实际生效超时：显式配置优先，否则回落到全局 timeout_s。"""
        return self.llm_timeout_s if self.llm_timeout_s > 0 else self.timeout_s

    @classmethod
    def from_env(cls, config_path: str | None = None) -> "Config":
        """读配置：默认 YAML → 环境变量覆盖 → 合并 scene 和 drinks 目录。

        每次下单都会重新走一遍，所以改 YAML 不用重启进程。
        """
        selected_path = Path(config_path or os.environ.get("COFFEE_CONFIG") or default_config_path())
        settings = load_settings(selected_path)
        runtime = settings.get("runtime", {})
        camera = settings.get("services", {}).get("camera", {})
        llm = settings.get("services", {}).get("llm", {})
        impl_overrides = runtime.get("impl_overrides", {}) or {}
        def config_file(key: str, default: str) -> Path:
            """解析子配置文件路径；相对路径以主配置文件所在目录为基准。"""
            path = Path(settings.get(key, default))
            return path if path.is_absolute() else selected_path.parent / path

        scene = load_settings(config_file("scene_file", "scene.yaml"))
        drinks = load_drinks(config_file("drinks_dir", "drinks"))
        nav_enabled_raw = os.environ.get(
            "COFFEE_NAVIGATION_ENABLED",
            scene.get("scene", {}).get("navigation_enabled", True),
        )
        navigation_enabled = (
            nav_enabled_raw if isinstance(nav_enabled_raw, bool)
            else str(nav_enabled_raw).strip().lower() in {"1", "true", "yes", "on"}
        )
        recovery_enabled = str(os.environ.get(
            "COFFEE_RECOVERY_ENABLED", runtime.get("recovery_enabled", False)
        )).lower() in {"1", "true", "yes", "on"}
        recovery_settings = load_settings(config_file("recovery_file", "recovery.yaml")) if recovery_enabled else {}
        api_key_env = os.environ.get("COFFEE_LLM_API_KEY_ENV", llm.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get("COFFEE_LLM_API_KEY")
        if api_key is None:
            api_key = llm.get("api_key") or os.environ.get(api_key_env, "")
        return cls(
            impl=os.environ.get("COFFEE_IMPL", runtime.get("impl", "mock")),
            impl_overrides=dict(impl_overrides),
            endpoints=Endpoints.from_env(settings.get("services", {})),
            navigation_enabled=navigation_enabled,
            timeout_s=float(os.environ.get("COFFEE_TIMEOUT_S", runtime.get("timeout_s", 5.0))),
            llm_timeout_s=float(os.environ.get("COFFEE_LLM_TIMEOUT_S", llm.get("timeout_s", 15.0))),
            step_timeout_s=float(os.environ.get("COFFEE_STEP_TIMEOUT_S", runtime.get("step_timeout_s", 30.0))),
            max_visual_polls_per_step=int(os.environ.get(
                "COFFEE_MAX_VISUAL_POLLS_PER_STEP", str(runtime.get("max_visual_polls_per_step", 0))
            )),
            nav_timeout_s=float(os.environ.get("COFFEE_NAV_TIMEOUT_S", runtime.get("nav_timeout_s", 30.0))),
            step_timeouts={str(k): float(v) for k, v in (runtime.get("step_timeouts", {}) or {}).items()},
            nav_timeouts={str(k): float(v) for k, v in (runtime.get("nav_timeouts", {}) or {}).items()},
            history_sample_interval_s=float(os.environ.get(
                "COFFEE_HISTORY_SAMPLE_INTERVAL_S", runtime.get("history_sample_interval_s", 2.5)
            )),
            visual_error_backoff_s=float(os.environ.get(
                "COFFEE_VISUAL_ERROR_BACKOFF_S", runtime.get("visual_error_backoff_s", 0.8)
            )),
            vision_archive_dir=str(os.environ.get(
                "COFFEE_VISION_ARCHIVE_DIR", runtime.get("vision_archive_dir", "")
            ) or "").strip(),
            recovery_enabled=recovery_enabled,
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
            camera_views=tuple(
                value.strip() for value in str(
                    os.environ.get("COFFEE_CAMERA_VIEWS", ",".join(camera.get("views", ["head"])))
                ).split(",") if value.strip()
            ) or ("head",),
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

