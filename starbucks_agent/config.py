"""读取全局、场景和饮品配置，并应用环境变量覆盖。"""

from __future__ import annotations

import json
import math
import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .state import normalize_pose


def _parse_bool(raw: Any) -> bool:
    """统一解析布尔配置和环境变量。"""
    return raw if isinstance(raw, bool) else str(raw).strip().lower() in {"1", "true", "yes", "on"}


def parse_camera_views(value: Any) -> tuple[str, ...]:
    """将视角列表或逗号分隔字符串统一为非空元组。"""
    if isinstance(value, str):
        values: Any = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = ("head",)
    return tuple(str(item).strip() for item in values if str(item).strip()) or ("head",)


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


def load_quick_map_stations(path: str | Path) -> dict[str, dict[str, Any]]:
    """读取网页底盘导航持久化的 waypoints.json，作为导航点位的唯一真源。"""
    file = Path(path)
    if not file.is_file():
        return {}
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    stations: dict[str, dict[str, Any]] = {}
    for name, item in raw.items():
        clean = str(name).strip()
        if not clean or not isinstance(item, dict) or "x" not in item or "y" not in item:
            continue
        pose = normalize_pose(item)
        if len(pose) != 3:
            continue
        stations[clean] = {"name": clean, "pose": pose, "source": "quick_maps"}
    return stations


def load_drinks(directory: str | Path) -> dict[str, dict[str, Any]]:
    """读取饮品目录，以 id 或文件名建立索引。"""
    drinks = {}
    for file in sorted(Path(directory).glob("*.y*ml")):
        data = load_settings(file)
        if data:
            for step in (data.get("steps") or []):
                if not isinstance(step, dict):
                    continue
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
VALID_FAILURE_DETECTION_MODES = frozenset({"off", "shadow", "active"})
VALID_ANOMALY_IMAGE_MODES = frozenset({"auto", "montage", "separate"})


def _parse_case_list(raw: Any, default: tuple[str, ...] = ("object_dropped",)) -> tuple[str, ...]:
    """把配置里的默认异常列表规范为去重字符串元组。"""
    if raw is None:
        return default
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple, set)):
        items = [str(part).strip() for part in raw if str(part).strip()]
    else:
        return default
    return tuple(dict.fromkeys(items))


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
        services = services if isinstance(services, dict) else {}

        def _url(name: str, env_key: str, default: str) -> str:
            svc = services.get(name)
            yaml_url = svc.get("url") if isinstance(svc, dict) else None
            return os.environ.get(env_key, yaml_url if isinstance(yaml_url, str) and yaml_url else default)

        return cls(
            vla=_url("vla", "COFFEE_VLA_URL", d.vla),
            nav=_url("nav", "COFFEE_NAV_URL", d.nav),
            camera=_url("camera", "COFFEE_CAMERA_URL", d.camera),
            llm=_url("llm", "COFFEE_LLM_URL", d.llm),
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
    recovery_enabled: bool = False           # 是否启用 config/recovery.yaml 恢复与急停暂停策略
    failure_detection_mode: str = "off"      # off | shadow | active（通道 2 异常检测开关）
    anomaly_poll_interval_s: float = 2.0     # 通道 2 常规巡检间隔（秒）
    anomaly_watch_during_wait: bool = True   # 预留等待期（timeout_s）内是否同步开启通道 2 巡检
    default_failure_cases: tuple[str, ...] = ("object_dropped",)  # 桌面操作步默认监控的异常类型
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
    anomaly_llm_provider: str = ""           # gemini | deepseek | openai（空串按 url/model 自动识别）
    anomaly_llm_url: str = ""
    anomaly_llm_model: str = ""
    anomaly_llm_api_key: str = ""
    anomaly_llm_image_mode: str = "auto"     # auto | montage | separate（auto: DeepSeek 用独立高清多图，Gemini 用拼图）
    anomaly_llm_timeout_s: float = 0.0       # 0 表示回落到 effective_llm_timeout_s
    instructions: dict[str, str] = field(default_factory=dict)
    max_visual_polls_per_step: int = 0

    def __post_init__(self) -> None:
        """构造时就校验实现名和数值边界，避免拼错或非法值在运行中间才暴露。"""
        invalid = [
            self.impl,
            *self.impl_overrides.values(),
            *self.request_impl_overrides.values(),
        ]
        bad = [value for value in invalid if value not in VALID_IMPLS]
        if bad:
            raise ValueError(f"invalid implementation {bad[0]!r}; expected mock or remote")
        if self.failure_detection_mode not in VALID_FAILURE_DETECTION_MODES:
            raise ValueError(
                f"invalid failure_detection_mode {self.failure_detection_mode!r}; expected off, shadow, or active"
            )
        if self.anomaly_llm_image_mode not in VALID_ANOMALY_IMAGE_MODES:
            raise ValueError(
                f"invalid anomaly_llm_image_mode {self.anomaly_llm_image_mode!r}; expected auto, montage, or separate"
            )
        for int_field in ("max_visual_polls_per_step", "order_retries", "degrade_retries"):
            val = getattr(self, int_field)
            if type(val) is not int or val < 0:
                raise ValueError(f"{int_field} must be a non-negative integer")
        if isinstance(self.timeout_s, bool) or not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        for field_name in (
            "llm_timeout_s", "anomaly_llm_timeout_s", "anomaly_poll_interval_s",
            "step_timeout_s", "nav_timeout_s",
            "history_sample_interval_s", "visual_error_backoff_s", "mock_latency_ms",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{field_name} must be non-negative")

    @property
    def effective_llm_timeout_s(self) -> float:
        """视觉模型实际生效超时：显式配置优先，否则回落到全局 timeout_s。"""
        return self.llm_timeout_s if self.llm_timeout_s > 0 else self.timeout_s

    @property
    def effective_anomaly_llm_timeout_s(self) -> float:
        """通道 2 异常模型生效超时：显式配置优先，否则回落到 effective_llm_timeout_s。"""
        return self.anomaly_llm_timeout_s if self.anomaly_llm_timeout_s > 0 else self.effective_llm_timeout_s

    @property
    def _anomaly_uses_deepseek_shortcut(self) -> bool:
        """provider 显式设为 deepseek 且 url 为空或仍保留 Gemini 地址时，直接复用上方 DeepSeek 配置。"""
        if self.anomaly_llm_provider != "deepseek":
            return False
        host = (urllib.parse.urlparse(self.anomaly_llm_url).hostname or "").lower()
        return not self.anomaly_llm_url or "googleapis.com" in host

    @property
    def effective_anomaly_llm_url(self) -> str:
        """通道 2 实际生效的服务地址。"""
        if self._anomaly_uses_deepseek_shortcut:
            return self.endpoints.llm
        return self.anomaly_llm_url or self.endpoints.llm

    @property
    def effective_anomaly_llm_model(self) -> str:
        """通道 2 实际生效的模型名。"""
        if self._anomaly_uses_deepseek_shortcut and (
            not self.anomaly_llm_model or self.anomaly_llm_model.lower().startswith("gemini")
        ):
            return self.llm_model
        return self.anomaly_llm_model or self.llm_model

    @property
    def effective_anomaly_llm_api_key(self) -> str:
        """通道 2 实际生效的 API 密钥；切到 DeepSeek 或同域留空时自动复用上方 services.llm.api_key。"""
        if self._anomaly_uses_deepseek_shortcut:
            return self.llm_api_key
        if self.anomaly_llm_api_key:
            return self.anomaly_llm_api_key
        anom_host = (urllib.parse.urlparse(self.effective_anomaly_llm_url).hostname or "").lower()
        llm_host = (urllib.parse.urlparse(self.endpoints.llm).hostname or "").lower()
        if not self.anomaly_llm_url or (anom_host and anom_host == llm_host):
            return self.llm_api_key
        return ""

    @property
    def effective_anomaly_llm_image_mode(self) -> str:
        """通道 2 送图模式：auto 下 DeepSeek 用独立高清多图（separate），其余默认 1+3 拼图（montage）。"""
        mode = (self.anomaly_llm_image_mode or "auto").strip().lower()
        if mode in {"montage", "separate"}:
            return mode
        host = (urllib.parse.urlparse(self.effective_anomaly_llm_url).hostname or "").lower()
        is_deepseek = self.anomaly_llm_provider == "deepseek" or host == "api.deepseek.com"
        return "separate" if is_deepseek else "montage"

    @classmethod
    def from_env(cls, config_path: str | None = None) -> "Config":
        """读配置：默认 YAML → 环境变量覆盖 → 合并 scene 和 drinks 目录。

        每次下单都会重新走一遍，所以改 YAML 不用重启进程。
        """
        selected_path = Path(config_path or os.environ.get("COFFEE_CONFIG") or default_config_path())
        settings = load_settings(selected_path)
        runtime = settings.get("runtime") or {}
        services = settings.get("services") or {}
        camera = services.get("camera") or {}
        llm = services.get("llm") or {}
        anomaly_llm = services.get("anomaly_llm") or {}
        if not isinstance(anomaly_llm, dict):
            anomaly_llm = {}
        impl_overrides = runtime.get("impl_overrides") or {}
        def config_file(key: str, default: str) -> Path:
            """解析子配置文件路径；相对路径以主配置文件所在目录为基准。"""
            path = Path(settings.get(key, default))
            return path if path.is_absolute() else selected_path.parent / path

        scene_path = config_file("scene_file", "scene.yaml")
        scene = load_settings(scene_path)
        scene_meta = scene.get("scene") if isinstance(scene.get("scene"), dict) else {}
        raw_wp = os.environ.get("COFFEE_WAYPOINTS_FILE")
        if raw_wp is None:
            raw_wp = scene_meta.get("waypoints_file", "")
        wp_stations: dict[str, dict[str, Any]] = {}
        if isinstance(raw_wp, str) and raw_wp.strip():
            wp_path = Path(raw_wp.strip())
            if not wp_path.is_absolute():
                wp_path = (scene_path.parent / wp_path).resolve()
            wp_stations = load_quick_map_stations(wp_path)
        static_stations = scene.get("stations") or settings.get("stations") or {}
        merged_stations: dict[str, dict[str, Any]] = {
            str(k): dict(v) if isinstance(v, dict) else {}
            for k, v in static_stations.items()
        }
        for wp_name, wp_cfg in wp_stations.items():
            matched_key = next(
                (k for k, v in merged_stations.items()
                 if k == wp_name or str(v.get("name", "")) == wp_name),
                None,
            )
            if matched_key is not None:
                if merged_stations[matched_key].get("pose") is not None or "pose" not in merged_stations[matched_key]:
                    merged_stations[matched_key]["pose"] = list(wp_cfg["pose"])
            else:
                merged_stations[wp_name] = wp_cfg
        drinks = load_drinks(config_file("drinks_dir", "drinks"))
        navigation_enabled = _parse_bool(os.environ.get(
            "COFFEE_NAVIGATION_ENABLED",
            scene_meta.get("navigation_enabled", True),
        ))
        recovery_enabled = _parse_bool(os.environ.get(
            "COFFEE_RECOVERY_ENABLED", runtime.get("recovery_enabled", False),
        ))
        failure_detection_mode = str(os.environ.get(
            "COFFEE_FAILURE_DETECTION_MODE", runtime.get("failure_detection_mode", "off"),
        ) or "off").strip().lower()
        need_recovery_file = recovery_enabled or failure_detection_mode != "off"
        recovery_settings = load_settings(config_file("recovery_file", "recovery.yaml")) if need_recovery_file else {}
        api_key_env = os.environ.get("COFFEE_LLM_API_KEY_ENV", llm.get("api_key_env", "OPENAI_API_KEY"))
        api_key = os.environ.get("COFFEE_LLM_API_KEY")
        if api_key is None:
            api_key = llm.get("api_key") or os.environ.get(api_key_env, "")
        anom_key_env = os.environ.get("COFFEE_ANOMALY_LLM_API_KEY_ENV", anomaly_llm.get("api_key_env", ""))
        anom_api_key = os.environ.get("COFFEE_ANOMALY_LLM_API_KEY")
        if anom_api_key is None:
            anom_api_key = anomaly_llm.get("api_key") or (os.environ.get(anom_key_env, "") if anom_key_env else "")
        anom_provider = str(os.environ.get(
            "COFFEE_ANOMALY_LLM_PROVIDER", anomaly_llm.get("provider", ""),
        ) or "").strip().lower()
        anom_url = str(os.environ.get(
            "COFFEE_ANOMALY_LLM_URL", anomaly_llm.get("url", ""),
        ) or "").strip()
        anom_model = str(os.environ.get(
            "COFFEE_ANOMALY_LLM_MODEL", anomaly_llm.get("model", ""),
        ) or "").strip()
        anom_image_mode = str(os.environ.get(
            "COFFEE_ANOMALY_LLM_IMAGE_MODE", anomaly_llm.get("image_mode", "auto"),
        ) or "auto").strip().lower()
        anom_timeout = float(os.environ.get(
            "COFFEE_ANOMALY_LLM_TIMEOUT_S", anomaly_llm.get("timeout_s", 0.0) or 0.0,
        ))
        return cls(
            impl=os.environ.get("COFFEE_IMPL", runtime.get("impl", "mock")),
            impl_overrides=dict(impl_overrides),
            endpoints=Endpoints.from_env(services),
            navigation_enabled=navigation_enabled,
            timeout_s=float(os.environ.get("COFFEE_TIMEOUT_S", runtime.get("timeout_s", 5.0))),
            llm_timeout_s=float(os.environ.get("COFFEE_LLM_TIMEOUT_S", llm.get("timeout_s", 15.0))),
            step_timeout_s=float(os.environ.get("COFFEE_STEP_TIMEOUT_S", runtime.get("step_timeout_s", 30.0))),
            max_visual_polls_per_step=int(os.environ.get(
                "COFFEE_MAX_VISUAL_POLLS_PER_STEP", str(runtime.get("max_visual_polls_per_step", 0))
            )),
            nav_timeout_s=float(os.environ.get("COFFEE_NAV_TIMEOUT_S", runtime.get("nav_timeout_s", 30.0))),
            step_timeouts={str(k): float(v) for k, v in (runtime.get("step_timeouts") or {}).items()},
            nav_timeouts={str(k): float(v) for k, v in (runtime.get("nav_timeouts") or {}).items()},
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
            failure_detection_mode=failure_detection_mode,
            anomaly_poll_interval_s=float(os.environ.get(
                "COFFEE_ANOMALY_POLL_INTERVAL_S", runtime.get("anomaly_poll_interval_s", 2.0)
            )),
            anomaly_watch_during_wait=_parse_bool(os.environ.get(
                "COFFEE_ANOMALY_WATCH_DURING_WAIT", runtime.get("anomaly_watch_during_wait", True)
            )),
            default_failure_cases=_parse_case_list(
                os.environ.get("COFFEE_DEFAULT_FAILURE_CASES")
                if "COFFEE_DEFAULT_FAILURE_CASES" in os.environ
                else runtime.get("default_failure_cases")
            ),
            order_retries=int(os.environ.get("COFFEE_ORDER_RETRIES", runtime.get("order_retries", 0))),
            pause_on_order_failure=_parse_bool(os.environ.get(
                "COFFEE_PAUSE_ON_ORDER_FAILURE", runtime.get("pause_on_order_failure", True)
            )),
            mock_latency_ms=float(os.environ.get("COFFEE_MOCK_LATENCY_MS", runtime.get("mock_latency_ms", 50.0))),
            degrade_retries=int(os.environ.get("COFFEE_DEGRADE_RETRIES", runtime.get("degrade_retries", 1))),
            workflow=tuple((settings.get("workflow") or {}).get("steps", ())),
            stations=merged_stations,
            recipes=settings.get("recipes") or {},
            scene=scene,
            drinks=drinks,
            recovery=dict(recovery_settings.get("cases") or {}),
            camera_views=parse_camera_views(
                os.environ.get("COFFEE_CAMERA_VIEWS", camera.get("views") or ("head",))
            ),
            llm_model=os.environ.get("COFFEE_LLM_MODEL", llm.get("model", "gpt-6-astra")),
            llm_api_key=api_key,
            anomaly_llm_provider=anom_provider,
            anomaly_llm_url=anom_url,
            anomaly_llm_model=anom_model,
            anomaly_llm_api_key=str(anom_api_key or ""),
            anomaly_llm_image_mode=anom_image_mode,
            anomaly_llm_timeout_s=anom_timeout,
            instructions=dict(settings.get("instructions") or {}),
        )

    def impl_for(self, port: str) -> str:
        """按端口解析实现，支持单独覆盖。"""
        env_val = os.environ.get(f"COFFEE_{port.upper()}_IMPL", "").strip()
        value = env_val or self.impl_overrides.get(port, self.impl)
        value = self.request_impl_overrides.get(port, value)
        if value not in VALID_IMPLS:
            raise ValueError(f"invalid implementation {value!r}; expected mock or remote")
        return value

