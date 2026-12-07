"""通道 2 异常防抖状态机与失败判据解析。

职责边界：
- 通道 2 模型只负责对当前画面给出单轮客观判断（anomaly = "none" 或候选 case_id）；
- 本模块的 FailureTracker（防抖器）负责跨帧时序聚合：
  - 过滤冻结帧（同一 timestamp_ms 不重复计次）；
  - 过滤相机异常/模型调用异常（不误记为物理失败）；
  - 致命异常（如杯子掉落/翻倒）采用连续确认（consecutive），需连续 N 帧新画面命中才触发；
  - 过程型异常（如后续扩展的连续抓空）支持豁免期 + 滑动窗口（window，最近 W 轮命中 H 轮）。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnomalyCaseSpec:
    """单个视觉异常的检测与防抖参数（来源：recovery.yaml 与步骤级覆盖）。"""

    case_id: str
    description: str = ""
    detect_hint: str = ""
    severity: str = "critical"        # critical | recoverable | warning
    confirm_mode: str = "consecutive" # consecutive | window
    confirm_polls: int = 2            # consecutive 模式所需连续确认帧数（2 帧快反应）
    confirm_interval_s: float = 0.4   # 疑似命中后的快速复检间隔（秒）
    window_hits: int = 4              # window 模式窗口内命中阈值
    window_size: int = 6              # window 模式滑动窗口大小
    min_elapsed_s: float = 0.0        # 本步开始后多少秒内豁免该异常
    human_hint: str = ""
    estop_nav: bool = True


@dataclass(frozen=True)
class AnomalyDecision:
    """单轮异常观测经防抖器聚合后的决策输出。"""

    case_id: str = "none"         # 当前命中或确认的异常 case_id；无异常为 "none"
    raw_anomaly: str = "none"     # 本轮模型原始输出
    confirmed: bool = False       # 是否已达到防抖阈值、确认失败
    suspect: bool = False         # 是否处于疑似累计中（尚未达到确认阈值，用于加速复检）
    streak: int = 0               # 当前命中计数（连续次数或窗口命中数）
    required: int = 0             # 触发确认所需阈值
    reason: str = ""              # 模型给出的本轮简短依据
    human_hint: str = ""          # recovery.yaml 配置的人工处理建议
    severity: str = ""
    confirm_interval_s: float = 0.5
    skipped_reason: str = ""      # 如 duplicate_frame / error / grace_period


def _to_float(value: Any, default: float) -> float:
    try:
        if isinstance(value, bool):
            return default
        parsed = float(value)
        return parsed if parsed >= 0 else default
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int, *, minimum: int = 1) -> int:
    try:
        if isinstance(value, bool):
            return default
        parsed = int(value)
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return default


def resolve_step_anomaly_cases(
    step_cfg: dict[str, Any] | None,
    recovery_cases: dict[str, dict[str, Any]] | None,
    default_cases: tuple[str, ...] | list[str] = (),
) -> dict[str, AnomalyCaseSpec]:
    """按步骤配置和 recovery.yaml 解析当前步骤要监控的异常清单。

    规则：
    - 若步骤显式配置了 failure_cases（即使是空列表 [] 表示本步不监控），以步骤为准；
    - 否则继承全局 default_cases；
    - 每一项支持字符串（如 "object_dropped"）或字典覆盖（如 {id: "object_dropped", confirm_polls: 2}）。
    """
    step_map = step_cfg if isinstance(step_cfg, dict) else {}
    rec_map = recovery_cases if isinstance(recovery_cases, dict) else {}

    if "failure_cases" in step_map and step_map.get("failure_cases") is not None:
        raw_list = step_map.get("failure_cases")
        items = list(raw_list) if isinstance(raw_list, (list, tuple)) else []
    else:
        items = list(default_cases or ())

    resolved: dict[str, AnomalyCaseSpec] = {}
    for item in items:
        if isinstance(item, str):
            case_id = item.strip()
            override: dict[str, Any] = {}
        elif isinstance(item, dict):
            case_id = str(item.get("id") or item.get("case_id") or "").strip()
            override = dict(item)
        else:
            continue
        if not case_id or case_id == "none":
            continue
        base = rec_map.get(case_id)
        base_cfg = dict(base) if isinstance(base, dict) else {}
        merged = {**base_cfg, **override}
        confirm_mode = str(merged.get("confirm_mode") or "consecutive").strip().lower()
        if confirm_mode not in {"consecutive", "window"}:
            confirm_mode = "consecutive"
        confirm_polls = _to_int(merged.get("confirm_polls"), 2, minimum=1)
        window_size = _to_int(merged.get("window_size"), 6, minimum=1)
        window_hits = min(window_size, _to_int(merged.get("window_hits"), 4, minimum=1))
        resolved[case_id] = AnomalyCaseSpec(
            case_id=case_id,
            description=str(merged.get("description") or "").strip(),
            detect_hint=str(merged.get("detect_hint") or merged.get("description") or case_id).strip(),
            severity=str(merged.get("severity") or "critical").strip().lower() or "critical",
            confirm_mode=confirm_mode,
            confirm_polls=confirm_polls,
            confirm_interval_s=max(0.1, _to_float(merged.get("confirm_interval_s"), 0.4)),
            window_hits=window_hits,
            window_size=window_size,
            min_elapsed_s=_to_float(merged.get("min_elapsed_s"), 0.0),
            human_hint=str(merged.get("human_hint") or "").strip(),
            estop_nav=bool(merged.get("estop_nav", True)),
        )
    return resolved


class FailureTracker:
    """通道 2 异常防抖状态机：通过多帧时序确认过滤单帧误判与瞬时遮挡。"""

    def __init__(self, cases: dict[str, AnomalyCaseSpec]) -> None:
        self.cases: dict[str, AnomalyCaseSpec] = dict(cases)
        self._streaks: dict[str, int] = {cid: 0 for cid in self.cases}
        self._windows: dict[str, deque[bool]] = {
            cid: deque(maxlen=spec.window_size) for cid, spec in self.cases.items()
        }
        self._last_stamp_ms: int = 0
        self._last_decision: AnomalyDecision = AnomalyDecision()
        self.polls: int = 0

    @property
    def is_suspect(self) -> bool:
        return bool(self._last_decision.suspect and not self._last_decision.confirmed)

    @property
    def confirmed_decision(self) -> AnomalyDecision | None:
        return self._last_decision if self._last_decision.confirmed else None

    @property
    def last_decision(self) -> AnomalyDecision:
        return self._last_decision

    def reset_transient(self) -> None:
        """清除所有未确认的累计计数（例如步骤发生明确正向推进时）。"""
        for cid in self._streaks:
            self._streaks[cid] = 0
            self._windows[cid].clear()
        if not self._last_decision.confirmed:
            self._last_decision = AnomalyDecision()

    def observe(
        self,
        anomaly: str,
        *,
        reason: str = "",
        timestamp_ms: int = 0,
        elapsed_s: float = 0.0,
        is_error: bool = False,
    ) -> AnomalyDecision:
        """吃进一轮通道 2 判定，返回防抖后的状态（正常 / 疑似累计 / 已确认失败）。"""
        if is_error:
            # 相机无图或接口错误：不计入失败，也不清零已有疑似状态，等待下一帧新图。
            prev = self._last_decision
            return AnomalyDecision(
                case_id=prev.case_id,
                raw_anomaly="none",
                confirmed=prev.confirmed,
                suspect=prev.suspect,
                streak=prev.streak,
                required=prev.required,
                reason=reason,
                human_hint=prev.human_hint,
                severity=prev.severity,
                confirm_interval_s=prev.confirm_interval_s,
                skipped_reason="detector_error",
            )

        if timestamp_ms and self._last_stamp_ms and timestamp_ms <= self._last_stamp_ms:
            # 同一张旧帧绝不重复累加，避免相机卡帧瞬间叠满防抖阈值。
            prev = self._last_decision
            return AnomalyDecision(
                case_id=prev.case_id,
                raw_anomaly=str(anomaly or "none"),
                confirmed=prev.confirmed,
                suspect=prev.suspect,
                streak=prev.streak,
                required=prev.required,
                reason=reason or prev.reason,
                human_hint=prev.human_hint,
                severity=prev.severity,
                confirm_interval_s=prev.confirm_interval_s,
                skipped_reason="duplicate_frame",
            )

        if timestamp_ms:
            self._last_stamp_ms = timestamp_ms
        self.polls += 1

        clean = str(anomaly or "none").strip()
        if clean not in self.cases:
            clean = "none"

        # 先更新所有 case 的计数器
        for cid, spec in self.cases.items():
            matched = (cid == clean) and (elapsed_s >= spec.min_elapsed_s)
            if spec.confirm_mode == "window":
                if elapsed_s >= spec.min_elapsed_s:
                    self._windows[cid].append(matched)
                self._streaks[cid] = sum(1 for hit in self._windows[cid] if hit)
            else:
                self._streaks[cid] = (self._streaks[cid] + 1) if matched else 0

        if clean != "none":
            spec = self.cases[clean]
            if elapsed_s < spec.min_elapsed_s:
                decision = AnomalyDecision(
                    case_id="none",
                    raw_anomaly=clean,
                    confirmed=False,
                    suspect=False,
                    streak=0,
                    required=spec.window_hits if spec.confirm_mode == "window" else spec.confirm_polls,
                    reason=reason,
                    skipped_reason="grace_period",
                )
                self._last_decision = decision
                return decision
            required = spec.window_hits if spec.confirm_mode == "window" else spec.confirm_polls
            streak = self._streaks[clean]
            confirmed = streak >= required
            decision = AnomalyDecision(
                case_id=clean,
                raw_anomaly=clean,
                confirmed=confirmed,
                suspect=streak > 0 and not confirmed,
                streak=streak,
                required=required,
                reason=reason,
                human_hint=spec.human_hint,
                severity=spec.severity,
                confirm_interval_s=spec.confirm_interval_s,
            )
            self._last_decision = decision
            return decision

        # 本轮正常（none）：如存在 window 模式下仍有残留命中，保留最高者作弱观测，不误触发
        decision = AnomalyDecision(case_id="none", raw_anomaly="none", reason=reason)
        self._last_decision = decision
        return decision
