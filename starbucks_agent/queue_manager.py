"""常驻单本体串行订单队列调度器与 Agent 续作前定位核查。"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import clients
from .config import Config
from .order_store import DEFAULT_EST_ORDER_S, OrderStore, SQLiteOrderStore
from .plan import resolve_recipe


def default_orders_db_path() -> Path:
    """默认持久化订单库路径（位于 .gitignore 的 runs/ 下，支持环境变量覆盖）。"""
    env_path = os.environ.get("COFFEE_ORDERS_DB", "").strip()
    if env_path:
        return Path(env_path)
    return Path("runs") / "orders.db"


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    diff = math.atan2(math.sin(a_rad - b_rad), math.cos(a_rad - b_rad))
    return abs(math.degrees(diff))


def _station_is_navigable(cfg: Config, station_id: str) -> bool:
    if not station_id:
        return False
    station_cfg = cfg.stations.get(station_id)
    if isinstance(station_cfg, dict) and "pose" in station_cfg and station_cfg["pose"] is None:
        return False
    return True


def _extract_failure_info(result: dict[str, Any]) -> tuple[str, str, str]:
    """从 run_orders 返回值中提取失败原因、失败步骤和对应工位。"""
    summaries = result.get("summaries") if isinstance(result.get("summaries"), list) else []
    summary = summaries[-1] if summaries and isinstance(summaries[-1], dict) else {}
    abort_reason = str(summary.get("abort_reason") or result.get("error") or "")
    failed_step = ""
    failed_station = ""
    steps = summary.get("steps") if isinstance(summary.get("steps"), list) else []
    for rec in reversed(steps):
        if isinstance(rec, dict) and str(rec.get("verdict", "")) != "pass":
            failed_step = str(rec.get("step") or "")
            failed_station = str(rec.get("station") or "")
            if not abort_reason and rec.get("error"):
                abort_reason = str(rec["error"])
            break
    if not abort_reason and result.get("stopped"):
        abort_reason = "manual_stop"
    return abort_reason, failed_step, failed_station


class OrderQueueManager:
    """进程级单本体串行订单调度器。

    - 与 Handler 共享 run_lock / control_lock，确保队列制作期间互斥手动底盘移动与 /api/run；
    - 急停与停止请求永远不等待 run_lock；
    - 任意单失败、人工急停或服务重启中断时自动阻塞暂停队列，等待人工介入；
    - 继续制作前提供 Agent 实时定位核查（读取 8002 位姿 + 核对 YAML 首步点位）。
    """

    def __init__(
        self,
        *,
        store: OrderStore | None = None,
        db_path: str | Path | None = None,
        config_loader: Callable[[], Config],
        order_runner: Callable[..., dict[str, Any]],
        run_lock: threading.Lock,
        control_lock: threading.Lock,
        on_run_start: Callable[[str, threading.Event], None],
        on_progress: Callable[[dict[str, Any]], None],
        on_run_finish: Callable[[str, dict[str, Any]], None],
        auto_start: bool = True,
    ) -> None:
        self.store: OrderStore = store if store is not None else SQLiteOrderStore(db_path or default_orders_db_path())
        self._config_loader = config_loader
        self._order_runner = order_runner
        self._run_lock = run_lock
        self._control_lock = control_lock
        self._on_run_start = on_run_start
        self._on_progress = on_progress
        self._on_run_finish = on_run_finish

        self._cond = threading.Condition()
        self._shutdown = False
        self._worker: threading.Thread | None = None
        self.store.recover_after_restart()
        if auto_start:
            self.start()

    def start(self) -> None:
        with self._cond:
            if self._shutdown:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="starbucks-order-queue",
                    daemon=True,
                )
                self._worker.start()

    def shutdown(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._shutdown = True
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        self.store.close()

    def _wake(self) -> None:
        self.start()
        with self._cond:
            self._cond.notify_all()

    def snapshot(self, *, history_limit: int = 80) -> dict[str, Any]:
        return self.store.snapshot(history_limit=history_limit)

    def enqueue(
        self,
        *,
        order: str,
        cups: int = 1,
        device_id: str = "",
        source: str = "admin",
        to_top: bool = False,
        split_cups: bool = True,
        est_duration_s: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        clean_order = str(order or "").strip()
        if not clean_order:
            raise ValueError("订单内容不能为空")
        try:
            cup_count = int(cups)
        except (TypeError, ValueError) as exc:
            raise ValueError("杯数必须是整数") from exc
        if cup_count < 1 or cup_count > 20:
            raise ValueError("杯数必须在 1–20 之间")

        cfg = self._config_loader()
        recipe = resolve_recipe(clean_order, None, cfg.recipes, cfg.drinks)
        if recipe is None and (cfg.drinks or cfg.recipes):
            supported = "、".join(
                str(d.get("name", did)) for did, d in cfg.drinks.items()
            ) or "、".join(cfg.recipes)
            raise ValueError(f"无法识别饮品「{clean_order}」（当前支持：{supported}）")

        drink_id = str(recipe.get("drink_id") or "") if isinstance(recipe, dict) else ""
        drink_cfg = cfg.drinks.get(drink_id, {}) if drink_id else {}
        default_est = int(drink_cfg.get("est_duration_s", DEFAULT_EST_ORDER_S) or DEFAULT_EST_ORDER_S)
        unit_est = max(1, int(est_duration_s if est_duration_s is not None else default_est))
        base_meta = dict(meta) if isinstance(meta, dict) else {}

        items: list[dict[str, Any]] = []
        if split_cups and cup_count > 1:
            for idx in range(cup_count):
                item_meta = {**base_meta, "batch_size": cup_count, "batch_index": idx + 1}
                items.append({
                    "order": clean_order,
                    "drink_id": drink_id,
                    "cups": 1,
                    "est_duration_s": unit_est,
                    "source": source,
                    "meta": item_meta,
                })
        else:
            items.append({
                "order": clean_order,
                "drink_id": drink_id,
                "cups": cup_count,
                "est_duration_s": unit_est * cup_count,
                "source": source,
                "meta": base_meta,
            })

        created = self.store.enqueue_many(items, device_id=device_id, source=source, to_top=to_top)
        snap = self.store.snapshot()
        if not snap["paused"]:
            self._wake()
        return created, snap

    def reorder_pending(self, order_ids: list[str]) -> dict[str, Any]:
        return self.store.reorder_pending(order_ids)

    def move_to_top(self, order_id: str) -> dict[str, Any]:
        return self.store.move_to_top(order_id)

    def requeue_to_top(self, order_id: str, *, to_top: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        created, snap = self.store.requeue_order_to_top(order_id, to_top=to_top)
        if not snap["paused"]:
            self._wake()
        return created, snap

    def cancel_pending(
        self,
        order_ids: list[str] | None = None,
        *,
        clear_all: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        return self.store.cancel_pending(order_ids, clear_all=clear_all)

    def clear_history(
        self,
        order_ids: list[str] | None = None,
        *,
        status_filter: str | None = None,
        clear_all: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        return self.store.clear_history(order_ids, status_filter=status_filter, clear_all=clear_all)

    def pause(self, reason: str = "manual_pause") -> dict[str, Any]:
        return self.store.set_paused(True, reason=reason)

    def _query_live_robot_pose(self, cfg: Config) -> dict[str, Any]:
        """只读查询机器人实时底盘状态、坐标与当前站点（绝不触发底盘运动）。"""
        if not cfg.navigation_enabled:
            return {
                "navigation_enabled": False,
                "nav_online": False,
                "nav_state": "disabled",
                "station": "",
                "pose": [],
                "origin_calibrated": False,
                "error": "",
            }
        if cfg.impl_for("nav") != "remote":
            return {
                "navigation_enabled": True,
                "nav_online": True,
                "nav_state": "ready",
                "station": "",
                "pose": [0.0, 0.0, 0.0],
                "origin_calibrated": True,
                "dry_run": True,
                "error": "",
            }
        nav = clients.NavRemote(cfg.endpoints.nav, min(cfg.timeout_s, 3.0))
        timeout_s = min(cfg.timeout_s, 2.0)
        st = nav.status(timeout_s=timeout_s)
        status_pose = st.meta.get("pose") if isinstance(st.meta.get("pose"), list) else []
        loc = nav.current_location(timeout_s=timeout_s) if st.state != "error" and len(status_pose) < 3 else None
        ok = st.state != "error" and (loc is None or loc.ok)
        pose = list(loc.pose) if (loc and loc.pose) else list(status_pose)
        station = (loc.station if (loc and loc.station) else st.location) or ""
        return {
            "navigation_enabled": True,
            "nav_online": ok,
            "nav_state": st.state if ok else "error",
            "station": station,
            "pose": pose,
            "origin_calibrated": bool(st.meta.get("origin_calibrated", False)),
            "dry_run": bool(st.meta.get("dry_run", False)),
            "error": str(st.error or (loc.error if (loc and not loc.ok) else "") or ""),
        }

    @staticmethod
    def _extract_resumable_progress(
        failed_order: dict[str, Any],
        plan_steps: list[dict[str, Any]],
    ) -> tuple[int, list[dict[str, Any]], bool]:
        """计算失败/中断单连续通过的前缀步骤数，判断是否支持从断点续作。"""
        summary = failed_order.get("summary")
        if not isinstance(summary, dict):
            return 0, [], False
        recorded = summary.get("steps")
        if not isinstance(recorded, list) or not recorded or not plan_steps:
            return 0, [], False
        passed: list[dict[str, Any]] = []
        for idx, step_cfg in enumerate(plan_steps):
            if idx >= len(recorded):
                break
            rec = recorded[idx]
            if not isinstance(rec, dict):
                break
            if str(rec.get("verdict", "")) != "pass":
                break
            if str(rec.get("step", "")) != str(step_cfg.get("id", "")):
                break
            passed.append(dict(rec))
        count = len(passed)
        # 至少完成了 1 个非接单的实际步骤且后面还有未完成步骤，才提供「从断点继续本单」。
        has_real_step = any(str(plan_steps[i].get("id", "")) != "accept_order" for i in range(count))
        can_continue = count > 0 and count < len(plan_steps) and has_real_step
        return count, passed, can_continue

    def _find_interrupted_failed_order(
        self,
        snap: dict[str, Any],
        *,
        explicit_order_id: str | None = None,
    ) -> dict[str, Any] | None:
        if explicit_order_id:
            found = self.store.get_order(explicit_order_id)
            if found and found.get("status") in {"paused", "failed"}:
                return found
        paused_order = snap.get("paused_order")
        if isinstance(paused_order, dict) and paused_order.get("status") == "paused":
            return paused_order
        if snap.get("pause_reason") == "manual_pause":
            return None
        history = snap.get("history") or []
        if history and history[0].get("status") == "failed":
            return history[0]
        return None

    def resume_preview(
        self,
        order_id: str | None = None,
        *,
        mode: str | None = None,
        start_step_index: int | None = None,
    ) -> dict[str, Any]:
        """继续制作前的 Agent 介入核查：支持「继续本单 / 重做本单 / 跳过做下一单」与自定义起始步预览。"""
        cfg = self._config_loader()
        snap = self.store.snapshot()
        pending = snap["pending"]
        robot = self._query_live_robot_pose(cfg)
        clean_mode = str(mode or "").strip().lower() or None
        if clean_mode is not None and clean_mode not in {"continue", "retry", "next", "skip", "unpause"}:
            raise ValueError(f"不支持的恢复模式: {mode}")

        clean_oid = str(order_id or "").strip() or None
        failed_order = self._find_interrupted_failed_order(snap, explicit_order_id=clean_oid)
        failed_info: dict[str, Any] | None = None
        failed_plan: list[dict[str, Any]] = []
        failed_passed_count = 0
        failed_can_continue = False
        already_requeued = False

        if failed_order is not None:
            f_recipe = resolve_recipe(failed_order["order"], None, cfg.recipes, cfg.drinks) or {}
            failed_plan = [dict(s) for s in (f_recipe.get("plan_steps") or [])]
            failed_passed_count, _, failed_can_continue = self._extract_resumable_progress(failed_order, failed_plan)
            already_requeued = any(
                (p.get("meta") or {}).get("requeue_of") == failed_order["order_id"]
                for p in pending
            )
            resume_step = failed_plan[failed_passed_count] if failed_can_continue else None
            failed_detail = ""
            human_hint = ""
            f_summary = failed_order.get("summary") if isinstance(failed_order.get("summary"), dict) else {}
            f_steps = f_summary.get("steps") if isinstance(f_summary.get("steps"), list) else []
            for rec in reversed(f_steps):
                if isinstance(rec, dict) and str(rec.get("verdict", "")) != "pass":
                    diag = rec.get("diagnosis") if isinstance(rec.get("diagnosis"), dict) else {}
                    failed_detail = str(diag.get("reason") or rec.get("vision_reason") or "").strip()
                    human_hint = str(diag.get("human_hint") or "").strip()
                    break
            failed_info = {
                "order_id": failed_order["order_id"],
                "display_no": failed_order["display_no"],
                "order": failed_order["order"],
                "status": failed_order.get("status", ""),
                "abort_reason": failed_order.get("abort_reason", ""),
                "failed_step": failed_order.get("failed_step", ""),
                "failed_station": failed_order.get("failed_station", ""),
                "failed_detail": failed_detail,
                "human_hint": human_hint,
                "can_continue": failed_can_continue,
                "can_skip": failed_order.get("status") == "paused",
                "resume_step_index": failed_passed_count if failed_can_continue else 0,
                "resume_step_id": str(resume_step.get("id", "")) if resume_step else "",
                "resume_step_station": str(resume_step.get("station", "")) if resume_step else "",
                "total_steps": len(failed_plan),
            }

        available_modes: list[str] = []
        if failed_info is not None:
            if failed_can_continue:
                available_modes.append("continue")
            available_modes.append("retry")
        if pending:
            available_modes.append("next")

        # 决定当前选中模式
        if clean_mode is not None:
            selected_mode = clean_mode
        elif clean_oid and any(p["order_id"] == clean_oid for p in pending):
            selected_mode = "next"
        elif failed_info is not None and not already_requeued:
            reasons = (str(snap.get("pause_reason") or ""), str(failed_info.get("abort_reason") or ""))
            if failed_can_continue and any(
                r == "manual_stop"
                or r.startswith("manual_intervention_required:")
                or r.startswith("visual_anomaly:")
                for r in reasons
            ):
                selected_mode = "continue"
            else:
                selected_mode = "retry"
        elif pending:
            selected_mode = "next"
        else:
            selected_mode = "unpause"

        explicit_step: int | None = None
        if start_step_index is not None:
            explicit_step = int(start_step_index)
            if explicit_step < 0:
                raise ValueError("起始步骤索引不能为负数")

        if selected_mode in {"continue", "retry"} and failed_info is None:
            selected_mode = "next" if pending else "unpause"
        elif selected_mode == "continue" and explicit_step is None and not failed_can_continue:
            selected_mode = "retry"

        candidates = [
            {
                "order_id": item["order_id"],
                "display_no": item["display_no"],
                "order": item["order"],
                "eta_start_min": item["eta_start_min"],
            }
            for item in pending
        ]

        target: dict[str, Any] | None = None
        chosen_start_index = 0
        if selected_mode in {"continue", "retry"}:
            target = failed_order
            if explicit_step is not None:
                if failed_plan and explicit_step >= len(failed_plan):
                    raise ValueError(f"起始步骤索引超出范围: {explicit_step}")
                chosen_start_index = explicit_step
                selected_mode = "continue" if chosen_start_index > 0 else "retry"
            else:
                chosen_start_index = failed_passed_count if selected_mode == "continue" else 0
        elif selected_mode in {"next", "skip"}:
            if clean_oid and any(item["order_id"] == clean_oid for item in pending):
                target = next(item for item in pending if item["order_id"] == clean_oid)
            elif clean_oid and selected_mode == "next" and failed_order is None:
                raise KeyError(f"待制作队列中未找到订单: {clean_oid}")
            elif pending:
                target = pending[0]

        if target is None:
            empty_mode = "skip" if (selected_mode == "skip" and failed_info is not None) else "unpause"
            return {
                "ok": True,
                "paused": snap["paused"],
                "pause_reason": snap["pause_reason"],
                "mode": empty_mode,
                "available_modes": available_modes,
                "failed_order": failed_info,
                "has_target": False,
                "target_order": None,
                "candidates": candidates,
                "robot": robot,
                "start_step_index": 0,
                "plan_steps": [],
                "first_station": "",
                "first_station_pose": [],
                "needs_return_nav": False,
                "distance_m": None,
                "yaw_diff_deg": None,
                "warnings": [],
            }

        if target is failed_order and failed_plan:
            plan_steps = failed_plan
        else:
            recipe = resolve_recipe(target["order"], None, cfg.recipes, cfg.drinks) or {}
            plan_steps = [dict(s) for s in (recipe.get("plan_steps") or [])]
        remaining_steps = plan_steps[chosen_start_index:]
        first_station = ""
        for step in remaining_steps:
            st = str(step.get("station") or "").strip()
            if st and _station_is_navigable(cfg, st):
                first_station = st
                break

        station_cfg = cfg.stations.get(first_station, {}) if first_station else {}
        raw_target_pose = station_cfg.get("pose") if isinstance(station_cfg, dict) else None
        target_pose = list(raw_target_pose) if isinstance(raw_target_pose, (list, tuple)) and len(raw_target_pose) >= 3 else []

        distance_m: float | None = None
        yaw_diff_deg: float | None = None
        if len(robot["pose"]) >= 3 and len(target_pose) >= 3:
            distance_m = round(math.hypot(robot["pose"][0] - target_pose[0], robot["pose"][1] - target_pose[1]), 3)
            yaw_diff_deg = round(_angle_diff_deg(robot["pose"][2], target_pose[2]), 1)

        needs_return_nav = False
        if cfg.navigation_enabled and first_station:
            robot_station = str(robot.get("station") or "")
            expected_names = {first_station, str(station_cfg.get("name", "")) if isinstance(station_cfg, dict) else ""}
            if robot_station not in expected_names:
                needs_return_nav = True

        warnings: list[str] = []
        if cfg.navigation_enabled and first_station:
            if not robot["nav_online"]:
                warnings.append(f"导航服务离线（{robot['error'] or 'unreachable'}）")
            elif robot["nav_state"] not in {"idle", "ready"}:
                warnings.append(f"底盘当前状态为 {robot['nav_state']}，请确认已停稳")
            if cfg.impl_for("nav") == "remote" and not robot["origin_calibrated"]:
                warnings.append("未标定软原点，将使用底盘默认原点")
            if needs_return_nav:
                dist_hint = f"（偏离 {distance_m:.2f}m）" if distance_m is not None else ""
                warnings.append(f"当前不在「{first_station}」{dist_hint}，确认后将先导航回位")

        return {
            "ok": True,
            "paused": snap["paused"],
            "pause_reason": snap["pause_reason"],
            "mode": selected_mode,
            "available_modes": available_modes,
            "failed_order": failed_info,
            "has_target": True,
            "target_order": target,
            "candidates": candidates,
            "robot": robot,
            "start_step_index": chosen_start_index,
            "plan_steps": [
                {
                    "index": idx,
                    "id": str(s.get("id", "")),
                    "station": str(s.get("station", "")),
                    "navigable_station": _station_is_navigable(cfg, str(s.get("station") or "").strip()),
                    "already_passed": idx < chosen_start_index,
                }
                for idx, s in enumerate(plan_steps)
            ],
            "first_station": first_station,
            "first_station_pose": target_pose,
            "needs_return_nav": needs_return_nav,
            "distance_m": distance_m,
            "yaw_diff_deg": yaw_diff_deg,
            "warnings": warnings,
        }

    def resume(
        self,
        order_id: str | None = None,
        *,
        mode: str | None = None,
        start_step_index: int | None = None,
    ) -> dict[str, Any]:
        """解除暂停并按选定模式恢复：continue（断点/指定步续作）/ retry（原单重做）/ next（做下一单）/ unpause。"""
        clean_mode = str(mode or "next").strip().lower()
        clean_oid = str(order_id or "").strip() or None
        if clean_mode not in {"continue", "retry", "next", "skip", "unpause"}:
            raise ValueError(f"不支持的恢复模式: {mode}")

        snap = self.store.snapshot()
        if clean_mode != "unpause" and snap.get("active") is not None:
            raise ValueError("当前订单正在制作中，请等待本单完成或暂停/急停后再执行继续/重做")

        if clean_mode in {"continue", "retry"}:
            cfg = self._config_loader()
            failed_order = self._find_interrupted_failed_order(snap, explicit_order_id=clean_oid)
            if failed_order is None:
                raise KeyError("未找到可重做或续作的失败订单")
            if start_step_index is not None:
                idx = int(start_step_index)
                recipe = resolve_recipe(failed_order["order"], None, cfg.recipes, cfg.drinks) or {}
                plan_steps = [dict(s) for s in (recipe.get("plan_steps") or [])]
                if idx < 0 or (plan_steps and idx >= len(plan_steps)):
                    raise ValueError(f"起始步骤索引超出范围: {idx}")
                if idx == 0:
                    self.store.restore_failed_to_top(failed_order["order_id"], resume_step_index=0)
                else:
                    _, auto_prior, _ = self._extract_resumable_progress(failed_order, plan_steps)
                    prior_steps: list[dict[str, Any]] = [
                        dict(auto_prior[i]) if i < len(auto_prior) else {"vision_reason": "人工指定跳过"}
                        for i in range(idx)
                    ]
                    self.store.restore_failed_to_top(
                        failed_order["order_id"],
                        resume_step_index=idx,
                        prior_steps=prior_steps,
                    )
            elif clean_mode == "continue":
                recipe = resolve_recipe(failed_order["order"], None, cfg.recipes, cfg.drinks) or {}
                plan_steps = [dict(s) for s in (recipe.get("plan_steps") or [])]
                passed_count, prior_steps, can_continue = self._extract_resumable_progress(failed_order, plan_steps)
                if not can_continue:
                    raise ValueError("该订单无可续作的已完成步骤，请选择「重做本单」")
                self.store.restore_failed_to_top(
                    failed_order["order_id"],
                    resume_step_index=passed_count,
                    prior_steps=prior_steps,
                )
            else:
                self.store.restore_failed_to_top(failed_order["order_id"], resume_step_index=0)
        elif clean_mode in {"next", "skip"}:
            paused_order = snap.get("paused_order")
            if isinstance(paused_order, dict) and paused_order.get("order_id"):
                self.store.finalize_paused_order(str(paused_order["order_id"]))
            if clean_mode == "next" and clean_oid:
                self.store.move_to_top(clean_oid)

        snap = self.store.set_paused(False, reason="")
        self._wake()
        return snap

    def _worker_loop(self) -> None:
        while not self._shutdown:
            snap = self.store.snapshot(history_limit=1)
            if snap["paused"] or not snap["pending"]:
                with self._cond:
                    if self._shutdown:
                        break
                    self._cond.wait(timeout=0.5)
                continue

            if not self._run_lock.acquire(blocking=False):
                with self._cond:
                    if self._shutdown:
                        break
                    self._cond.wait(timeout=0.1)
                continue

            claimed: dict[str, Any] | None = None
            stop_event = threading.Event()
            try:
                latest = self.store.snapshot(history_limit=1)
                if latest["paused"]:
                    continue
                next_item = self.store.next_pending()
                if next_item is None:
                    continue
                claimed = self.store.mark_making(next_item["order_id"])
                if claimed is None:
                    continue

                order_id = claimed["order_id"]
                run_id = f"{order_id}:{uuid.uuid4().hex[:6]}"
                with self._control_lock:
                    self._on_run_start(run_id, stop_event)

                def _forward_progress(progress: dict[str, Any], item: dict[str, Any] = claimed) -> None:
                    enriched = {
                        **progress,
                        "order_id": item["order_id"],
                        "seq_no": item["seq_no"],
                        "display_no": item["display_no"],
                    }
                    self._on_progress(enriched)

                result: dict[str, Any]
                try:
                    claimed_meta = claimed.get("meta") if isinstance(claimed.get("meta"), dict) else {}
                    run_payload: dict[str, Any] = {"order": claimed["order"], "cups": claimed["cups"]}
                    resume_idx = int(claimed_meta.get("resume_step_index", 0) or 0)
                    if resume_idx > 0:
                        run_payload["start_step_index"] = resume_idx
                        if isinstance(claimed_meta.get("resume_prior_steps"), list):
                            run_payload["prior_steps"] = claimed_meta["resume_prior_steps"]
                    result = self._order_runner(
                        run_payload,
                        stop_event=stop_event,
                        on_progress=_forward_progress,
                        run_id=run_id,
                    )
                except Exception as exc:
                    print(
                        f"[queue] order_id={order_id} 执行异常: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    result = {
                        "ok": False,
                        "stopped": stop_event.is_set(),
                        "error": f"订单执行异常（{type(exc).__name__}）",
                        "summaries": [],
                    }

                summaries = result.get("summaries") if isinstance(result.get("summaries"), list) else []
                cup_summary = summaries[-1] if summaries and isinstance(summaries[-1], dict) else None
                ok = bool(result.get("ok")) and not stop_event.is_set() and not bool(result.get("stopped"))
                abort_reason, failed_step, failed_station = _extract_failure_info(result)
                if ok:
                    self.store.mark_finished(
                        order_id,
                        ok=True,
                        summary=cup_summary,
                    )
                else:
                    pause_reason = abort_reason or ("manual_stop" if stop_event.is_set() else "order_failed")
                    self.store.mark_paused(
                        order_id,
                        summary=cup_summary,
                        abort_reason=pause_reason,
                        failed_step=failed_step,
                        failed_station=failed_station,
                    )
                    self.store.set_paused(True, reason=pause_reason)
                with self._control_lock:
                    self._on_run_finish(run_id, result)
            finally:
                self._run_lock.release()
                # 给短暂停顿防极端空转，但正常连续单几乎无感（10ms）。
                if claimed is not None and not self._shutdown:
                    time.sleep(0.01)
