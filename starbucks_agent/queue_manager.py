"""常驻单本体串行订单队列调度器与 Agent 续作前定位核查。"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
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

    def requeue_to_top(self, order_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        created, snap = self.store.requeue_order_to_top(order_id)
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

    def resume_preview(self, order_id: str | None = None) -> dict[str, Any]:
        """继续制作前的 Agent 介入核查：确定下一单 + 读取实时定位 + 核对 YAML 首步工位。"""
        cfg = self._config_loader()
        snap = self.store.snapshot()
        pending = snap["pending"]
        robot = self._query_live_robot_pose(cfg)

        target: dict[str, Any] | None = None
        if order_id:
            clean = str(order_id).strip()
            target = next((item for item in pending if item["order_id"] == clean), None)
            if target is None:
                raise KeyError(f"待制作队列中未找到订单: {clean}")
        elif pending:
            target = pending[0]

        if target is None:
            return {
                "ok": True,
                "paused": snap["paused"],
                "pause_reason": snap["pause_reason"],
                "has_target": False,
                "target_order": None,
                "candidates": [],
                "robot": robot,
                "plan_steps": [],
                "first_station": "",
                "first_station_pose": [],
                "needs_return_nav": False,
                "distance_m": None,
                "yaw_diff_deg": None,
                "warnings": ["当前没有待制作订单；如需重做失败订单，请先点击失败单的「一键重做并置顶」或新下一单。"],
            }

        recipe = resolve_recipe(target["order"], None, cfg.recipes, cfg.drinks) or {}
        plan_steps = [dict(s) for s in (recipe.get("plan_steps") or [])]
        first_station = ""
        for step in plan_steps:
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
                warnings.append(f"导航服务 8002 当前离线或异常（{robot['error'] or 'unreachable'}），启动后回位会失败。")
            elif robot["nav_state"] not in {"idle", "ready"}:
                warnings.append(f"导航服务当前状态为 {robot['nav_state']}，请确认底盘已完全停止。")
            if cfg.impl_for("nav") == "remote" and not robot["origin_calibrated"]:
                warnings.append("当前未标定软原点（使用底盘默认硬件原点），请确认现场坐标基准一致。")
            if needs_return_nav:
                dist_hint = f"（当前偏离约 {distance_m:.2f}m）" if distance_m is not None else ""
                warnings.append(f"机器人当前不在「{first_station}」{dist_hint}，确认继续后 Agent 将先经安全门禁导航回到「{first_station}」，再严格按 YAML 执行。")

        return {
            "ok": True,
            "paused": snap["paused"],
            "pause_reason": snap["pause_reason"],
            "has_target": True,
            "target_order": target,
            "candidates": [
                {
                    "order_id": item["order_id"],
                    "display_no": item["display_no"],
                    "order": item["order"],
                    "eta_start_min": item["eta_start_min"],
                }
                for item in pending
            ],
            "robot": robot,
            "plan_steps": [
                {"id": str(s.get("id", "")), "station": str(s.get("station", ""))}
                for s in plan_steps
            ],
            "first_station": first_station,
            "first_station_pose": target_pose,
            "needs_return_nav": needs_return_nav,
            "distance_m": distance_m,
            "yaw_diff_deg": yaw_diff_deg,
            "warnings": warnings,
        }

    def resume(self, order_id: str | None = None) -> dict[str, Any]:
        """解除暂停；若指定了待制作订单，先将其置顶作为下一单，再唤醒串行调度线程。"""
        if order_id:
            self.store.move_to_top(str(order_id).strip())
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
                with self._control_lock:
                    self._on_run_start(order_id, stop_event)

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
                    result = self._order_runner(
                        {"order": claimed["order"], "cups": claimed["cups"]},
                        stop_event=stop_event,
                        on_progress=_forward_progress,
                        run_id=order_id,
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
                self.store.mark_finished(
                    order_id,
                    ok=ok,
                    summary=cup_summary,
                    abort_reason="" if ok else (abort_reason or "order_failed"),
                    failed_step="" if ok else failed_step,
                    failed_station="" if ok else failed_station,
                )
                if not ok:
                    pause_reason = abort_reason or ("manual_stop" if stop_event.is_set() else "order_failed")
                    self.store.set_paused(True, reason=pause_reason)
                with self._control_lock:
                    self._on_run_finish(order_id, result)
            finally:
                self._run_lock.release()
                # 给短暂停顿防极端空转，但正常连续单几乎无感（10ms）。
                if claimed is not None and not self._shutdown:
                    time.sleep(0.01)
