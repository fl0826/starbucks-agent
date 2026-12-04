"""SQLite 持久化订单存储、排队顺序管理与实时预计开始时间计算。"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol


DEFAULT_EST_ORDER_S = 120
SCHEMA_VERSION = 1
TERMINAL_STATUSES = ("completed", "failed", "cancelled")
ALL_STATUSES = ("pending", "making", "paused", "completed", "failed", "cancelled")


class OrderStore(Protocol):
    """订单中台持久化接口；当前由 SQLiteOrderStore 实现，未来可无痛扩展 PostgreSQL。"""

    def enqueue_many(
        self,
        items: list[dict[str, Any]],
        *,
        device_id: str = "",
        source: str = "admin",
        to_top: bool = False,
    ) -> list[dict[str, Any]]: ...

    def snapshot(self, *, history_limit: int = 80) -> dict[str, Any]: ...

    def get_order(self, order_id: str) -> dict[str, Any] | None: ...

    def next_pending(self) -> dict[str, Any] | None: ...

    def mark_making(self, order_id: str) -> dict[str, Any] | None: ...

    def mark_paused(
        self,
        order_id: str,
        *,
        summary: dict[str, Any] | None = None,
        abort_reason: str = "",
        failed_step: str = "",
        failed_station: str = "",
    ) -> dict[str, Any] | None: ...

    def finalize_paused_order(
        self,
        order_id: str,
        *,
        status: str | None = None,
        abort_reason: str | None = None,
    ) -> dict[str, Any] | None: ...

    def mark_finished(
        self,
        order_id: str,
        *,
        ok: bool,
        summary: dict[str, Any] | None = None,
        abort_reason: str = "",
        failed_step: str = "",
        failed_station: str = "",
    ) -> dict[str, Any] | None: ...

    def reorder_pending(self, order_ids: list[str]) -> dict[str, Any]: ...

    def move_to_top(self, order_id: str) -> dict[str, Any]: ...

    def requeue_order_to_top(self, order_id: str, *, to_top: bool = True) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def restore_failed_to_top(
        self,
        order_id: str,
        *,
        resume_step_index: int = 0,
        prior_steps: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def cancel_pending(
        self,
        order_ids: list[str] | None = None,
        *,
        clear_all: bool = False,
    ) -> tuple[int, dict[str, Any]]: ...

    def clear_history(
        self,
        order_ids: list[str] | None = None,
        *,
        status_filter: str | None = None,
        clear_all: bool = False,
    ) -> tuple[int, dict[str, Any]]: ...

    def set_paused(self, paused: bool, reason: str = "") -> dict[str, Any]: ...

    def recover_after_restart(self) -> dict[str, Any]: ...

    def list_by_device(self, device_id: str, *, recent_window_s: float = 900.0) -> dict[str, Any]: ...

    def close(self) -> None: ...


class SQLiteOrderStore:
    """单机 WAL 模式 SQLite 订单库：支持重启保留、拖拽重排、批量清理与扩展 JSON 槽位。"""

    _ORDER_COLUMNS: dict[str, str] = {
        "order_id": "TEXT PRIMARY KEY",
        "day_key": "TEXT NOT NULL DEFAULT ''",
        "seq_no": "INTEGER NOT NULL DEFAULT 0",
        "device_id": "TEXT NOT NULL DEFAULT ''",
        "source": "TEXT NOT NULL DEFAULT 'admin'",
        "order_text": "TEXT NOT NULL DEFAULT ''",
        "drink_id": "TEXT NOT NULL DEFAULT ''",
        "cups": "INTEGER NOT NULL DEFAULT 1",
        "status": "TEXT NOT NULL DEFAULT 'pending'",
        "queue_pos": "REAL NOT NULL DEFAULT 0",
        "est_duration_s": f"INTEGER NOT NULL DEFAULT {DEFAULT_EST_ORDER_S}",
        "created_at": "REAL NOT NULL DEFAULT 0",
        "started_at": "REAL",
        "finished_at": "REAL",
        "failed_step": "TEXT NOT NULL DEFAULT ''",
        "failed_station": "TEXT NOT NULL DEFAULT ''",
        "abort_reason": "TEXT NOT NULL DEFAULT ''",
        "meta_json": "TEXT NOT NULL DEFAULT '{}'",
        "summary_json": "TEXT NOT NULL DEFAULT ''",
    }

    _STATE_COLUMNS: dict[str, str] = {
        "id": "INTEGER PRIMARY KEY CHECK (id = 1)",
        "paused": "INTEGER NOT NULL DEFAULT 0",
        "pause_reason": "TEXT NOT NULL DEFAULT ''",
        "schema_version": f"INTEGER NOT NULL DEFAULT {SCHEMA_VERSION}",
        "last_day_key": "TEXT NOT NULL DEFAULT ''",
        "last_seq_no": "INTEGER NOT NULL DEFAULT 0",
        "updated_at": "REAL NOT NULL DEFAULT 0",
    }

    def __init__(self, path: str | Path = "runs/orders.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path),
            timeout=10.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._init_schema_locked()

    def _init_schema_locked(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        order_cols = ", ".join(f"{name} {ddl}" for name, ddl in self._ORDER_COLUMNS.items())
        state_cols = ", ".join(f"{name} {ddl}" for name, ddl in self._STATE_COLUMNS.items())
        self._conn.execute(f"CREATE TABLE IF NOT EXISTS orders ({order_cols})")
        self._conn.execute(f"CREATE TABLE IF NOT EXISTS queue_state ({state_cols})")
        self._migrate_table_locked("orders", self._ORDER_COLUMNS)
        self._migrate_table_locked("queue_state", self._STATE_COLUMNS)
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_orders_status_pos "
            "ON orders (status, queue_pos, created_at, seq_no)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_orders_device_status "
            "ON orders (device_id, status, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_orders_finished "
            "ON orders (status, finished_at DESC, created_at DESC)"
        )
        now = time.time()
        self._conn.execute(
            "INSERT OR IGNORE INTO queue_state "
            "(id, paused, pause_reason, schema_version, last_day_key, last_seq_no, updated_at) "
            "VALUES (1, 0, '', ?, '', 0, ?)",
            (SCHEMA_VERSION, now),
        )
        self._conn.execute(
            "UPDATE queue_state SET schema_version = ? WHERE id = 1",
            (SCHEMA_VERSION,),
        )
        self._conn.commit()

    def _migrate_table_locked(self, table: str, expected: dict[str, str]) -> None:
        """幂等补齐新增列，确保未来扩展字段时不破坏旧数据库文件。"""
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        existing = {str(row["name"]) for row in rows}
        for col, ddl in expected.items():
            if col not in existing and "PRIMARY KEY" not in ddl:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    @staticmethod
    def _parse_json(raw: Any, fallback: Any) -> Any:
        if not raw or not isinstance(raw, str):
            return fallback
        try:
            return json.loads(raw)
        except ValueError:
            return fallback

    def _row_to_dict(self, row: sqlite3.Row, *, include_summary: bool = False) -> dict[str, Any]:
        summary_raw = str(row["summary_json"] or "")
        meta = self._parse_json(row["meta_json"], {})
        if not isinstance(meta, dict):
            meta = {}
        item: dict[str, Any] = {
            "order_id": str(row["order_id"]),
            "day_key": str(row["day_key"]),
            "seq_no": int(row["seq_no"]),
            "display_no": f"#{int(row['seq_no'])}",
            "device_id": str(row["device_id"] or ""),
            "source": str(row["source"] or "admin"),
            "order": str(row["order_text"]),
            "drink_id": str(row["drink_id"] or ""),
            "cups": int(row["cups"] or 1),
            "status": str(row["status"]),
            "queue_pos": float(row["queue_pos"]),
            "est_duration_s": max(1, int(row["est_duration_s"] or DEFAULT_EST_ORDER_S)),
            "created_at": float(row["created_at"] or 0.0),
            "started_at": float(row["started_at"]) if row["started_at"] is not None else None,
            "finished_at": float(row["finished_at"]) if row["finished_at"] is not None else None,
            "failed_step": str(row["failed_step"] or ""),
            "failed_station": str(row["failed_station"] or ""),
            "abort_reason": str(row["abort_reason"] or ""),
            "meta": meta,
            "has_summary": bool(summary_raw),
        }
        if include_summary and summary_raw:
            parsed = self._parse_json(summary_raw, None)
            if isinstance(parsed, dict):
                item["summary"] = parsed
        return item

    def _next_seq_locked(self, day_key: str) -> int:
        row = self._conn.execute(
            "SELECT last_day_key, last_seq_no FROM queue_state WHERE id = 1"
        ).fetchone()
        last_day = str(row["last_day_key"] or "") if row else ""
        last_seq = int(row["last_seq_no"] or 0) if row else 0
        seq_no = (last_seq + 1) if last_day == day_key else 1
        # 兜底：若已有当天更大序号则取更大值，防止手动改库冲突。
        max_row = self._conn.execute(
            "SELECT COALESCE(MAX(seq_no), 0) AS mx FROM orders WHERE day_key = ?",
            (day_key,),
        ).fetchone()
        if max_row is not None:
            seq_no = max(seq_no, int(max_row["mx"]) + 1)
        self._conn.execute(
            "UPDATE queue_state SET last_day_key = ?, last_seq_no = ?, updated_at = ? WHERE id = 1",
            (day_key, seq_no, time.time()),
        )
        return seq_no

    def _normalize_pending_positions_locked(self) -> None:
        rows = self._conn.execute(
            "SELECT order_id FROM orders WHERE status = 'pending' "
            "ORDER BY queue_pos ASC, created_at ASC, seq_no ASC"
        ).fetchall()
        for idx, row in enumerate(rows):
            self._conn.execute(
                "UPDATE orders SET queue_pos = ? WHERE order_id = ?",
                ((idx + 1) * 1000.0, row["order_id"]),
            )

    def enqueue_many(
        self,
        items: list[dict[str, Any]],
        *,
        device_id: str = "",
        source: str = "admin",
        to_top: bool = False,
    ) -> list[dict[str, Any]]:
        if not items:
            raise ValueError("订单列表不能为空")
        now = time.time()
        day_key = time.strftime("%Y%m%d", time.localtime(now))
        created_ids: list[str] = []
        with self._lock:
            if to_top:
                min_row = self._conn.execute(
                    "SELECT MIN(queue_pos) AS mn FROM orders WHERE status = 'pending'"
                ).fetchone()
                base_pos = float(min_row["mn"]) if (min_row and min_row["mn"] is not None) else 1000.0
                start_pos = base_pos - (len(items) + 1) * 1000.0
            else:
                max_row = self._conn.execute(
                    "SELECT COALESCE(MAX(queue_pos), 0) AS mx FROM orders WHERE status = 'pending'"
                ).fetchone()
                start_pos = float(max_row["mx"] or 0.0) + 1000.0

            for idx, raw in enumerate(items):
                order_text = str(raw.get("order") or "").strip()
                if not order_text:
                    raise ValueError("订单内容不能为空")
                drink_id = str(raw.get("drink_id") or "").strip()
                cups = max(1, min(int(raw.get("cups", 1) or 1), 20))
                est_s = max(1, int(raw.get("est_duration_s", DEFAULT_EST_ORDER_S * cups) or DEFAULT_EST_ORDER_S))
                meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
                seq_no = self._next_seq_locked(day_key)
                order_id = f"ORD-{day_key}-{seq_no:04d}-{uuid.uuid4().hex[:4]}"
                queue_pos = start_pos + idx * 1000.0
                self._conn.execute(
                    "INSERT INTO orders ("
                    "order_id, day_key, seq_no, device_id, source, order_text, drink_id, cups, "
                    "status, queue_pos, est_duration_s, created_at, meta_json"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                    (
                        order_id,
                        day_key,
                        seq_no,
                        str(device_id or "").strip()[:128],
                        str(raw.get("source") or source or "admin").strip()[:32],
                        order_text[:200],
                        drink_id[:64],
                        cups,
                        queue_pos,
                        est_s,
                        now + idx * 1e-4,
                        json.dumps(meta, ensure_ascii=False),
                    ),
                )
                created_ids.append(order_id)
            if to_top:
                self._normalize_pending_positions_locked()
            self._conn.commit()
            orders = [self.get_order(oid) for oid in created_ids]
            return [order for order in orders if order is not None]

    def get_order(self, order_id: str, *, include_summary: bool = True) -> dict[str, Any] | None:
        clean = str(order_id or "").strip()
        if not clean:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (clean,),
            ).fetchone()
            return self._row_to_dict(row, include_summary=include_summary) if row else None

    def next_pending(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM orders WHERE status = 'pending' "
                "ORDER BY queue_pos ASC, created_at ASC, seq_no ASC LIMIT 1"
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def mark_making(self, order_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE orders SET status = 'making', started_at = ?, finished_at = NULL, "
                "abort_reason = '', failed_step = '', failed_station = '' "
                "WHERE order_id = ? AND status = 'pending'",
                (now, order_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            return self.get_order(order_id, include_summary=False)

    def mark_paused(
        self,
        order_id: str,
        *,
        summary: dict[str, Any] | None = None,
        abort_reason: str = "",
        failed_step: str = "",
        failed_station: str = "",
    ) -> dict[str, Any] | None:
        """将执行中被暂停或异常中断的订单保留在队列首位（status='paused'），不提前移入历史。"""
        summary_text = json.dumps(summary, ensure_ascii=False) if isinstance(summary, dict) else ""
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_json, summary_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            meta = self._parse_json(row["meta_json"], {}) if row else {}
            if not isinstance(meta, dict):
                meta = {}
            meta.pop("resume_step_index", None)
            meta.pop("resume_prior_steps", None)
            final_summary = summary_text if summary_text else (str(row["summary_json"] or "") if row else "")
            self._conn.execute(
                "UPDATE orders SET status = 'paused', finished_at = NULL, abort_reason = ?, "
                "failed_step = ?, failed_station = ?, meta_json = ?, summary_json = ? "
                "WHERE order_id = ?",
                (
                    str(abort_reason or "")[:300],
                    str(failed_step or "")[:64],
                    str(failed_station or "")[:80],
                    json.dumps(meta, ensure_ascii=False),
                    final_summary,
                    order_id,
                ),
            )
            self._conn.commit()
            return self.get_order(order_id, include_summary=True)

    def finalize_paused_order(
        self,
        order_id: str,
        *,
        status: str | None = None,
        abort_reason: str | None = None,
    ) -> dict[str, Any] | None:
        """当人工明确跳过或放弃已暂停订单时，才将其结案移入历史记录。"""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT status, abort_reason, meta_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is None or str(row["status"]) != "paused":
                return None
            existing_reason = str(row["abort_reason"] or "")
            final_reason = str(abort_reason) if abort_reason is not None else existing_reason
            if status in TERMINAL_STATUSES:
                final_status = str(status)
            elif existing_reason in {"", "manual_stop", "manual_pause", "cancelled_by_admin"}:
                final_status = "cancelled"
                if not final_reason or final_reason == "manual_stop":
                    final_reason = "cancelled_by_admin"
            else:
                final_status = "failed"
            meta = self._parse_json(row["meta_json"], {})
            if not isinstance(meta, dict):
                meta = {}
            meta.pop("resume_step_index", None)
            meta.pop("resume_prior_steps", None)
            self._conn.execute(
                "UPDATE orders SET status = ?, finished_at = ?, abort_reason = ?, meta_json = ? "
                "WHERE order_id = ?",
                (final_status, now, final_reason[:300], json.dumps(meta, ensure_ascii=False), order_id),
            )
            self._conn.commit()
            return self.get_order(order_id, include_summary=True)

    def mark_finished(
        self,
        order_id: str,
        *,
        ok: bool,
        summary: dict[str, Any] | None = None,
        abort_reason: str = "",
        failed_step: str = "",
        failed_station: str = "",
    ) -> dict[str, Any] | None:
        now = time.time()
        status = "completed" if ok else "failed"
        summary_text = json.dumps(summary, ensure_ascii=False) if isinstance(summary, dict) else ""
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_json FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            meta = self._parse_json(row["meta_json"], {}) if row else {}
            if not isinstance(meta, dict):
                meta = {}
            meta.pop("resume_step_index", None)
            meta.pop("resume_prior_steps", None)
            self._conn.execute(
                "UPDATE orders SET status = ?, finished_at = ?, abort_reason = ?, "
                "failed_step = ?, failed_station = ?, meta_json = ?, summary_json = ? "
                "WHERE order_id = ?",
                (
                    status,
                    now,
                    str(abort_reason or "")[:300],
                    str(failed_step or "")[:64],
                    str(failed_station or "")[:80],
                    json.dumps(meta, ensure_ascii=False),
                    summary_text,
                    order_id,
                ),
            )
            self._conn.commit()
            return self.get_order(order_id, include_summary=True)

    def set_paused(self, paused: bool, reason: str = "") -> dict[str, Any]:
        with self._lock:
            self._conn.execute(
                "UPDATE queue_state SET paused = ?, pause_reason = ?, updated_at = ? WHERE id = 1",
                (1 if paused else 0, str(reason or "")[:300] if paused else "", time.time()),
            )
            self._conn.commit()
            return self.snapshot()

    def recover_after_restart(self) -> dict[str, Any]:
        """进程重启自检：中断中的 making 订单安全留在本队列首位（status='paused'），存在待做/暂停单时自动暂停队列。"""
        now = time.time()
        with self._lock:
            making_rows = self._conn.execute(
                "SELECT order_id FROM orders WHERE status = 'making'"
            ).fetchall()
            interrupted = [str(r["order_id"]) for r in making_rows]
            for oid in interrupted:
                self._conn.execute(
                    "UPDATE orders SET status = 'paused', finished_at = NULL, "
                    "abort_reason = 'service_restarted', failed_step = 'interrupted' "
                    "WHERE order_id = ?",
                    (oid,),
                )
            paused_count = int(
                self._conn.execute("SELECT COUNT(*) FROM orders WHERE status = 'paused'").fetchone()[0]
            )
            pending_count = int(
                self._conn.execute("SELECT COUNT(*) FROM orders WHERE status = 'pending'").fetchone()[0]
            )
            if interrupted or paused_count > 0 or pending_count > 0:
                reason = (
                    "service_restarted_interrupted"
                    if interrupted
                    else "service_restarted_pending"
                )
                self._conn.execute(
                    "UPDATE queue_state SET paused = 1, pause_reason = ?, updated_at = ? WHERE id = 1",
                    (reason, now),
                )
            self._conn.commit()
            snap = self.snapshot()
            snap["recovered_interrupted"] = interrupted
            return snap

    def reorder_pending(self, order_ids: list[str]) -> dict[str, Any]:
        if not isinstance(order_ids, list):
            raise ValueError("order_ids 必须是列表")
        with self._lock:
            rows = self._conn.execute(
                "SELECT order_id FROM orders WHERE status = 'pending' "
                "ORDER BY queue_pos ASC, created_at ASC, seq_no ASC"
            ).fetchall()
            existing = [str(r["order_id"]) for r in rows]
            existing_set = set(existing)
            ordered: list[str] = []
            seen: set[str] = set()
            for raw_id in order_ids:
                oid = str(raw_id or "").strip()
                if oid in existing_set and oid not in seen:
                    ordered.append(oid)
                    seen.add(oid)
            # 并发入队但前端尚未看到的待制作单追加在末尾，绝不丢单。
            for oid in existing:
                if oid not in seen:
                    ordered.append(oid)
            for idx, oid in enumerate(ordered):
                self._conn.execute(
                    "UPDATE orders SET queue_pos = ? WHERE order_id = ?",
                    ((idx + 1) * 1000.0, oid),
                )
            self._conn.commit()
            return self.snapshot()

    def move_to_top(self, order_id: str) -> dict[str, Any]:
        clean = str(order_id or "").strip()
        if not clean:
            raise ValueError("order_id 不能为空")
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM orders WHERE order_id = ?",
                (clean,),
            ).fetchone()
            if row is None:
                raise KeyError(f"订单不存在: {clean}")
            if str(row["status"]) != "pending":
                raise ValueError("只有待制作订单允许置顶或插队")
            existing = [
                str(r["order_id"])
                for r in self._conn.execute(
                    "SELECT order_id FROM orders WHERE status = 'pending' "
                    "ORDER BY queue_pos ASC, created_at ASC, seq_no ASC"
                ).fetchall()
            ]
            reordered = [clean, *[oid for oid in existing if oid != clean]]
            for idx, oid in enumerate(reordered):
                self._conn.execute(
                    "UPDATE orders SET queue_pos = ? WHERE order_id = ?",
                    ((idx + 1) * 1000.0, oid),
                )
            self._conn.commit()
            return self.snapshot()

    def requeue_order_to_top(self, order_id: str, *, to_top: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
        """复制指定订单按原规格生成新单；to_top=True 插队到最前（重做），False 加入队尾（再来一单）。"""
        with self._lock:
            orig = self.get_order(order_id, include_summary=False)
            if orig is None:
                raise KeyError(f"订单不存在: {order_id}")
            meta = dict(orig.get("meta") or {})
            meta["requeue_of"] = orig["order_id"]
            meta["requeue_from_seq"] = orig["seq_no"]
            src = "requeue" if to_top else "admin"
            created = self.enqueue_many(
                [{
                    "order": orig["order"],
                    "drink_id": orig["drink_id"],
                    "cups": orig["cups"],
                    "est_duration_s": orig["est_duration_s"],
                    "source": src,
                    "meta": meta,
                }],
                device_id=orig["device_id"],
                source=src,
                to_top=to_top,
            )
            return created[0], self.snapshot()

    def restore_failed_to_top(
        self,
        order_id: str,
        *,
        resume_step_index: int = 0,
        prior_steps: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """原地把失败/中断订单放回待制作第 1 位（沿用原单号，不新建重复订单）。

        resume_step_index > 0 表示从断点步骤继续本单；0 表示从第 1 步重做本单。
        """
        clean = str(order_id or "").strip()
        if not clean:
            raise ValueError("order_id 不能为空")
        step_idx = max(0, int(resume_step_index or 0))
        with self._lock:
            orig = self.get_order(clean, include_summary=True)
            if orig is None:
                raise KeyError(f"订单不存在: {clean}")
            if orig["status"] not in ("paused", "failed"):
                raise ValueError("只有已暂停或失败订单支持原地重做或继续本单")
            min_row = self._conn.execute(
                "SELECT MIN(queue_pos) AS mn FROM orders WHERE status = 'pending'"
            ).fetchone()
            base_pos = float(min_row["mn"]) if (min_row and min_row["mn"] is not None) else 1000.0
            meta = dict(orig.get("meta") or {})
            meta["retry_count"] = int(meta.get("retry_count", 0) or 0) + 1
            if orig.get("abort_reason"):
                meta["last_abort_reason"] = orig["abort_reason"]
            if step_idx > 0:
                meta["resume_step_index"] = step_idx
                meta["resume_prior_steps"] = list(prior_steps or [])
                meta["resume_mode"] = "continue"
                # 断点续作保留原 summary_json 至 mark_finished 覆写，避免续作途中服务重启丢失已通过步骤账本。
                self._conn.execute(
                    "UPDATE orders SET status = 'pending', queue_pos = ?, started_at = NULL, "
                    "finished_at = NULL, abort_reason = '', failed_step = '', failed_station = '', "
                    "meta_json = ? WHERE order_id = ?",
                    (base_pos - 1000.0, json.dumps(meta, ensure_ascii=False), clean),
                )
            else:
                meta.pop("resume_step_index", None)
                meta.pop("resume_prior_steps", None)
                meta["resume_mode"] = "retry"
                self._conn.execute(
                    "UPDATE orders SET status = 'pending', queue_pos = ?, started_at = NULL, "
                    "finished_at = NULL, abort_reason = '', failed_step = '', failed_station = '', "
                    "meta_json = ?, summary_json = '' WHERE order_id = ?",
                    (base_pos - 1000.0, json.dumps(meta, ensure_ascii=False), clean),
                )
            self._normalize_pending_positions_locked()
            self._conn.commit()
            restored = self.get_order(clean, include_summary=False)
            assert restored is not None
            return restored, self.snapshot()

    def cancel_pending(
        self,
        order_ids: list[str] | None = None,
        *,
        clear_all: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """取消单条、多选或全部待制作/已暂停订单；绝不影响正在制作中的订单。"""
        now = time.time()
        with self._lock:
            if clear_all:
                cur = self._conn.execute(
                    "UPDATE orders SET status = 'cancelled', finished_at = ?, "
                    "abort_reason = 'cancelled_by_admin' WHERE status IN ('pending', 'paused')",
                    (now,),
                )
                cancelled = cur.rowcount
            else:
                clean_ids = [str(oid).strip() for oid in (order_ids or []) if str(oid).strip()]
                if not clean_ids:
                    return 0, self.snapshot()
                placeholders = ",".join("?" for _ in clean_ids)
                cur = self._conn.execute(
                    f"UPDATE orders SET status = 'cancelled', finished_at = ?, "
                    f"abort_reason = 'cancelled_by_admin' "
                    f"WHERE status IN ('pending', 'paused') AND order_id IN ({placeholders})",
                    (now, *clean_ids),
                )
                cancelled = cur.rowcount
            self._normalize_pending_positions_locked()
            # 取消后若队列已完全清空（无制作中、无暂停单、无排队单），解除空队列暂停态。
            active_left = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM orders WHERE status IN ('making', 'paused', 'pending')"
                ).fetchone()[0]
            )
            if active_left == 0:
                self._conn.execute(
                    "UPDATE queue_state SET paused = 0, pause_reason = '', updated_at = ? WHERE id = 1",
                    (now,),
                )
            self._conn.commit()
            return int(cancelled), self.snapshot()

    def clear_history(
        self,
        order_ids: list[str] | None = None,
        *,
        status_filter: str | None = None,
        clear_all: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """删除单条、勾选部分、按状态或全部历史记录（仅限已完成/失败/已取消）。"""
        with self._lock:
            if clear_all:
                cur = self._conn.execute(
                    "DELETE FROM orders WHERE status IN ('completed', 'failed', 'cancelled')"
                )
                deleted = cur.rowcount
                # 队列完全空闲（无制作中、无暂停单、无待制作单）时自动归零当日单号并解除空队列暂停态，下次下单从 #1 开始。
                active_cnt = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM orders WHERE status IN ('making', 'paused', 'pending')"
                    ).fetchone()[0]
                )
                if active_cnt == 0:
                    self._conn.execute(
                        "UPDATE queue_state SET last_day_key = '', last_seq_no = 0, "
                        "paused = 0, pause_reason = '', updated_at = ? WHERE id = 1",
                        (time.time(),),
                    )
            elif status_filter:
                clean_st = str(status_filter).strip().lower()
                if clean_st not in TERMINAL_STATUSES:
                    raise ValueError(f"不支持的历史清理状态: {status_filter}")
                cur = self._conn.execute("DELETE FROM orders WHERE status = ?", (clean_st,))
                deleted = cur.rowcount
            else:
                clean_ids = [str(oid).strip() for oid in (order_ids or []) if str(oid).strip()]
                if not clean_ids:
                    return 0, self.snapshot()
                placeholders = ",".join("?" for _ in clean_ids)
                cur = self._conn.execute(
                    f"DELETE FROM orders WHERE status IN ('completed', 'failed', 'cancelled') "
                    f"AND order_id IN ({placeholders})",
                    clean_ids,
                )
                deleted = cur.rowcount
            self._conn.commit()
            return int(deleted), self.snapshot()

    def _compute_active_and_pending_locked(
        self, now: float
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
        making_row = self._conn.execute(
            "SELECT * FROM orders WHERE status = 'making' ORDER BY started_at ASC LIMIT 1"
        ).fetchone()
        paused_row = self._conn.execute(
            "SELECT * FROM orders WHERE status = 'paused' ORDER BY COALESCE(started_at, created_at) ASC LIMIT 1"
        ).fetchone()
        active: dict[str, Any] | None = None
        paused_order: dict[str, Any] | None = None
        ahead_count = 0
        ahead_s = 0
        if making_row is not None:
            active = self._row_to_dict(making_row, include_summary=False)
            started = active["started_at"] or now
            elapsed_s = max(0, int(now - started))
            active["elapsed_s"] = elapsed_s
            active["remaining_s"] = max(0, int(active["est_duration_s"]) - elapsed_s)
            active["orders_ahead"] = 0
            active["eta_start_s"] = 0
            active["eta_start_min"] = 0
            ahead_count += 1
            ahead_s += int(active["est_duration_s"])
        if paused_row is not None:
            paused_order = self._row_to_dict(paused_row, include_summary=True)
            paused_order["remaining_s"] = int(paused_order["est_duration_s"])
            paused_order["orders_ahead"] = ahead_count
            paused_order["eta_start_s"] = ahead_s
            paused_order["eta_start_min"] = int(math.ceil(ahead_s / 60.0)) if ahead_s > 0 else 0
            ahead_count += 1
            ahead_s += int(paused_order["est_duration_s"])

        pending_rows = self._conn.execute(
            "SELECT * FROM orders WHERE status = 'pending' "
            "ORDER BY queue_pos ASC, created_at ASC, seq_no ASC"
        ).fetchall()
        pending: list[dict[str, Any]] = []
        for idx, row in enumerate(pending_rows):
            item = self._row_to_dict(row, include_summary=False)
            item["queue_index"] = idx + 1
            item["orders_ahead"] = ahead_count
            item["eta_start_s"] = ahead_s
            item["eta_start_min"] = int(math.ceil(ahead_s / 60.0)) if ahead_s > 0 else 0
            pending.append(item)
            ahead_count += 1
            ahead_s += int(item["est_duration_s"])
        return active, paused_order, pending

    def snapshot(self, *, history_limit: int = 80) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            state_row = self._conn.execute(
                "SELECT paused, pause_reason, schema_version FROM queue_state WHERE id = 1"
            ).fetchone()
            paused = bool(state_row["paused"]) if state_row else False
            pause_reason = str(state_row["pause_reason"] or "") if state_row else ""
            active, paused_order, pending = self._compute_active_and_pending_locked(now)

            history_rows = self._conn.execute(
                "SELECT * FROM orders WHERE status IN ('completed', 'failed', 'cancelled') "
                "ORDER BY COALESCE(finished_at, created_at) DESC, seq_no DESC LIMIT ?",
                (max(1, min(int(history_limit), 500)),),
            ).fetchall()
            history = [self._row_to_dict(row, include_summary=True) for row in history_rows]

            counts_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM orders GROUP BY status"
            ).fetchall()
            counts = {st: 0 for st in ALL_STATUSES}
            for row in counts_rows:
                st = str(row["status"])
                if st in counts:
                    counts[st] = int(row["cnt"])

            total_active = (1 if active else 0) + (1 if paused_order else 0) + len(pending)
            total_est_s = (
                (int(active["est_duration_s"]) if active else 0)
                + (int(paused_order["est_duration_s"]) if paused_order else 0)
                + sum(int(item["est_duration_s"]) for item in pending)
            )
            return {
                "paused": paused,
                "pause_reason": pause_reason,
                "active": active,
                "paused_order": paused_order,
                "pending": pending,
                "history": history,
                "counts": counts,
                "total_active": total_active,
                "total_est_min": int(math.ceil(total_est_s / 60.0)) if total_est_s > 0 else 0,
                "est_per_order_s": DEFAULT_EST_ORDER_S,
                "server_time": now,
                "db_path": str(self.path),
            }

    def list_by_device(self, device_id: str, *, recent_window_s: float = 900.0) -> dict[str, Any]:
        """预留接口：按设备指纹查询该设备正在制作/暂停/排队及近期完成的订单，供未来扫码页直接调用。"""
        clean = str(device_id or "").strip()
        now = time.time()
        with self._lock:
            snap = self.snapshot(history_limit=50)
            my_orders: list[dict[str, Any]] = []
            if clean:
                if snap["active"] and snap["active"]["device_id"] == clean:
                    my_orders.append(snap["active"])
                if snap["paused_order"] and snap["paused_order"]["device_id"] == clean:
                    my_orders.append(snap["paused_order"])
                for item in snap["pending"]:
                    if item["device_id"] == clean:
                        my_orders.append(item)
                for item in snap["history"]:
                    finished = item["finished_at"] or item["created_at"]
                    if item["device_id"] == clean and now - finished <= recent_window_s:
                        my_orders.append(item)
            return {
                "device_id": clean,
                "paused": snap["paused"],
                "total_active": snap["total_active"],
                "total_est_min": snap["total_est_min"],
                "orders": my_orders,
                "server_time": now,
            }
