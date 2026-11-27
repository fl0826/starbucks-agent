"""接收 Agent 指令的纯 JSON 遥操桩（端口 8001）；不执行机器人动作，界面已收口至 18765 主控制台。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit


CLOCK_SKEW_TOLERANCE_MS = int(os.environ.get("VLA_STUB_CLOCK_SKEW_TOLERANCE_S", "120")) * 1000


def _expired(deadline_ms: int) -> bool:
    """判断一个请求是否已经过期；deadline 为 0 表示不设期限。

    多留 120 秒容差，避免两台机器时钟略有偏差时误判过期。
    """
    return deadline_ms != 0 and int(time.time() * 1000) >= deadline_ms + CLOCK_SKEW_TOLERANCE_MS


class TaskStore:
    """当前正在执行的那一条指令，以及最近 30 条历史。

    这里只记录「Agent 让我做什么」，不关心动作做没做完——
    完成与否由 Agent 侧的视觉验收判断。
    """

    def __init__(self) -> None:
        """active 最多一条：同一时刻只允许一个子任务在遥操。"""
        self._lock = threading.Lock()
        self._active: dict[str, Any] | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=30)
        self._received = 0

    def _finish_locked(self, reason: str) -> None:
        """结束当前任务并归档；调用前必须已持有锁。"""
        if self._active is not None:
            self._history.appendleft({**self._active, "ended_at_ms": int(time.time() * 1000),
                                      "end_reason": reason})
            self._active = None

    def _expire_locked(self) -> None:
        """当前任务若已过期就自动收尾；调用前必须已持有锁。"""
        if self._active is not None and _expired(self._active["deadline_ms"]):
            self._finish_locked("expired")

    def status(self) -> dict[str, Any]:
        """给 Agent 与启停脚本查询：当前空闲还是执行中、最近收到的指令记录。"""
        with self._lock:
            self._expire_locked()
            extra = {"history": list(self._history), "received_count": self._received}
            if self._active is None:
                return {"state": "idle", "task_status": "idle", **extra}
            return {
                **extra,
                "state": "inferencing",
                "task_status": "running",
                "request_id": self._active["request_id"],
                "step": self._active["step"],
                "instruction": self._active["instruction"],
                "accepted_at_ms": self._active["accepted_at_ms"],
            }

    def accept(self, payload: dict[str, Any]) -> dict[str, Any]:
        """接收一条子任务指令。

        重复提交同一个 request_id 视为幂等（返回运行中），
        已有别的任务在跑则返回 vla_busy。
        """
        request_id = str(payload.get("request_id") or f"vla-{uuid.uuid4().hex}")
        raw_deadline = payload.get("deadline_ms")
        if isinstance(raw_deadline, bool):
            raise ValueError("deadline_ms 不能为布尔值")
        deadline_ms = int(raw_deadline or 0)
        if _expired(deadline_ms):
            return {
                "ok": False,
                "request_id": request_id,
                "error": "deadline_expired",
            }
        task = {
            "request_id": request_id,
            "step": str(payload.get("step", "")),
            "instruction": str(payload.get("instruction", "")),
            "deadline_ms": deadline_ms,
            "accepted_at_ms": int(time.time() * 1000),
        }
        with self._lock:
            self._expire_locked()
            if self._active is not None:
                if self._active["request_id"] == request_id:
                    return {
                        "ok": True,
                        "request_id": request_id,
                        "meta": {
                            "task_status": "running",
                            "vla_status": "running",
                            "subtask": self._active["step"],
                            "instruction": self._active["instruction"],
                        },
                    }
                return {"ok": False, "request_id": request_id, "error": "vla_busy"}
            self._received += 1
            self._active = task
        print(
            f"[vla-stub] INFER request_id={request_id} step={task['step']} "
            f"instruction={task['instruction']}",
            flush=True,
        )
        # 不返回 measure / completed；当前服务只表示“已接收并等待完成”。
        return {
            "ok": True,
            "request_id": request_id,
            "meta": {
                "task_status": "running",
                "vla_status": "running",
                "subtask": task["step"],
                "instruction": task["instruction"],
            },
        }

    def cancel(self, request_id: str) -> dict[str, Any]:
        """结束当前任务（Agent 视觉验收通过后调用）。

        request_id 为空表示不管是谁，直接清空当前任务。
        """
        with self._lock:
            self._expire_locked()
            current = self._active
            removed = current is not None and (not request_id or current["request_id"] == request_id)
            if removed:
                self._finish_locked("cancelled")
        print(f"[vla-stub] CANCEL request_id={request_id} removed={removed}", flush=True)
        return {"ok": True, "request_id": request_id}


STORE = TaskStore()


class Handler(BaseHTTPRequestHandler):
    """对外接口：GET /status 查状态、POST /infer 下发、POST /cancel 结束。"""

    server_version = "starbucks-vla-stub/0.1"

    def _json(self, status: int, body: dict[str, Any]) -> None:
        """以 JSON 形式应答，统一加 no-store 避免缓存状态。"""
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        """读请求体并解析成 dict；空体当作 {}，非对象 JSON 报错返回 400。"""
        size = int(self.headers.get("Content-Length", "0"))
        if size < 0:
            raise ValueError("Content-Length 不能为负数")
        raw = self.rfile.read(size) if size > 0 else b""
        if not raw:
            return {}
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return value

    def do_GET(self) -> None:
        """纯 JSON 状态接口（独立遥操页面已收口至主控制台 18765）。"""
        path = urlsplit(self.path).path
        if path == "/status":
            self._json(200, STORE.status())
            return
        if path == "/":
            self._json(200, {"service": "starbucks-vla-stub", **STORE.status()})
            return
        self._json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        """下发指令或结束会话；请求体格式错误返回 400。"""
        path = urlsplit(self.path).path
        try:
            payload = self._read_json()
            if path == "/infer":
                self._json(200, STORE.accept(payload))
                return
            if path == "/cancel":
                self._json(200, STORE.cancel(str(payload.get("request_id", ""))))
                return
            self._json(404, {"ok": False, "error": "not_found"})
        except (ValueError, TypeError, OverflowError) as exc:
            self._json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_request(self, code="-", size="-") -> None:
        """正常的状态轮询不刷日志，避免把有用的记录淹掉。"""
        if urlsplit(self.path).path != "/status" or code != 200:
            super().log_request(code, size)


def main() -> None:
    """启动遥操指令服务；默认监听所有网卡，方便工作站和 Windows 都能访问。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    print(f"VLA stub listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
