"""接收 Agent 指令并展示给遥操员；不执行机器人动作。"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


CLOCK_SKEW_TOLERANCE_MS = int(os.environ.get("VLA_STUB_CLOCK_SKEW_TOLERANCE_S", "120")) * 1000


class TaskStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, Any] | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=30)
        self._received = 0

    def _finish_locked(self, reason: str) -> None:
        if self._active is not None:
            self._history.appendleft({**self._active, "ended_at_ms": int(time.time() * 1000),
                                      "end_reason": reason})
            self._active = None

    def _expire_locked(self) -> None:
        if self._active is not None:
            deadline_ms = int(self._active.get("deadline_ms") or 0)
            if deadline_ms and int(time.time() * 1000) >= deadline_ms + CLOCK_SKEW_TOLERANCE_MS:
                self._finish_locked("expired")

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._expire_locked()
            extra = {"history": list(self._history), "received_count": self._received,
                     "server_time_ms": int(time.time() * 1000)}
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
        request_id = str(payload.get("request_id") or f"vla-{uuid.uuid4().hex}")
        deadline_ms = int(payload.get("deadline_ms") or 0)
        if deadline_ms and int(time.time() * 1000) >= deadline_ms + CLOCK_SKEW_TOLERANCE_MS:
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
                    return {"ok": True, "request_id": request_id,
                            "meta": {"task_status": "running", "instruction": self._active["instruction"]}}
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
        with self._lock:
            current = self._active
            removed = current is not None and (not request_id or current["request_id"] == request_id)
            if removed:
                self._finish_locked("cancelled")
        print(f"[vla-stub] CANCEL request_id={request_id} removed={removed}", flush=True)
        return {"ok": True, "request_id": request_id}


STORE = TaskStore()


class Handler(BaseHTTPRequestHandler):
    server_version = "starbucks-vla-stub/0.1"

    def _json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        size = int(self.headers.get("Content-Length", "0"))
        value = json.loads(self.rfile.read(size) or b"{}")
        return value if isinstance(value, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/status":
            self._json(200, STORE.status())
            return
        if self.path in {"/", "/index.html"}:
            raw = Path(__file__).with_name("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return
        self._json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._read_json()
            if self.path == "/infer":
                self._json(200, STORE.accept(payload))
                return
            if self.path == "/cancel":
                self._json(200, STORE.cancel(str(payload.get("request_id", ""))))
                return
            self._json(404, {"ok": False, "error": "not_found"})
        except Exception as exc:  # noqa: BLE001 - 联调服务返回可读错误
            self._json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[vla-stub] {self.address_string()} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"VLA stub listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
