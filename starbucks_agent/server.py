"""本地调试台：提供流程运行 API 和静态页面。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .adapters import FaultPlan, build_ports
from .config import Config
from .orchestrator import Orchestrator
from .runtime import Memory, Runtime
from .scheduler import OrderScheduler
from .skills import ORDER


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def run_mock(payload: dict[str, Any], *, config_path: str | None = None,
             default_impl: str | None = None) -> dict[str, Any]:
    base_cfg = Config.from_env(config_path)
    requested_impl = payload.get("impl") or default_impl
    overrides = {} if requested_impl else dict(base_cfg.impl_overrides)
    request_overrides = {
        port: str(requested_impl)
        for port in ("nav", "vla", "llm")
    } if requested_impl else {}
    for port in ("nav", "vla", "llm"):
        value = payload.get(f"{port}_impl")
        if value:
            overrides[port] = str(value)
            request_overrides[port] = str(value)
    cfg = replace(
        base_cfg,
        impl=str(requested_impl or base_cfg.impl),
        impl_overrides=overrides,
        request_impl_overrides=request_overrides,
        mock_latency_ms=float(payload.get("latency_ms", base_cfg.mock_latency_ms)),
        step_timeout_s=float(payload.get("step_timeout_s", base_cfg.step_timeout_s)),
        nav_timeout_s=float(payload.get("nav_timeout_s", base_cfg.nav_timeout_s)),
        cup_budget_s=float(payload.get("cup_budget_s", base_cfg.cup_budget_s)),
        degrade_retries=int(payload.get("degrade_retries", base_cfg.degrade_retries)),
    )
    faults = FaultPlan(payload.get("inject", []))
    rt = Runtime(cfg=cfg, ports=build_ports(cfg, faults=faults), memory=Memory(None))
    orch = Orchestrator(rt)
    scheduler = OrderScheduler(orch, cfg)
    order = str(payload.get("order", "拿铁"))
    cups = max(1, min(int(payload.get("cups", 1)), 20))
    for i in range(1, cups + 1):
        scheduler.submit(order, f"cup{i:03d}")
    summaries = scheduler.run_pending()
    return {
        "ok": all(item["ok"] for item in summaries) and not scheduler.paused,
        "summaries": summaries,
        "queue": scheduler.status(),
        "faults_remaining": faults.remaining(),
    }


class Handler(BaseHTTPRequestHandler):
    config_path: str | None = None
    default_impl: str | None = None

    @classmethod
    def config(cls) -> Config:
        cfg = Config.from_env(cls.config_path)
        return replace(cfg, impl=cls.default_impl) if cls.default_impl else cfg

    def _json(self, status: int, value: Any) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/meta":
            cfg = self.config()
            steps = set(cfg.workflow or ORDER)
            orders = set(cfg.recipes) if not cfg.drinks else set()
            drinks = []
            for drink in cfg.drinks.values():
                drink_id = str(drink.get("id", ""))
                drink_name = str(drink.get("name", drink_id))
                orders.add(drink_name)
                drinks.append({
                    "id": drink_id,
                    "name": drink_name,
                    "options": drink.get("options", {}),
                    "defaults": drink.get("defaults", {}),
                    "labels": drink.get("labels", {}),
                })
                steps.update(str(step.get("id")) for step in drink.get("steps", []))
            self._json(200, {
                "steps": sorted(steps),
                "orders": sorted(x for x in orders if x),
                "drinks": drinks,
                "stations": cfg.stations,
                "runtime": {
                    "step_timeout_s": cfg.step_timeout_s,
                    "nav_timeout_s": cfg.nav_timeout_s,
                    "step_timeouts": cfg.step_timeouts,
                    "nav_timeouts": cfg.nav_timeouts,
                    "cup_budget_s": cfg.cup_budget_s,
                },
            })
            return
        if self.path == "/api/health":
            cfg = self.config()
            self._json(200, {"ok": True, "mode": cfg.impl})
            return
        if self.path in {"/", "/index.html"}:
            body = (WEB_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/run":
            self._json(404, {"error": "not_found"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(size) or b"{}")
            self._json(200, run_mock(
                payload, config_path=self.config_path, default_impl=self.default_impl
            ))
        except Exception as exc:  # noqa: BLE001 - debug API returns a readable error
            self._json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[debug-server] {self.address_string()} - {fmt % args}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m starbucks_agent.server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default=None, help="YAML 配置文件路径")
    ap.add_argument("--impl", choices=("mock", "remote"), default=None,
                    help="覆盖全局实现")
    args = ap.parse_args()
    Handler.config_path = args.config
    Handler.default_impl = args.impl
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Debug UI: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
